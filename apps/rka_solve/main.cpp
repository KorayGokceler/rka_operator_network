// rka_solve --config job.json --output result.h5 [--threads N]
// See apps/rka_solve/README.md and docs/contracts/solver_cli.md.
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <string>
#include <thread>

#include "rka/io/events.hpp"
#include "solve_job.hpp"

namespace {

rka_solve::StopState g_stop;
#ifdef _WIN32
constexpr const char* kNullDevice = "NUL";
#else
constexpr const char* kNullDevice = "/dev/null";
#endif
static_assert(std::atomic<int>::is_always_lock_free && std::atomic<bool>::is_always_lock_free);

void on_signal(int sig) {
  g_stop.signal.store(sig, std::memory_order_relaxed);
  g_stop.flag.store(true, std::memory_order_relaxed);
}

void usage() {
  (void)std::fprintf(stderr,
               "usage: rka_solve --config job.json --output result.h5 [--threads N]\n"
               "       rka_solve --version\n");
}

// ---- last resort: std::terminate.  An exception cannot leave a parallel region (OpenMP): when memory runs out inside
// one, the process ends here.  Only write(2) and unlink: no allocation, no locks that could be waited for.
int g_event_fd = -1;
rka_solve::OutputGuard* g_output = nullptr;
std::atomic_flag g_terminating = ATOMIC_FLAG_INIT;

void write_event_line(const char* line) noexcept {
  std::size_t left = std::strlen(line);
  while (left > 0) {
#ifdef _WIN32
    const int n = _write(g_event_fd, line, static_cast<unsigned>(left));
#else
    const ssize_t n = ::write(g_event_fd, line, left);
#endif
    if (n <= 0) return;
    line += n;
    left -= static_cast<std::size_t>(n);
  }
}

[[noreturn]] void on_terminate() noexcept {
  if (g_terminating.test_and_set())  // another thread is reporting and will end the process
    for (;;) std::this_thread::sleep_for(std::chrono::seconds(1));
  const char* line = "{\"event\":\"error\",\"message\":\"Çözücü beklenmedik biçimde durdu\"}\n";
  if (const std::exception_ptr ep = std::current_exception()) {
    try {
      std::rethrow_exception(ep);
    } catch (const std::bad_alloc&) {
      line = "{\"event\":\"error\",\"message\":\"Bellek yetersiz (std::bad_alloc)\"}\n";
    } catch (const std::exception& e) {
      (void)std::fputs("[rka_solve] ", stderr);
      (void)std::fputs(e.what(), stderr);
      (void)std::fputs("\n", stderr);
    } catch (...) {  // unknown type: the general message stands
    }
  }
  if (g_output) g_output->discard_now(g_event_fd);
  write_event_line(line);
  std::_Exit(rka_solve::kExitRuntime);
}

}  // namespace

int main(int argc, char** argv) {
  const auto t0 = std::chrono::steady_clock::now();

  // stdout is reserved for the JSON-lines events: keep a private dup of it and point fd 1 to stderr,
  // so that stray prints of any library end up in the log instead of corrupting the event stream.
  int ev_fd = dup(STDOUT_FILENO);
  if (ev_fd < 0) return rka_solve::kExitRuntime;
  // without a usable stderr (started without one) the stray prints go nowhere
  if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0 && !std::freopen(kNullDevice, "w", stdout)) return rka_solve::kExitRuntime;
  std::FILE* ev_file = fdopen(ev_fd, "w");
  if (!ev_file) return rka_solve::kExitRuntime;
  rka::io::EventEmitter ev(ev_file);

  rka_solve::CliOptions cli;
  bool bad = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    std::string val;
    bool have_val = false;
    if (auto eq = a.find('='); a.rfind("--", 0) == 0 && eq != std::string::npos) {
      val = a.substr(eq + 1);
      a = a.substr(0, eq);
      have_val = true;
    }
    auto next = [&]() -> std::string {
      if (have_val) return val;
      if (i + 1 < argc) return argv[++i];
      bad = true;
      return {};
    };
    if (a == "--config") cli.config = next();
    else if (a == "--output") cli.output = next();
    else if (a == "--threads") {
      const std::string v = next();
      char* end = nullptr;
      long n = std::strtol(v.c_str(), &end, 10);
      if (v.empty() || *end != '\0' || n < 0 || n > 4096) bad = true;
      else cli.threads = static_cast<int>(n);
    } else if (a == "--version") {
      (void)std::fprintf(ev_file, "rka_solve %s\n", RKA_SOLVER_VERSION);
      return 0;
    } else if (a == "--help" || a == "-h") {
      usage();
      return 0;
    } else {
      (void)std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      bad = true;
    }
  }
  if (bad || cli.config.empty() || cli.output.empty()) {
    usage();
    ev.emit({{"event", "start"}, {"version", RKA_SOLVER_VERSION}, {"threads", cli.threads}});
    ev.error("Geçersiz komut satırı: --config ve --output gerekli");
    return rka_solve::kExitInput;
  }

#ifdef _WIN32
  std::signal(SIGTERM, on_signal);
  std::signal(SIGINT, on_signal);
#else
  struct sigaction sa;
  std::memset(&sa, 0, sizeof sa);
  sa.sa_handler = on_signal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGTERM, &sa, nullptr);
  sigaction(SIGINT, &sa, nullptr);
  (void)signal(SIGPIPE, SIG_IGN);
#endif

  rka_solve::OutputGuard out;
  g_event_fd = ev_fd;
  g_output = &out;
  std::set_terminate(on_terminate);
  std::atomic<bool> finished{false};
  std::atomic_flag cancel_reported = ATOMIC_FLAG_INIT;

  // Watchdog: the long kernels (dense fill, LU, MLFMA setup) cannot be interrupted, so if the main
  // thread has not wound down shortly after a stop request, report, remove the partial output and exit.
  std::thread watchdog([&] {
    while (!finished.load()) {
      const int sig = g_stop.signal.load();
      if (sig != 0) {
        for (int i = 0; i < 30 && !finished.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (finished.load()) return;
        if (out.committed()) return;
        out.remove_tmp();
        if (!cancel_reported.test_and_set()) ev.error(sig == SIGINT ? "SIGINT ile durduruldu" : "SIGTERM ile durduruldu");
        std::_Exit(sig == SIGINT ? rka_solve::kExitSigInt : rka_solve::kExitSigTerm);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  });

  int code = rka_solve::kExitRuntime;
  try {
    code = rka_solve::run_job(cli, ev, g_stop, out, t0);
  } catch (const std::exception& e) {
    out.remove_tmp();
    ev.error(std::string("Beklenmeyen hata: ") + e.what());
    code = rka_solve::kExitRuntime;
  } catch (...) {
    out.remove_tmp();
    ev.error("Beklenmeyen hata");
    code = rka_solve::kExitRuntime;
  }
  if (code == rka_solve::kExitSigTerm || code == rka_solve::kExitSigInt) {
    if (!cancel_reported.test_and_set())
      ev.error(code == rka_solve::kExitSigInt ? "SIGINT ile durduruldu" : "SIGTERM ile durduruldu");
  }
  finished = true;
  watchdog.join();
  (void)std::fflush(ev_file);
  std::_Exit(code);  // skips static destructors of OpenMP/HDF5 (fast and safe: everything is flushed)
}
