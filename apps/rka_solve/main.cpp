// rka_solve --config job.json --output result.h5 [--threads N]
// See apps/rka_solve/README.md and docs/contracts/solver_cli.md.
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#include "rka/io/events.hpp"
#include "solve_job.hpp"

namespace {

rka_solve::StopState g_stop;
static_assert(std::atomic<int>::is_always_lock_free && std::atomic<bool>::is_always_lock_free);

void on_signal(int sig) {
  g_stop.signal.store(sig, std::memory_order_relaxed);
  g_stop.flag.store(true, std::memory_order_relaxed);
}

void usage() {
  std::fprintf(stderr,
               "usage: rka_solve --config job.json --output result.h5 [--threads N]\n"
               "       rka_solve --version\n");
}

}  // namespace

int main(int argc, char** argv) {
  const auto t0 = std::chrono::steady_clock::now();

  // stdout is reserved for the JSON-lines events: keep a private dup of it and point fd 1 to stderr,
  // so that stray prints of any library end up in the log instead of corrupting the event stream.
  int ev_fd = dup(STDOUT_FILENO);
  if (ev_fd < 0) return rka_solve::kExitRuntime;
  dup2(STDERR_FILENO, STDOUT_FILENO);
  std::FILE* ev_file = fdopen(ev_fd, "w");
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
      std::fprintf(ev_file, "rka_solve %s\n", RKA_SOLVER_VERSION);
      return 0;
    } else if (a == "--help" || a == "-h") {
      usage();
      return 0;
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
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
  signal(SIGPIPE, SIG_IGN);
#endif

  rka_solve::OutputGuard out;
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
  std::fflush(ev_file);
  std::_Exit(code);  // skips static destructors of OpenMP/HDF5 (fast and safe: everything is flushed)
}
