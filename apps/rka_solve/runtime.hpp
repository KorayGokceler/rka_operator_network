#pragma once
// Process-wide state shared between main() (signals, watchdog) and the job pipeline.
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <io.h>
#include <stdlib.h>
#else
#include <unistd.h>
#endif

namespace rka_solve {

// Exit codes (apps/rka_solve/README.md).
inline constexpr int kExitOk = 0;
inline constexpr int kExitRuntime = 1;      // runtime failure (out of memory, I/O, numerical breakdown ...)
inline constexpr int kExitInput = 2;        // bad command line / job.json / mesh file
inline constexpr int kExitUnsupported = 3;  // valid input but not possible (CFIE on open surface, MLFMA not built ...)
inline constexpr int kExitSigInt = 130;
inline constexpr int kExitSigTerm = 143;

// Stop request set by the SIGTERM / SIGINT handler (lock-free atomics only).
struct StopState {
  std::atomic<bool> flag{false};  // passed to the Krylov solvers as SolverOptions::stop_flag
  std::atomic<int> signal{0};     // the signal number (0 = none)
};

// Failure that maps to an `error` event and an exit code.
struct JobError : std::runtime_error {
  int code;
  JobError(int c, const std::string& msg) : std::runtime_error(msg), code(c) {}
};

// Thrown when the stop flag is seen.
struct Cancelled {};

// Temporary output file: written as <output>.tmp and renamed at the end; removed on any failure.
class OutputGuard {
public:
  void set_tmp(const std::string& p) {
    std::lock_guard<std::mutex> lk(m_);
    tmp_ = p;
  }
  void remove_tmp() {
    std::lock_guard<std::mutex> lk(m_);
    if (!tmp_.empty()) {
      std::error_code ec;
      std::filesystem::remove(tmp_, ec);
    }
  }
  // For std::terminate: no allocation and no waiting (the thread that holds the lock may never release it).
  // Windows cannot remove an open file: there the descriptors of the libraries are closed first (all but `keep_fd` and
  // the standard streams), so only call this when the process ends right afterwards.
  void discard_now([[maybe_unused]] int keep_fd) noexcept {
    const std::unique_lock<std::mutex> lk(m_, std::try_to_lock);
    if (!lk.owns_lock() || tmp_.empty()) return;
#ifdef _WIN32
    if (_unlink(tmp_.c_str()) == 0) return;
    (void)_set_invalid_parameter_handler([](const wchar_t*, const wchar_t*, const wchar_t*, unsigned, uintptr_t) {});
    for (int fd = 3; fd < 512; ++fd)
      if (fd != keep_fd) (void)_close(fd);
    (void)_unlink(tmp_.c_str());
#else
    (void)::unlink(tmp_.c_str());
#endif
  }
  // Atomically publish the temporary file as `final_path`.
  void commit(const std::string& final_path) {
    std::lock_guard<std::mutex> lk(m_);
    std::filesystem::rename(tmp_, final_path);
    committed_ = true;
    tmp_.clear();
  }
  bool committed() const { return committed_; }

private:
  std::mutex m_;
  std::string tmp_;
  std::atomic<bool> committed_{false};
};

}  // namespace rka_solve
