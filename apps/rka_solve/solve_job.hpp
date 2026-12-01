#pragma once
#include <atomic>
#include <chrono>
#include <string>

#include "rka/io/events.hpp"
#include "runtime.hpp"

namespace rka_solve {

struct CliOptions {
  std::string config;
  std::string output;
  int threads = 0;  // 0 = OpenMP default
};

// Runs the whole pipeline (docs/contracts/solver_cli.md). Emits all events itself, including the
// final `error` event on failure, and returns the exit code. Cancellation (stop flag) throws nothing
// out of this function: it returns kExitSigTerm / kExitSigInt after cleaning up.
int run_job(const CliOptions& cli, rka::io::EventEmitter& ev, const StopState& stop, OutputGuard& out,
            std::chrono::steady_clock::time_point t0);

}  // namespace rka_solve
