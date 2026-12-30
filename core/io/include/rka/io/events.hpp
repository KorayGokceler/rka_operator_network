#pragma once
// JSON-lines event emitter (docs/contracts/solver_cli.md): one compact JSON object per line,
// flushed after every line, thread safe. High-rate events can be throttled per key.
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>

#include <nlohmann/json.hpp>

namespace rka::io {

class EventEmitter {
public:
  // `out` is not owned. Throttled events of the same key are emitted at most every `min_interval_s`.
  explicit EventEmitter(std::FILE* out, double min_interval_s = 0.1) : out_(out), min_interval_(min_interval_s) {}

  // Always emitted.
  void emit(const nlohmann::ordered_json& ev);

  // Emitted only if the last emission with this key is at least min_interval_s old (or `force`).
  // Returns true if the event was written.
  bool emit_throttled(const std::string& key, const nlohmann::ordered_json& ev, bool force = false);

  // Convenience wrappers for the events of the contract.
  void error(const std::string& message) { emit({{"event", "error"}, {"message", message}}); }
  void stage(const std::string& stage, const std::string& message) {
    emit({{"event", "stage"}, {"stage", stage}, {"message", message}});
  }
  void progress(const std::string& stage, double fraction, bool force = false, const std::string& detail = {});
  void iteration(long excitation, long n_excitations, int iteration, double residual, bool force = false);

  // Serialised line of `ev` (what emit() writes, without the trailing newline).
  static std::string to_line(const nlohmann::ordered_json& ev);

private:
  using clock = std::chrono::steady_clock;
  std::FILE* out_;
  double min_interval_;
  std::mutex mu_;
  std::unordered_map<std::string, clock::time_point> last_;
  bool write_failed_ = false;
  void write_locked(const nlohmann::ordered_json& ev);
};

}  // namespace rka::io
