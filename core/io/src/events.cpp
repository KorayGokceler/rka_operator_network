#include "rka/io/events.hpp"

#include <algorithm>
#include <cmath>

namespace rka::io {

std::string EventEmitter::to_line(const nlohmann::ordered_json& ev) {
  return ev.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

void EventEmitter::write_locked(const nlohmann::ordered_json& ev) {
  std::string line = to_line(ev);
  line.push_back('\n');
  const bool written = std::fwrite(line.data(), 1, line.size(), out_) == line.size() && std::fflush(out_) == 0;
  if (!written && !write_failed_) {  // the reader of the events is gone: the job goes on, the log says it once
    write_failed_ = true;
    (void)std::fputs("[rka_solve] the event stream cannot be written\n", stderr);
  }
}

void EventEmitter::emit(const nlohmann::ordered_json& ev) {
  std::lock_guard<std::mutex> lk(mu_);
  write_locked(ev);
}

bool EventEmitter::emit_throttled(const std::string& key, const nlohmann::ordered_json& ev, bool force) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto now = clock::now();
  auto it = last_.find(key);
  if (!force && it != last_.end() && std::chrono::duration<double>(now - it->second).count() < min_interval_) return false;
  last_[key] = now;
  write_locked(ev);
  return true;
}

void EventEmitter::progress(const std::string& stage, double fraction, bool force, const std::string& detail) {
  nlohmann::ordered_json ev = {{"event", "progress"}, {"stage", stage}, {"fraction", std::min(1.0, std::max(0.0, fraction))}};
  if (!detail.empty()) ev["detail"] = detail;
  emit_throttled("progress:" + stage, ev, force || fraction >= 1.0);
}

void EventEmitter::iteration(long excitation, long n_excitations, int it, double residual, bool force) {
  nlohmann::ordered_json ev = {{"event", "iteration"},
                       {"excitation", excitation},
                       {"n_excitations", n_excitations},
                       {"iteration", it},
                       {"residual", std::isfinite(residual) ? residual : 1.0}};
  emit_throttled("iteration", ev, force);
}

}  // namespace rka::io
