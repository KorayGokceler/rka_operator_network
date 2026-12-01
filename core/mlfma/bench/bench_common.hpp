#pragma once
// Shared helpers of the MLFMA benchmarks: RSS measurement, PEC-sphere setup, preconditioner construction.
#include <sys/resource.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>

#include "rka/geometry/generators.hpp"
#include "rka/geometry/prepare.hpp"
#include "rka/mlfma/mlfma.hpp"
#include "rka/mom/excitation.hpp"
#include "rka/mom/farfield.hpp"
#include "rka/solver/solver.hpp"

namespace bench {

inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

inline double peak_rss_gb() {
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  return static_cast<double>(ru.ru_maxrss) / 1048576.0;  // KiB -> GiB
}
inline double current_rss_gb() {
  std::ifstream f("/proc/self/statm");
  long total = 0, res = 0;
  f >> total >> res;
  return static_cast<double>(res) * 4096.0 / 1073741824.0;
}

struct PrecondHolder {
  std::unique_ptr<rka::Preconditioner> p;
  std::string name = "none";
  double setup_s = 0;
  std::size_t bytes = 0;
};

// name: none | bj | ilu0 | ilu0dd | sai | jacobi
inline PrecondHolder make_precond(const std::string& name, const rka::mlfma::MlfmaOperator& op, int sai_nnz = 30, double ilu_shift = 0.0) {
  using namespace rka;
  using namespace rka::solver;
  PrecondHolder h;
  h.name = name;
  if (name == "none") return h;
  const auto* A = op.near_field_single();
  const auto* Ad = op.near_field_double();
  auto build = [&](auto& M) {
    if (name == "bj") {
      const BlockPartition part = BlockPartition::from_labels(op.leaf_box_of_unknown());
      auto q = std::make_unique<BlockJacobiPreconditioner<cplxf>>(M, part);
      h.setup_s = q->setup_seconds(); h.bytes = q->memory_bytes(); h.p = std::move(q);
    } else if (name == "ilu0" || name == "ilu0dd") {
      ILU0Options o;
      o.num_parts = name == "ilu0dd" ? 0 : 1;
      o.diag_shift = rka::cplx(0.0, ilu_shift);
      auto q = std::make_unique<ILU0Preconditioner<cplxf>>(M, o);
      h.setup_s = q->setup_seconds(); h.bytes = q->memory_bytes(); h.p = std::move(q);
    } else if (name == "sai") {
      SAIOptions o;
      o.pattern_max_nnz = sai_nnz;
      o.matrix_max_nnz = 4 * sai_nnz;
      auto q = std::make_unique<SAIPreconditioner<cplxf>>(M, o);
      h.setup_s = q->setup_seconds(); h.bytes = q->memory_bytes(); h.p = std::move(q);
    } else if (name == "jacobi") {
      auto q = std::make_unique<DiagonalPreconditioner>(M);
      h.bytes = q->memory_bytes(); h.p = std::move(q);
    }
  };
  if (A) build(*A); else build(*Ad);
  return h;
}

inline double dB(double s) { return 10.0 * std::log10(std::max(s, 1e-300)); }

}  // namespace bench
