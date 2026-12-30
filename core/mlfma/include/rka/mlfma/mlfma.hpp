#pragma once
// Multilevel Fast Multipole Algorithm for the PEC EFIE / MFIE / CFIE matrix of core/mom (contract: docs/contracts/mlfma_api.md).
//
// y = Z x is evaluated as  y = Z_near x + Z_far x  with
//   Z_near : sparse (all pairs of unknowns in the same or touching leaf boxes, computed with mom::Assembler),
//   Z_far  : MLFMA (leaf radiation / receive patterns, aggregation, translation, disaggregation) with the kernel of the
//            dense "far" entries (see README.md).
#include <cstddef>
#include <functional>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/SparseCore>

#include "rka/geometry/prepare.hpp"
#include "rka/linear_operator.hpp"
#include "rka/mom/assembler.hpp"
#include "rka/mom/options.hpp"
#include "rka/types.hpp"

namespace rka::mlfma {

struct MlfmaOptions {
  int digits = 3;                       // target accuracy (number of digits) of far interactions
  double leaf_box_wavelengths = 0.25;   // finest box edge in wavelengths
  bool near_field_single = true;        // store near-field matrix as complex<float>
  int num_threads = 0;                  // 0 = OpenMP default
  mom::AssemblyOptions assembly{};      // quadrature for near-field entries / RHS

  // --- extensions (not part of the contract; defaults give ~1e-3 matvec accuracy for digits = 3)
  int interp_order = 0;                 // local Lagrange stencil size (even) of aggregation / disaggregation; 0 = auto (10 for digits <= 3, 12 for 4 / 5, 14 for >= 6)
  int translation_trim = 1;             // the translation function uses L - trim terms (the sampling grid keeps L): fewer high-degree terms
                                        // reduce the aliasing of the incoming field in the anterpolation
  int pattern_points = 0;               // quadrature points per triangle of the leaf patterns (0 = assembly.far_points)
  double truncation_margin = 1.0;       // multiplies the support-protrusion correction of the box diameter used for L
  // Arithmetic / storage precision of the patterns and translation tables, per level. Auto: single precision unless the
  // rounding noise indicator translation_noise_ratio(kD, L) of the level exceeds `single_noise_threshold`.
  enum class Precision { Auto, Single, Double };
  Precision precision = Precision::Auto;
  double single_noise_threshold = 2.5e-3;
  bool verbose = false;                 // print a setup summary to stderr
};

// progress(stage, fraction): stage in {"tree","near_field","translation","patterns"}; fraction in [0,1].
using ProgressFn = std::function<void(const std::string& stage, double fraction)>;

struct LevelInfo {
  int level = 0;           // octree level (0 = root)
  double edge = 0;         // box edge [m]
  int L = 0;               // truncation number
  std::size_t samples = 0; // samples per box (nth * nph)
  std::int64_t boxes = 0;
  std::int64_t interactions = 0;   // total interaction-list entries
  int translation_vectors = 0;     // unique displacement vectors
  bool double_precision = false;   // patterns / translation of this level stored and computed in double
  double noise_ratio = 0;          // translation_noise_ratio at the smallest displacement
};

struct MemoryReport {
  std::size_t near_field = 0;
  std::size_t leaf_geometry = 0;     // per-unknown quadrature points (k rho, wf) + normals
  std::size_t patterns_out = 0;      // aggregated outgoing patterns, all levels
  std::size_t patterns_in = 0;       // incoming patterns, all levels
  std::size_t translation = 0;       // translation operator tables
  std::size_t interpolation = 0;     // interpolation tables, phase shifts, sphere grids
  std::size_t tree = 0;              // octree, interaction lists, permutations
  std::size_t work = 0;              // work vectors
  std::size_t total() const { return near_field + leaf_geometry + patterns_out + patterns_in + translation + interpolation + tree + work; }
};

struct SetupTimings {
  double tree = 0, leaf_data = 0, near_field = 0, translation = 0, patterns = 0, total = 0;
};

struct ApplyTimings {
  double permute = 0, near = 0, leaf_aggregate = 0, upward = 0, translate = 0, downward = 0, leaf_receive = 0, total = 0;
};

class MlfmaOperator final : public rka::LinearOperator {
public:
  // `pm` must outlive the operator (the Assembler keeps references to pm.mesh and pm.rwg).
  MlfmaOperator(const geometry::PreparedMesh& pm, double k, mom::Formulation form, double alpha, const MlfmaOptions& opt = {},
                ProgressFn progress = {});
  ~MlfmaOperator() override;
  MlfmaOperator(const MlfmaOperator&) = delete;
  MlfmaOperator& operator=(const MlfmaOperator&) = delete;
  MlfmaOperator(MlfmaOperator&&) = delete;
  MlfmaOperator& operator=(MlfmaOperator&&) = delete;

  index_t size() const override;
  // y = Z x  (thread-parallel inside; not safe to call concurrently on the same object: the pattern buffers are shared).
  void apply(const VectorXc& x, VectorXc& y) const override;

  // y = Z x for kLanes = 8 vectors at once (block vectors, rka/linear_operator.hpp).  Available when the near field and all
  // levels are single precision (digits <= 3 on 0.25 lambda boxes).  The pattern buffers of the block path (8 x patterns_in/out of
  // memory_report()) are allocated by the first call.  Not safe to call concurrently.
  bool has_block() const override;
  void apply_block(const float* x, float* y) const override;

  // Same Assembler (same k, formulation, alpha, quadrature) used for near-field entries: use it
  // for plane_wave_rhs() so RHS and operator scaling match.
  const mom::Assembler& assembler() const;
  mom::Formulation formulation() const;  // resolved (never Auto)

  // Near-field matrix (exactly one is non-null depending on near_field_single).
  const Eigen::SparseMatrix<cplxf, Eigen::RowMajor>* near_field_single() const;
  const Eigen::SparseMatrix<cplx, Eigen::RowMajor>* near_field_double() const;

  // Leaf-box id for each unknown (for BlockPartition::from_labels in the block-Jacobi preconditioner).
  const std::vector<int>& leaf_box_of_unknown() const;

  int levels() const;                   // number of octree levels (0 .. leaf)
  std::size_t memory_bytes() const;     // total bytes held by the operator (near field + patterns + tables)
  double setup_seconds() const;

  // --- diagnostics / extensions
  MemoryReport memory_report() const;
  void print_memory_report(std::ostream& os) const;
  const SetupTimings& setup_timings() const;
  const ApplyTimings& last_apply_timings() const;  // of the most recent apply()
  std::vector<LevelInfo> level_info() const;
  int leaf_level() const;
  std::int64_t num_leaf_boxes() const;
  std::int64_t near_field_nnz() const;
  // Far-field part only (y = Z_far x), original order; used by tests and diagnostics.
  void apply_far(const VectorXc& x, VectorXc& y) const;
  // Near-field part only.
  void apply_near(const VectorXc& x, VectorXc& y) const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rka::mlfma
