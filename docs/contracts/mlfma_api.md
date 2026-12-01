# Contract: MLFMA C++ API (core/mlfma ↔ apps/rka_solve)

Library target `rka_mlfma` (alias `rka::mlfma`), header `rka/mlfma/mlfma.hpp`, namespace
`rka::mlfma`. Links `rka::mom`, `rka::geometry`, `rka::solver`.
`apps/rka_solve` links it only `if(TARGET rka_mlfma)` and then defines `RKA_HAVE_MLFMA=1`.

```cpp
namespace rka::mlfma {

struct MlfmaOptions {
  int    digits = 3;                    // target accuracy (number of digits) of far interactions
  double leaf_box_wavelengths = 0.25;   // finest box edge in wavelengths
  bool   near_field_single = true;      // store near-field matrix as complex<float>
  int    num_threads = 0;               // 0 = OpenMP default
  mom::AssemblyOptions assembly{};      // quadrature for near-field entries / RHS
};

// progress(stage, fraction): stage in {"tree","near_field","translation","patterns"}; fraction in [0,1].
using ProgressFn = std::function<void(const std::string& stage, double fraction)>;

class MlfmaOperator final : public rka::LinearOperator {
public:
  MlfmaOperator(const geometry::PreparedMesh& pm, double k,
                mom::Formulation form, double alpha,
                const MlfmaOptions& opt = {}, ProgressFn progress = {});
  index_t size() const override;
  void apply(const VectorXc& x, VectorXc& y) const override;   // y = Z x  (thread-parallel inside)

  // Same Assembler (same k, formulation, alpha, quadrature) used for near-field entries: use it
  // for plane_wave_rhs() so RHS and operator scaling match.
  const mom::Assembler& assembler() const;
  mom::Formulation formulation() const;                          // resolved (never Auto)

  // Near-field matrix (exactly one is non-null depending on near_field_single).
  const Eigen::SparseMatrix<cplxf, Eigen::RowMajor>* near_field_single() const;
  const Eigen::SparseMatrix<cplx,  Eigen::RowMajor>* near_field_double() const;

  // Leaf-box id for each unknown (for BlockPartition::from_labels in the block-Jacobi preconditioner).
  const std::vector<int>& leaf_box_of_unknown() const;

  int levels() const;
  std::size_t memory_bytes() const;     // total bytes held by the operator (near field + patterns + tables)
  double setup_seconds() const;
};

}  // namespace rka::mlfma
```

The far-field evaluation after solving uses `mom::FarFieldEvaluator` on the coefficient vector
(same as dense MoM), so it is not part of this API.
