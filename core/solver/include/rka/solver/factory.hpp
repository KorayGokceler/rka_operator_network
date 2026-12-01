#pragma once
// String-driven construction of solvers / preconditioners (matches the "solver" block of job.json).
#include <algorithm>
#include <memory>
#include <string>
#include "rka/solver/bicgstab.hpp"
#include "rka/solver/block_jacobi.hpp"
#include "rka/solver/diagonal.hpp"
#include "rka/solver/gmres.hpp"
#include "rka/solver/ilu0.hpp"
#include "rka/solver/sai.hpp"

namespace rka::solver {

enum class SolverType { GMRES, FGMRES, BiCGStab };
enum class PrecondType { None, Jacobi, BlockJacobi, ILU0, SAI };

inline SolverType parse_solver_type(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
  if (s == "gmres") return SolverType::GMRES;
  if (s == "fgmres") return SolverType::FGMRES;
  if (s == "bicgstab") return SolverType::BiCGStab;
  throw std::invalid_argument("unknown iterative solver type: " + s + " (direct is handled by DenseLUSolver)");
}
inline PrecondType parse_precond_type(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
  if (s == "none") return PrecondType::None;
  if (s == "jacobi" || s == "diagonal") return PrecondType::Jacobi;
  if (s == "block_jacobi") return PrecondType::BlockJacobi;
  if (s == "ilu0") return PrecondType::ILU0;
  if (s == "sai") return PrecondType::SAI;
  throw std::invalid_argument("unknown preconditioner type: " + s + " ('auto' must be resolved by the caller)");
}

inline SolverResult solve(SolverType type, const LinearOperator& A, const VectorXc& b, VectorXc& x,
                          const SolverOptions& opt = {}, const Preconditioner* M = nullptr) {
  switch (type) {
    case SolverType::GMRES: return gmres(A, b, x, opt, M);
    case SolverType::FGMRES: return fgmres(A, b, x, opt, M);
    case SolverType::BiCGStab: return bicgstab(A, b, x, opt, M);
  }
  throw std::logic_error("unreachable");
}

struct PreconditionerConfig {
  PrecondType type = PrecondType::BlockJacobi;
  const BlockPartition* partition = nullptr;  // required for BlockJacobi
  BlockJacobiOptions block_jacobi;
  ILU0Options ilu0;
  SAIOptions sai;
};

// Builds the preconditioner from the near-field matrix; Scalar = storage precision of the factors.
// Returns nullptr for PrecondType::None.
template <class Scalar = cplxf, class S, class I>
std::unique_ptr<Preconditioner> make_preconditioner(const Eigen::SparseMatrix<S, Eigen::RowMajor, I>& A,
                                                    const PreconditionerConfig& cfg) {
  switch (cfg.type) {
    case PrecondType::None: return nullptr;
    case PrecondType::Jacobi: return std::make_unique<DiagonalPreconditioner>(A);
    case PrecondType::BlockJacobi: {
      if (!cfg.partition) throw std::invalid_argument("make_preconditioner: BlockJacobi needs a partition");
      return std::make_unique<BlockJacobiPreconditioner<Scalar>>(A, *cfg.partition, cfg.block_jacobi);
    }
    case PrecondType::ILU0: return std::make_unique<ILU0Preconditioner<Scalar>>(A, cfg.ilu0);
    case PrecondType::SAI: return std::make_unique<SAIPreconditioner<Scalar>>(A, cfg.sai);
  }
  return nullptr;
}

}  // namespace rka::solver
