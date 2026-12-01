#pragma once
// Block-Jacobi preconditioner: dense diagonal blocks (e.g. one per MLFMA leaf box) extracted
// from the near-field matrix, LU-factorised once (partial pivoting), applied block-parallel.
// Storage scalar is a template parameter: cplxf halves memory/bandwidth while the vectors that
// enter and leave apply() stay in double precision.
#include <algorithm>
#include <cmath>
#include <limits>
#include <iostream>
#include <stdexcept>
#include <Eigen/Dense>
#include <Eigen/SparseCore>
#include "rka/linear_operator.hpp"
#include "rka/solver/common.hpp"
#include "rka/solver/sparse_utils.hpp"

namespace rka::solver {

struct BlockJacobiOptions {
  // A block whose smallest |U_ii| falls below rel_pivot_tol * (largest |A_ij| of the block) is
  // regularised by adding rel_shift * max|A| to its diagonal and refactorised (counted in
  // num_regularized()). Unknowns not listed in the partition become 1x1 blocks.
  double rel_pivot_tol = 1e-10;
  double rel_shift = 1e-6;
};

template <class Scalar = cplxf>
class BlockJacobiPreconditioner final : public Preconditioner {
  static_assert(std::is_same_v<Scalar, cplx> || std::is_same_v<Scalar, cplxf>);
  using DMat = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
  using DVec = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;

public:
  // From the sparse near-field matrix.
  template <class S, class I>
  BlockJacobiPreconditioner(const Eigen::SparseMatrix<S, Eigen::RowMajor, I>& A, const BlockPartition& part,
                            const BlockJacobiOptions& opt = {}) {
    using SpM = Eigen::SparseMatrix<S, Eigen::RowMajor, I>;
    if (A.rows() != A.cols()) throw std::invalid_argument("BlockJacobi: matrix must be square");
    n_ = A.rows();
    setup_partition(part);
    auto extract = [&](index_t b, Eigen::Map<DMat>& blk) {
      const index_t lo = off_[b], nb = off_[b + 1] - off_[b];
      blk.setZero();
      for (index_t li = 0; li < nb; ++li) {
        const index_t gi = idx_[lo + li];
        for (typename SpM::InnerIterator it(A, gi); it; ++it) {
          if (block_of_[it.col()] != b) continue;
          blk(li, pos_[it.col()]) = detail::from_cplx<Scalar>(detail::to_cplx(it.value()));
        }
      }
    };
    factorize(opt, extract);
  }

  // From a dense matrix (testing / small problems).
  BlockJacobiPreconditioner(const MatrixXc& A, const BlockPartition& part, const BlockJacobiOptions& opt = {}) {
    n_ = A.rows();
    setup_partition(part);
    auto extract = [&](index_t b, Eigen::Map<DMat>& blk) {
      const index_t lo = off_[b], nb = off_[b + 1] - off_[b];
      for (index_t i = 0; i < nb; ++i)
        for (index_t j = 0; j < nb; ++j) blk(i, j) = detail::from_cplx<Scalar>(A(idx_[lo + i], idx_[lo + j]));
    };
    factorize(opt, extract);
  }

  index_t size() const override { return n_; }

  void apply(const VectorXc& r, VectorXc& z) const override {
    z.resize(n_);
    const index_t nblk = static_cast<index_t>(off_.size()) - 1;
#pragma omp parallel
    {
      DVec buf(max_nb_), sol(max_nb_);
#pragma omp for schedule(dynamic, 16)
      for (index_t b = 0; b < nblk; ++b) {
        const index_t lo = off_[b], nb = off_[b + 1] - off_[b];
        const int* piv = piv_.data() + lo;
        for (index_t i = 0; i < nb; ++i) {
          const cplx v = r[idx_[lo + i]];
          buf[piv[i]] = Scalar(typename Scalar::value_type(v.real()), typename Scalar::value_type(v.imag()));
        }
        Eigen::Map<const DMat> LU(lu_.data() + lu_off_[b], nb, nb);
        auto x = buf.head(nb);
        LU.template triangularView<Eigen::UnitLower>().solveInPlace(x);
        LU.template triangularView<Eigen::Upper>().solveInPlace(x);
        for (index_t i = 0; i < nb; ++i) z[idx_[lo + i]] = cplx(double(x[i].real()), double(x[i].imag()));
      }
    }
  }

  index_t num_blocks() const { return static_cast<index_t>(off_.size()) - 1; }
  index_t max_block_size() const { return max_nb_; }
  index_t num_regularized() const { return num_regularized_; }
  double setup_seconds() const { return setup_seconds_; }
  std::size_t memory_bytes() const {
    return lu_.capacity() * sizeof(Scalar) + (piv_.capacity() * sizeof(int)) +
           (idx_.capacity() + off_.capacity() + lu_off_.capacity()) * sizeof(index_t);
  }

private:
  void setup_partition(const BlockPartition& part) {
    // Blocks = partition blocks + singleton blocks for unassigned unknowns.
    block_of_.assign(n_, -1);
    pos_.assign(n_, 0);
    off_.assign(1, 0);
    idx_.clear();
    idx_.reserve(n_);
    index_t b = 0;
    for (index_t pb = 0; pb < part.num_blocks(); ++pb) {
      const index_t s = part.offsets[pb], e = part.offsets[pb + 1];
      if (e == s) continue;
      for (index_t q = s; q < e; ++q) {
        const index_t g = part.indices[q];
        if (g < 0 || g >= n_) throw std::invalid_argument("BlockJacobi: partition index out of range");
        if (block_of_[g] != -1) throw std::invalid_argument("BlockJacobi: unknown listed in more than one block");
        block_of_[g] = static_cast<std::int32_t>(b);
        pos_[g] = static_cast<std::int32_t>(q - s);
        idx_.push_back(g);
      }
      off_.push_back(static_cast<index_t>(idx_.size()));
      ++b;
    }
    for (index_t g = 0; g < n_; ++g) {
      if (block_of_[g] != -1) continue;
      block_of_[g] = static_cast<std::int32_t>(b);
      pos_[g] = 0;
      idx_.push_back(g);
      off_.push_back(static_cast<index_t>(idx_.size()));
      ++b;
    }
    max_nb_ = 0;
    lu_off_.assign(b + 1, 0);
    for (index_t q = 0; q < b; ++q) {
      const index_t nb = off_[q + 1] - off_[q];
      max_nb_ = std::max(max_nb_, nb);
      lu_off_[q + 1] = lu_off_[q] + nb * nb;
    }
  }

  template <class Extract>
  void factorize(const BlockJacobiOptions& opt, Extract&& extract) {
    detail::Timer timer;
    const index_t nblk = static_cast<index_t>(off_.size()) - 1;
    lu_.assign(lu_off_.back(), Scalar(0));
    piv_.assign(n_, 0);
    index_t reg = 0;
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : reg)
    for (index_t b = 0; b < nblk; ++b) {
      const index_t nb = off_[b + 1] - off_[b];
      Eigen::Map<DMat> blk(lu_.data() + lu_off_[b], nb, nb);
      extract(b, blk);
      const double amax = blk.cwiseAbs().maxCoeff();
      DMat backup;
      for (int attempt = 0; attempt < 2; ++attempt) {
        if (attempt == 1) {
          blk = backup;
          const double d = opt.rel_shift * (amax > 0 ? amax : 1.0);
          for (index_t i = 0; i < nb; ++i) blk(i, i) += Scalar(typename Scalar::value_type(d));
          ++reg;
        } else {
          backup = blk;
        }
        Eigen::PartialPivLU<Eigen::Ref<DMat>> lu(blk);
        const auto& U = lu.matrixLU();
        double umin = std::numeric_limits<double>::infinity();
        for (index_t i = 0; i < nb; ++i) umin = std::min(umin, double(std::abs(U(i, i))));
        const bool ok = amax > 0 && umin > opt.rel_pivot_tol * amax && std::isfinite(umin);
        if (ok || attempt == 1) {
          const auto& ind = lu.permutationP().indices();
          for (index_t i = 0; i < nb; ++i) piv_[off_[b] + i] = ind[i];
          break;
        }
      }
    }
    num_regularized_ = reg;
    setup_seconds_ = timer.seconds();
    std::vector<std::int32_t>().swap(block_of_);  // only needed during setup
    std::vector<std::int32_t>().swap(pos_);
  }

  index_t n_ = 0;
  index_t max_nb_ = 0;
  std::vector<index_t> off_, idx_, lu_off_;
  std::vector<std::int32_t> block_of_;
  std::vector<std::int32_t> pos_;
  std::vector<Scalar> lu_;
  std::vector<int> piv_;
  index_t num_regularized_ = 0;
  double setup_seconds_ = 0.0;
};

}  // namespace rka::solver
