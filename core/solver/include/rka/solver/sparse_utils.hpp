#pragma once
// Conversions between Eigen row-major sparse matrices and the internal CsrMatrix.
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <Eigen/SparseCore>
#include "rka/solver/operators.hpp"

namespace rka::solver {

// Partition of the unknowns into blocks, CSR-like: block b owns indices[offsets[b] .. offsets[b+1]).
// Typical use: one block per MLFMA leaf box.
struct BlockPartition {
  std::vector<index_t> offsets{0};
  std::vector<index_t> indices;

  index_t num_blocks() const { return static_cast<index_t>(offsets.size()) - 1; }
  index_t block_size(index_t b) const { return offsets[b + 1] - offsets[b]; }

  static BlockPartition from_lists(const std::vector<std::vector<index_t>>& lists) {
    BlockPartition p;
    p.offsets.assign(1, 0);
    for (const auto& l : lists) {
      p.indices.insert(p.indices.end(), l.begin(), l.end());
      p.offsets.push_back(static_cast<index_t>(p.indices.size()));
    }
    return p;
  }
  // Consecutive blocks of (at most) block_size unknowns: [0,bs), [bs,2bs), ...
  static BlockPartition contiguous(index_t n, index_t block_size) {
    BlockPartition p;
    p.indices.resize(n);
    std::iota(p.indices.begin(), p.indices.end(), index_t(0));
    for (index_t s = 0; s < n; s += block_size) p.offsets.push_back(std::min(n, s + block_size));
    return p;
  }
  // Group unknowns by integer label (e.g. leaf-box id of every unknown); labels < 0 are skipped
  // (those unknowns become singleton blocks in BlockJacobiPreconditioner). Block order = label order.
  template <class Label>
  static BlockPartition from_labels(const std::vector<Label>& labels) {
    Label maxl = -1;
    for (auto l : labels) maxl = std::max(maxl, l);
    std::vector<index_t> cnt(static_cast<std::size_t>(maxl + 2), 0);
    for (auto l : labels) if (l >= 0) ++cnt[l + 1];
    for (std::size_t i = 1; i < cnt.size(); ++i) cnt[i] += cnt[i - 1];
    BlockPartition p;
    p.offsets.assign(cnt.begin(), cnt.begin() + (maxl + 2));
    p.indices.resize(cnt.back());
    std::vector<index_t> fill(cnt.begin(), cnt.end() - 1);
    for (std::size_t i = 0; i < labels.size(); ++i)
      if (labels[i] >= 0) p.indices[fill[labels[i]]++] = static_cast<index_t>(i);
    if (maxl < 0) p.offsets.assign(1, 0);
    return p;
  }
};

namespace detail {

// Copy of an Eigen row-major sparse matrix (any scalar / index type) into CsrMatrix<Scalar>.
// If sort_cols, entries within a row are sorted by column. If add_diag, a missing diagonal
// entry is inserted (value zero). Entries with col outside [col_lo, col_hi) are dropped when the
// range is restricted (used by the domain-decomposed ILU).
template <class Scalar, class S2, class I2>
CsrMatrix<Scalar> to_csr(const Eigen::SparseMatrix<S2, Eigen::RowMajor, I2>& A, bool sort_cols,
                         bool add_diag, const std::vector<index_t>* part_bounds = nullptr) {
  using SpM = Eigen::SparseMatrix<S2, Eigen::RowMajor, I2>;
  if (A.rows() != A.cols()) throw std::invalid_argument("matrix must be square");
  const index_t n = A.rows();
  CsrMatrix<Scalar> C;
  C.n = n;
  C.rowptr.assign(n + 1, 0);
  // row -> partition range (for restricted copies)
  std::vector<std::int32_t> part_of;
  if (part_bounds) {
    part_of.resize(n);
    for (std::size_t q = 0; q + 1 < part_bounds->size(); ++q)
      for (index_t i = (*part_bounds)[q]; i < (*part_bounds)[q + 1]; ++i) part_of[i] = std::int32_t(q);
  }
  auto in_range = [&](index_t i, index_t j) { return !part_bounds || part_of[i] == part_of[j]; };

#pragma omp parallel for schedule(static)
  for (index_t i = 0; i < n; ++i) {
    std::int64_t c = 0;
    bool has_diag = false;
    for (typename SpM::InnerIterator it(A, i); it; ++it) {
      if (!in_range(i, it.col())) continue;
      ++c;
      if (it.col() == i) has_diag = true;
    }
    if (add_diag && !has_diag) ++c;
    C.rowptr[i + 1] = c;
  }
  for (index_t i = 0; i < n; ++i) C.rowptr[i + 1] += C.rowptr[i];
  C.col.resize(C.rowptr[n]);
  C.val.resize(C.rowptr[n]);
#pragma omp parallel
  {
    std::vector<std::pair<std::int32_t, Scalar>> row;
#pragma omp for schedule(static)
    for (index_t i = 0; i < n; ++i) {
      row.clear();
      bool has_diag = false;
      for (typename SpM::InnerIterator it(A, i); it; ++it) {
        if (!in_range(i, it.col())) continue;
        row.emplace_back(std::int32_t(it.col()), from_cplx<Scalar>(to_cplx(it.value())));
        if (it.col() == i) has_diag = true;
      }
      if (add_diag && !has_diag) row.emplace_back(std::int32_t(i), Scalar(0));
      if (sort_cols) std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      std::int64_t p = C.rowptr[i];
      for (auto& e : row) {
        C.col[p] = e.first;
        C.val[p] = e.second;
        ++p;
      }
    }
  }
  return C;
}

}  // namespace detail
}  // namespace rka::solver
