#include "rka/mlfma/near_field.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace rka::mlfma {

std::int64_t near_field_nnz(const Octree& tree) {
  const OctreeLevel& L = tree.leaf();
  std::int64_t nnz = 0;
  for (std::size_t b = 0; b + 1 < tree.leaf_start.size(); ++b) {
    std::int64_t nc = 0;
    for (std::int32_t q = L.near_ptr[b]; q < L.near_ptr[b + 1]; ++q) {
      const auto nb = static_cast<std::size_t>(L.near_idx[static_cast<std::size_t>(q)]);
      nc += tree.leaf_start[nb + 1] - tree.leaf_start[nb];
    }
    nnz += nc * (tree.leaf_start[b + 1] - tree.leaf_start[b]);
  }
  return nnz;
}

template <class Scalar>
void build_near_field(const mom::Assembler& A, const Octree& tree, int nt, Eigen::SparseMatrix<Scalar, Eigen::RowMajor>& out,
                      const std::function<void(double)>& progress) {
  using Sp = Eigen::SparseMatrix<Scalar, Eigen::RowMajor>;
  using SI = typename Sp::StorageIndex;
  const std::int64_t N = A.size();
  const OctreeLevel& L = tree.leaf();
  const std::size_t nbox = L.code.size();
  const std::int64_t nnz = near_field_nnz(tree);
  if (nnz > std::numeric_limits<SI>::max()) throw std::runtime_error("MLFMA near field: number of non-zeros exceeds the 32-bit storage index");
  // row pointers
  std::vector<std::int64_t> ncols(nbox, 0);
  for (std::size_t b = 0; b < nbox; ++b)
    for (std::int32_t q = L.near_ptr[b]; q < L.near_ptr[b + 1]; ++q) {
      const auto nb = static_cast<std::size_t>(L.near_idx[static_cast<std::size_t>(q)]);
      ncols[b] += tree.leaf_start[nb + 1] - tree.leaf_start[nb];
    }
  out.resize(N, N);
  out.resizeNonZeros(static_cast<Eigen::Index>(nnz));
  SI* outer = out.outerIndexPtr();
  {
    std::int64_t acc = 0;
    for (std::int64_t m = 0; m < N; ++m) {
      outer[m] = static_cast<SI>(acc);
      acc += ncols[static_cast<std::size_t>(tree.leaf_of[static_cast<std::size_t>(m)])];
    }
    outer[N] = static_cast<SI>(acc);
  }
  SI* inner = out.innerIndexPtr();
  Scalar* val = out.valuePtr();
  std::atomic<std::size_t> done{0};
  double last_reported = 0.0;
#pragma omp parallel num_threads(nt)
  {
    std::vector<index_t> rows, cols;
    MatrixXc Z;
#pragma omp for schedule(dynamic, 1)
    for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(nbox); ++b) {
      rows.clear();
      cols.clear();
      for (std::int32_t u = tree.leaf_start[static_cast<std::size_t>(b)]; u < tree.leaf_start[static_cast<std::size_t>(b) + 1]; ++u)
        rows.push_back(tree.perm[static_cast<std::size_t>(u)]);
      for (std::int32_t q = L.near_ptr[static_cast<std::size_t>(b)]; q < L.near_ptr[static_cast<std::size_t>(b) + 1]; ++q) {
        const auto nb = static_cast<std::size_t>(L.near_idx[static_cast<std::size_t>(q)]);
        for (std::int32_t u = tree.leaf_start[nb]; u < tree.leaf_start[nb + 1]; ++u) cols.push_back(tree.perm[static_cast<std::size_t>(u)]);
      }
      std::sort(cols.begin(), cols.end());
      A.fill_block(rows, cols, Z);
      for (std::size_t r = 0; r < rows.size(); ++r) {
        const std::size_t off = static_cast<std::size_t>(outer[rows[r]]);
        for (std::size_t c = 0; c < cols.size(); ++c) {
          inner[off + c] = static_cast<SI>(cols[c]);
          const cplx z = Z(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c));
          val[off + c] = Scalar(static_cast<typename Scalar::value_type>(z.real()), static_cast<typename Scalar::value_type>(z.imag()));
        }
      }
      const std::size_t d = ++done;
      if (progress && (d % std::max<std::size_t>(1, nbox / 100) == 0)) {
#pragma omp critical(rka_mlfma_progress)
        {
          const double f = static_cast<double>(d) / static_cast<double>(nbox);
          if (f > last_reported) {
            last_reported = f;
            progress(f);
          }
        }
      }
    }
  }
  if (progress) progress(1.0);
}

template <class Scalar>
void near_field_apply(const Eigen::SparseMatrix<Scalar, Eigen::RowMajor>& A, const cplx* x, cplx* y, int nt) {
  const auto* outer = A.outerIndexPtr();
  const auto* inner = A.innerIndexPtr();
  const Scalar* val = A.valuePtr();
  const std::ptrdiff_t n = A.rows();
#pragma omp parallel for num_threads(nt) schedule(dynamic, 512)
  for (std::ptrdiff_t i = 0; i < n; ++i) {
    double ar = 0, ai = 0;
    const std::ptrdiff_t e1 = outer[i + 1];
    for (std::ptrdiff_t e = outer[i]; e < e1; ++e) {
      const double vr = val[e].real(), vi = val[e].imag();
      const cplx xv = x[inner[e]];
      ar += vr * xv.real() - vi * xv.imag();
      ai += vr * xv.imag() + vi * xv.real();
    }
    y[i] = cplx(ar, ai);
  }
}

template void build_near_field<cplxf>(const mom::Assembler&, const Octree&, int, Eigen::SparseMatrix<cplxf, Eigen::RowMajor>&, const std::function<void(double)>&);
template void build_near_field<cplx>(const mom::Assembler&, const Octree&, int, Eigen::SparseMatrix<cplx, Eigen::RowMajor>&, const std::function<void(double)>&);
template void near_field_apply<cplxf>(const Eigen::SparseMatrix<cplxf, Eigen::RowMajor>&, const cplx*, cplx*, int);
template void near_field_apply<cplx>(const Eigen::SparseMatrix<cplx, Eigen::RowMajor>&, const cplx*, cplx*, int);

}  // namespace rka::mlfma
