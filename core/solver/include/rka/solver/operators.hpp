#pragma once
// LinearOperator helpers: mixed-precision sparse operator, matvec-counting wrapper,
// internal CSR container + OpenMP SpMV kernel shared by the preconditioners.
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>
#include <Eigen/SparseCore>
#include "rka/linear_operator.hpp"
#include "rka/types.hpp"
#include "rka/solver/vector_ops.hpp"

namespace rka::solver {

namespace detail {
template <class S> inline cplx to_cplx(const std::complex<S>& v) { return {double(v.real()), double(v.imag())}; }
template <class S> inline cplx to_cplx(const S& v) { return {double(v), 0.0}; }

template <class S>
inline S from_cplx(const cplx& v) {
  if constexpr (std::is_same_v<S, cplx> || std::is_same_v<S, cplxf>) return S(typename S::value_type(v.real()), typename S::value_type(v.imag()));
  else return S(v.real());
}

// y = A x for a CSR matrix with stored scalar S (float/double, real or complex) and double
// complex vectors. Accumulation is always in double. `nnz_per_row` may be null (compressed).
template <class S, class IO, class IC>
void csr_spmv(index_t n, const IO* outer, const IO* inner_nnz, const IC* col, const S* val,
              const cplx* x, cplx* y) {
#pragma omp parallel for schedule(static) if (n >= kParallelThreshold / 16)
  for (index_t i = 0; i < n; ++i) {
    const index_t b = outer[i];
    const index_t e = inner_nnz ? b + inner_nnz[i] : index_t(outer[i + 1]);
    double sr = 0.0, si = 0.0;
    for (index_t p = b; p < e; ++p) {
      const cplx a = to_cplx(val[p]);
      const cplx xv = x[col[p]];
      sr += a.real() * xv.real() - a.imag() * xv.imag();
      si += a.real() * xv.imag() + a.imag() * xv.real();
    }
    y[i] = cplx(sr, si);
  }
}
}  // namespace detail

// y = A x for an Eigen row-major sparse matrix of ANY stored scalar (e.g. complex<float> near
// field of MLFMA) applied to double-precision complex vectors. Non-owning by default
// (the matrix must outlive the operator); the rvalue / shared_ptr constructors take ownership.
template <class Scalar = cplx, class StorageIndex = int>
class SparseOperator final : public LinearOperator {
public:
  using Matrix = Eigen::SparseMatrix<Scalar, Eigen::RowMajor, StorageIndex>;
  explicit SparseOperator(const Matrix& A) : A_(&A, [](const Matrix*) {}) { check(); }
  explicit SparseOperator(Matrix&& A) : A_(std::make_shared<Matrix>(std::move(A))) { check(); }
  explicit SparseOperator(std::shared_ptr<const Matrix> A) : A_(std::move(A)) { check(); }

  index_t size() const override { return A_->rows(); }
  void apply(const VectorXc& x, VectorXc& y) const override {
    y.resize(A_->rows());
    detail::csr_spmv<Scalar, StorageIndex, StorageIndex>(A_->rows(), A_->outerIndexPtr(), A_->innerNonZeroPtr(),
                                           A_->innerIndexPtr(), A_->valuePtr(), x.data(), y.data());
  }
  const Matrix& matrix() const { return *A_; }
  std::size_t memory_bytes() const {
    return std::size_t(A_->nonZeros()) * (sizeof(Scalar) + sizeof(StorageIndex));
  }
private:
  void check() const {
    if (A_->rows() != A_->cols()) throw std::invalid_argument("SparseOperator: matrix must be square");
  }
  std::shared_ptr<const Matrix> A_;
};

// Wraps a LinearOperator and counts applications (thread-safe counter).
class CountingOperator final : public LinearOperator {
public:
  explicit CountingOperator(const LinearOperator& op) : op_(op) {}
  index_t size() const override { return op_.size(); }
  void apply(const VectorXc& x, VectorXc& y) const override {
    count_.fetch_add(1, std::memory_order_relaxed);
    op_.apply(x, y);
  }
  long count() const { return count_.load(); }
  void reset() { count_ = 0; }
private:
  const LinearOperator& op_;
  mutable std::atomic<long> count_{0};
};

// Same for preconditioners.
class CountingPreconditioner final : public Preconditioner {
public:
  explicit CountingPreconditioner(const Preconditioner& p) : p_(p) {}
  index_t size() const override { return p_.size(); }
  void apply(const VectorXc& r, VectorXc& z) const override {
    count_.fetch_add(1, std::memory_order_relaxed);
    p_.apply(r, z);
  }
  long count() const { return count_.load(); }
  void reset() { count_ = 0; }
private:
  const Preconditioner& p_;
  mutable std::atomic<long> count_{0};
};

// Row-compressed sparse matrix with explicit 64-bit row pointers, 32-bit columns and an
// arbitrary stored scalar. Used for ILU / SAI factors and preconditioner SpMV.
template <class Scalar>
struct CsrMatrix {
  index_t n = 0;
  std::vector<std::int64_t> rowptr;
  std::vector<std::int32_t> col;
  std::vector<Scalar> val;
  index_t nnz() const { return rowptr.empty() ? 0 : rowptr.back(); }
  std::size_t memory_bytes() const {
    return rowptr.capacity() * sizeof(std::int64_t) + col.capacity() * sizeof(std::int32_t) +
           val.capacity() * sizeof(Scalar);
  }
  void spmv(const VectorXc& x, VectorXc& y) const {
    y.resize(n);
    detail::csr_spmv<Scalar, std::int64_t, std::int32_t>(
        n, rowptr.data(), static_cast<const std::int64_t*>(nullptr), col.data(), val.data(), x.data(), y.data());
  }
};

}  // namespace rka::solver
