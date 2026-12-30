#pragma once
// Kernels on block vectors (kLanes = 8 complex vectors in one array, see rka/linear_operator.hpp): sparse matrix times
// block vector, block inner products V^H W and block updates W -= V H.  GCC / Clang vector extension, any instruction set.
#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif
#include "rka/linear_operator.hpp"

namespace rka::solver {

typedef float v8f __attribute__((vector_size(32), may_alias));
static_assert(kLanes == 8);

// 64-byte aligned float array, first touched by the threads that use it (static schedule).
class AlignedBuf {
public:
  AlignedBuf() = default;
  explicit AlignedBuf(std::size_t n) { reset(n); }
  AlignedBuf(AlignedBuf&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
  AlignedBuf& operator=(AlignedBuf&& o) noexcept { std::swap(p_, o.p_); std::swap(n_, o.n_); return *this; }
  AlignedBuf(const AlignedBuf&) = delete;
  AlignedBuf& operator=(const AlignedBuf&) = delete;
  ~AlignedBuf() { release(p_); }
  void reset(std::size_t n) {
    if (n == n_) return;
    release(p_);
    p_ = nullptr;
    n_ = 0;
    if (n == 0) return;
    p_ = static_cast<float*>(acquire((n * sizeof(float) + 63) / 64 * 64));
    if (!p_) throw std::bad_alloc();
    n_ = n;
    zero();
  }
  void zero() {
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>((n_ + 16383) / 16384); ++c) {
      const std::size_t a = static_cast<std::size_t>(c) * 16384;
      std::memset(p_ + a, 0, std::min<std::size_t>(16384, n_ - a) * sizeof(float));
    }
  }
  float* data() { return p_; }
  const float* data() const { return p_; }
  std::size_t size() const { return n_; }
  std::size_t bytes() const { return n_ * sizeof(float); }
private:
#ifdef _WIN32
  static void* acquire(std::size_t bytes) { return _aligned_malloc(bytes, 64); }  // NOLINT(cppcoreguidelines-owning-memory,cppcoreguidelines-no-malloc): the allocator of the pool
  static void release(void* p) { _aligned_free(p); }  // NOLINT(cppcoreguidelines-owning-memory,cppcoreguidelines-no-malloc): the allocator of the pool
#else
  static void* acquire(std::size_t bytes) { return std::aligned_alloc(64, bytes); }  // NOLINT(cppcoreguidelines-owning-memory,cppcoreguidelines-no-malloc): the allocator of the pool
  static void release(void* p) { std::free(p); }  // NOLINT(cppcoreguidelines-owning-memory,cppcoreguidelines-no-malloc): the allocator of the pool
#endif
  float* p_ = nullptr;
  std::size_t n_ = 0;
};

namespace detail {

// Y = A X, A in CSR with complex<float> values, X and Y block vectors.
template <class IO, class IC>
void csr_spmm(index_t n, const IO* outer, const IC* col, const std::complex<float>* val, const float* x, float* y) {
#pragma omp parallel for schedule(dynamic, 512)
  for (index_t i = 0; i < n; ++i) {
    v8f a0{}, a1{}, a2{}, a3{}, b0{}, b1{}, b2{}, b3{};
    index_t p = outer[i];
    const index_t e = outer[i + 1];
    for (; p + 1 < e; p += 2) {
      const v8f* X = reinterpret_cast<const v8f*>(x + 16 * static_cast<std::size_t>(col[p]));
      const v8f* U = reinterpret_cast<const v8f*>(x + 16 * static_cast<std::size_t>(col[p + 1]));
      const float vr = val[p].real(), vi = val[p].imag(), ur = val[p + 1].real(), ui = val[p + 1].imag();
      a0 += vr * X[0]; a1 += vi * X[1]; a2 += vr * X[1]; a3 += vi * X[0];
      b0 += ur * U[0]; b1 += ui * U[1]; b2 += ur * U[1]; b3 += ui * U[0];
    }
    if (p < e) {
      const v8f* X = reinterpret_cast<const v8f*>(x + 16 * static_cast<std::size_t>(col[p]));
      const float vr = val[p].real(), vi = val[p].imag();
      a0 += vr * X[0]; a1 += vi * X[1]; a2 += vr * X[1]; a3 += vi * X[0];
    }
    v8f* Y = reinterpret_cast<v8f*>(y + 16 * static_cast<std::size_t>(i));
    Y[0] = (a0 + b0) - (a1 + b1);
    Y[1] = (a2 + b2) + (a3 + b3);
  }
}

// G[8][16] += V[n0..n1)^H W: G[a][r] = Re, G[a][8 + r] = Im of sum_n conj(V_a[n]) W_r[n].
inline void block_dot(const float* V, const float* W, index_t n0, index_t n1, double* G) {
  for (int h = 0; h < 8; h += 2) {
    v8f r0{}, r1{}, i0{}, i1{}, s0{}, s1{}, j0{}, j1{};
    for (index_t n = n0; n < n1; ++n) {
      const float* v = V + 16 * n;
      const v8f* w = reinterpret_cast<const v8f*>(W + 16 * n);
      r0 += v[h] * w[0]; r1 += v[h + 8] * w[1]; i0 += v[h] * w[1]; i1 += v[h + 8] * w[0];
      s0 += v[h + 1] * w[0]; s1 += v[h + 9] * w[1]; j0 += v[h + 1] * w[1]; j1 += v[h + 9] * w[0];
    }
    const v8f R0 = r0 + r1, I0 = i0 - i1, R1 = s0 + s1, I1 = j0 - j1;
    for (int r = 0; r < 8; ++r) {
      G[16 * h + r] += R0[r];
      G[16 * h + 8 + r] += I0[r];
      G[16 * (h + 1) + r] += R1[r];
      G[16 * (h + 1) + 8 + r] += I1[r];
    }
  }
}

// W[n0..n1) += V C, C[8][16] as in block_dot (row a: coefficients of V_a for the 8 columns of W).
inline void block_axpy(const float* V, const float* C, float* W, index_t n0, index_t n1) {
  const v8f* c = reinterpret_cast<const v8f*>(C);
  for (index_t n = n0; n < n1; ++n) {
    const float* v = V + 16 * n;
    v8f* w = reinterpret_cast<v8f*>(W + 16 * n);
    v8f r0{}, r1{}, i0{}, i1{}, s0{}, s1{}, j0{}, j1{};
#pragma GCC unroll 4
    for (int a = 0; a < 8; a += 2) {
      const v8f cr = c[std::ptrdiff_t{2} * a], ci = c[2 * a + 1], dr = c[2 * a + 2], di = c[2 * a + 3];
      r0 += v[a] * cr; r1 += v[a + 8] * ci; i0 += v[a] * ci; i1 += v[a + 8] * cr;
      s0 += v[a + 1] * dr; s1 += v[a + 9] * di; j0 += v[a + 1] * di; j1 += v[a + 9] * dr;
    }
    w[0] += (r0 + s0) - (r1 + s1);
    w[1] += (i0 + j0) + (i1 + j1);
  }
}

}  // namespace detail
}  // namespace rka::solver
