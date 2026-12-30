#pragma once
// Block GMRES with right preconditioning: up to 8 G right-hand sides share one Krylov space.
//
// Every block step applies the operator to 8 G vectors at once (LinearOperator::apply_block) and enlarges the space by
// 8 G directions which all right-hand sides use, so there are fewer steps than with one GMRES per right-hand side.  The
// basis is single precision (classical Gram-Schmidt with BLAS-3-like kernels + CholQR2); the small least-squares problem is
// double precision.  The residuals reported at the end are the TRUE ones ||b - A x|| / ||b|| (evaluated with apply_block).
// Meant for tol >= 1e-5; for tighter tolerances use gmres().
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>
#include <Eigen/Dense>
#include "rka/linear_operator.hpp"
#include "rka/solver/block_vec.hpp"
#include "rka/solver/common.hpp"

namespace rka::solver {

struct BlockSolverResult {
  bool cancelled = false;
  int block_steps = 0;                       // = operator applications per right-hand side without the residual checks
  int cycles = 0;
  std::vector<bool> converged;               // per right-hand side
  std::vector<double> final_rel_residual;    // true relative residuals
  std::vector<std::vector<double>> residual_history;
  std::vector<int> iterations;               // block step at which the right-hand side first met tol
  double seconds = 0.0;
};

namespace detail {

class BlockKrylov {
public:
  using Blk = std::vector<AlignedBuf>;       // G block vectors = 8 G columns
  BlockKrylov(index_t n, int g) : n_(n), g_(g), s_(8 * g) {}
  Blk make() const {
    Blk b;
    for (int g = 0; g < g_; ++g) b.emplace_back(static_cast<std::size_t>(n_) * 16);
    return b;
  }
  // C = V^H W  (s x s blocks for every basis block in Vs)
  MatrixXc dot(const std::vector<const Blk*>& Vs, const Blk& W) const {
    const int m = static_cast<int>(Vs.size());
    MatrixXc C(m * s_, s_);
    std::vector<double> sum(static_cast<std::size_t>(m) * static_cast<std::size_t>(g_ * g_) * 128, 0.0);
#pragma omp parallel
    {
      std::vector<double> loc(sum.size(), 0.0);
#pragma omp for schedule(static)
      for (index_t c = 0; c < (n_ + kRows - 1) / kRows; ++c) {
        const index_t a = c * kRows, b = std::min<index_t>(n_, a + kRows);
        for (int j = 0; j < m; ++j)
          for (int gv = 0; gv < g_; ++gv)
            for (int gw = 0; gw < g_; ++gw)
              block_dot((*Vs[static_cast<std::size_t>(j)])[static_cast<std::size_t>(gv)].data(), W[static_cast<std::size_t>(gw)].data(), a, b,
                        loc.data() + slot(j, gv, gw));
      }
#pragma omp critical(rka_block_dot)
      for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += loc[i];
    }
    for (int j = 0; j < m; ++j)
      for (int gv = 0; gv < g_; ++gv)
        for (int gw = 0; gw < g_; ++gw) {
          const double* G = sum.data() + slot(j, gv, gw);
          for (int a = 0; a < 8; ++a)
            for (int r = 0; r < 8; ++r) C(j * s_ + gv * 8 + a, gw * 8 + r) = cplx(G[16 * a + r], G[16 * a + 8 + r]);
        }
    return C;
  }
  // W += sign V C
  void axpy(const std::vector<const Blk*>& Vs, const MatrixXc& C, double sign, Blk& W) const {
    const int m = static_cast<int>(Vs.size());
    AlignedBuf cf(static_cast<std::size_t>(m) * static_cast<std::size_t>(g_ * g_) * 128);
    for (int j = 0; j < m; ++j)
      for (int gv = 0; gv < g_; ++gv)
        for (int gw = 0; gw < g_; ++gw) {
          float* G = cf.data() + slot(j, gv, gw);
          for (int a = 0; a < 8; ++a)
            for (int r = 0; r < 8; ++r) {
              const cplx z = sign * C(j * s_ + gv * 8 + a, gw * 8 + r);
              G[16 * a + r] = static_cast<float>(z.real());
              G[16 * a + 8 + r] = static_cast<float>(z.imag());
            }
        }
#pragma omp parallel for schedule(static)
    for (index_t c = 0; c < (n_ + kRows - 1) / kRows; ++c) {
      const index_t a = c * kRows, b = std::min<index_t>(n_, a + kRows);
      for (int j = 0; j < m; ++j)
        for (int gv = 0; gv < g_; ++gv)
          for (int gw = 0; gw < g_; ++gw)
            block_axpy((*Vs[static_cast<std::size_t>(j)])[static_cast<std::size_t>(gv)].data(), cf.data() + slot(j, gv, gw),
                       W[static_cast<std::size_t>(gw)].data(), a, b);
    }
  }
  // W = Q R (CholQR2), Q replaces W through the scratch block T.  Returns false if W is numerically rank deficient.
  // Columns that are exactly zero (padding of an incomplete block) stay zero and get R(i,i) = 0.
  bool qr(Blk& W, MatrixXc& R, Blk& T) const {
    R = MatrixXc::Identity(s_, s_);
    std::vector<bool> zero(static_cast<std::size_t>(s_), false);
    for (int pass = 0; pass < 2; ++pass) {
      MatrixXc G = dot({&W}, W);
      Eigen::VectorXd d(s_);
      for (int i = 0; i < s_; ++i) {
        const double a = std::abs(G(i, i));
        if (pass == 0 && a == 0.0) zero[static_cast<std::size_t>(i)] = true;
        if (zero[static_cast<std::size_t>(i)]) { G.row(i).setZero(); G.col(i).setZero(); G(i, i) = 1.0; }
        d[i] = std::sqrt(std::abs(G(i, i)));
        if (!(d[i] > 0.0) || !std::isfinite(d[i])) return false;
      }
      G = d.cwiseInverse().asDiagonal() * G * d.cwiseInverse().asDiagonal();
      Eigen::LLT<MatrixXc> llt(G);
      if (llt.info() != Eigen::Success) return false;
      MatrixXc U = llt.matrixU();
      if (U.diagonal().cwiseAbs().minCoeff() < 1e-3) return false;      // single precision Gram matrix: cond(W) too large
      U = U * d.asDiagonal();
      const MatrixXc Ui = U.triangularView<Eigen::Upper>().solve(MatrixXc::Identity(s_, s_));
      for (auto& t : T) t.zero();
      axpy({&W}, Ui, 1.0, T);
      std::swap(W, T);
      R = U * R;
    }
    for (int i = 0; i < s_; ++i)
      if (zero[static_cast<std::size_t>(i)]) R(i, i) = 0.0;
    return true;
  }
  Eigen::VectorXd norms(const Blk& W) const {
    Eigen::VectorXd out = Eigen::VectorXd::Zero(s_);
    for (int g = 0; g < g_; ++g) {
      const float* w = W[static_cast<std::size_t>(g)].data();
      double acc[8] = {};
#pragma omp parallel for schedule(static) reduction(+ : acc[:8])
      for (index_t n = 0; n < n_; ++n)
        for (int r = 0; r < 8; ++r) acc[r] += static_cast<double>(w[16 * n + r]) * w[16 * n + r] + static_cast<double>(w[16 * n + 8 + r]) * w[16 * n + 8 + r];
      for (int r = 0; r < 8; ++r) out[8 * g + r] = std::sqrt(acc[r]);
    }
    return out;
  }
  index_t n() const { return n_; }
private:
  static constexpr index_t kRows = 256;
  std::size_t slot(int j, int gv, int gw) const { return (static_cast<std::size_t>(j * g_ + gv) * static_cast<std::size_t>(g_) + static_cast<std::size_t>(gw)) * 128; }
  index_t n_;
  int g_, s_;
};

}  // namespace detail

// Solves A x_i = b_i (columns of B) together.  X: solutions (the start is zero).  opt: tol, max_iter (block steps in
// total), restart (block steps per cycle; the basis takes 64 bytes * N per step and 8 right-hand sides), stop_flag.
// progress(step, residuals of all right-hand sides) -> false aborts.
inline BlockSolverResult block_gmres(const LinearOperator& A, const MatrixXc& B, MatrixXc& X, const SolverOptions& opt,
                                     const Preconditioner* M = nullptr,
                                     const std::function<bool(int, const std::vector<double>&)>& progress = {}) {
  using Blk = detail::BlockKrylov::Blk;
  detail::Timer timer;
  const index_t n = A.size();
  const int nb = static_cast<int>(B.cols());
  if (B.rows() != n || nb < 1) throw std::invalid_argument("block_gmres: size of B does not match operator");
  if (!A.has_block() || (M && !M->has_block())) throw std::invalid_argument("block_gmres: operator / preconditioner without apply_block");
  const int G = (nb + kLanes - 1) / kLanes, s = G * kLanes;
  detail::BlockKrylov K(n, G);
  BlockSolverResult res;
  const std::size_t ns = static_cast<std::size_t>(nb);
  res.converged.assign(ns, false);
  res.final_rel_residual.assign(ns, 1.0);
  res.residual_history.resize(ns);
  res.iterations.assign(ns, 0);

  auto cols = [&](auto&& f) {                 // f(block g, lane r, column c)
    for (int c = 0; c < nb; ++c) f(c / kLanes, c % kLanes, c);
  };
  Blk Bf = K.make(), Xf = K.make(), T = K.make();
  Eigen::VectorXd bn = Eigen::VectorXd::Zero(s);
  cols([&](int g, int r, int c) {
    const double nrm = B.col(c).norm();
    bn[c] = nrm;
    if (nrm == 0.0) return;
    float* b = Bf[static_cast<std::size_t>(g)].data();
#pragma omp parallel for schedule(static)
    for (index_t i = 0; i < n; ++i) {          // unit norm right-hand sides
      b[16 * i + r] = static_cast<float>(B(i, c).real() / nrm);
      b[16 * i + 8 + r] = static_cast<float>(B(i, c).imag() / nrm);
    }
  });
  auto apply_all = [&](const auto& op, const Blk& in, Blk& out) {
    for (int g = 0; g < G; ++g) op.apply_block(in[static_cast<std::size_t>(g)].data(), out[static_cast<std::size_t>(g)].data());
  };
  auto stopped = [&]() { return opt.stop_flag && opt.stop_flag->load(std::memory_order_relaxed); };
  const int max_iter = std::max(1, opt.max_iter), m = std::max(1, std::min(opt.restart > 0 ? opt.restart : 50, max_iter));

  bool first = true;
  double prev_worst = std::numeric_limits<double>::infinity();
  while (true) {
    // ---- residual block
    std::vector<Blk> V;
    V.reserve(static_cast<std::size_t>(m) + 1);
    V.push_back(K.make());
    if (!first) apply_all(A, Xf, V[0]);
    for (int g = 0; g < G; ++g) {
      float* v = V[0][static_cast<std::size_t>(g)].data();
      const float* b = Bf[static_cast<std::size_t>(g)].data();
#pragma omp parallel for simd schedule(static)
      for (index_t i = 0; i < 16 * n; ++i) v[i] = b[i] - v[i];
    }
    const Eigen::VectorXd rn = K.norms(V[0]);
    double worst = 0;
    for (int c = 0; c < nb; ++c) {
      const std::size_t q = static_cast<std::size_t>(c);
      res.final_rel_residual[q] = bn[c] > 0 ? rn[c] : 0.0;
      // the implicit estimate and the true residual differ by the single precision rounding: accept 5 %
      res.converged[q] = res.final_rel_residual[q] <= 1.05 * opt.tol;
      if (!res.converged[q]) worst = std::max(worst, res.final_rel_residual[q]);
    }
    if (worst == 0.0 || res.block_steps >= max_iter || (!first && worst > 0.9 * prev_worst)) break;
    prev_worst = worst;
    first = false;
    ++res.cycles;
    MatrixXc S;
    if (!K.qr(V[0], S, T)) break;
    // ---- block Arnoldi
    MatrixXc R = MatrixXc::Zero(static_cast<std::ptrdiff_t>(m) * s, static_cast<std::ptrdiff_t>(m) * s), g = MatrixXc::Zero(static_cast<std::ptrdiff_t>(m + 1) * s, s);
    g.topRows(s) = S;
    std::vector<MatrixXc> Q;                   // 2s x 2s unitary factors of the block Hessenberg QR
    Blk Z = K.make();
    int k = 0;
    bool aborted = false;
    for (int j = 0; j < m && res.block_steps < max_iter; ++j) {
      const Blk* z = &V[static_cast<std::size_t>(j)];
      if (M) { apply_all(*M, V[static_cast<std::size_t>(j)], Z); z = &Z; }
      V.push_back(K.make());
      Blk& W = V.back();
      apply_all(A, *z, W);
      std::vector<const Blk*> Vp;
      for (int i = 0; i <= j; ++i) Vp.push_back(&V[static_cast<std::size_t>(i)]);
      MatrixXc H = MatrixXc::Zero(static_cast<std::ptrdiff_t>(j + 2) * s, s);
      H.topRows((j + 1) * s) = K.dot(Vp, W);
      K.axpy(Vp, H.topRows((j + 1) * s), -1.0, W);
      MatrixXc Rw;
      const bool ok = K.qr(W, Rw, T);
      if (ok) H.bottomRows(s) = Rw;            // else: the new block is (nearly) dependent -> end of the cycle
      for (int c = 0; c < s; ++c)              // padding columns (zero vectors): decoupled unit equations
        if (c >= nb || bn[c] == 0.0) H(j * s + c, c) = 1.0;
      for (int i = 0; i < j; ++i) H.middleRows(static_cast<std::ptrdiff_t>(i) * s, 2 * s) = (Q[static_cast<std::size_t>(i)].adjoint() * H.middleRows(static_cast<std::ptrdiff_t>(i) * s, 2 * s)).eval();
      Eigen::HouseholderQR<MatrixXc> qr(H.bottomRows(2 * s));
      Q.push_back(qr.householderQ() * MatrixXc::Identity(std::ptrdiff_t{2} * s, std::ptrdiff_t{2} * s));
      H.bottomRows(2 * s) = (Q.back().adjoint() * H.bottomRows(2 * s)).eval();
      g.middleRows(static_cast<std::ptrdiff_t>(j) * s, 2 * s) = (Q.back().adjoint() * g.middleRows(static_cast<std::ptrdiff_t>(j) * s, 2 * s)).eval();
      R.block(0, static_cast<std::ptrdiff_t>(j) * s, (j + 1) * s, s) = H.topRows((j + 1) * s);
      k = j + 1;
      ++res.block_steps;
      std::vector<double> rr(ns);
      bool all = true;
      for (int c = 0; c < nb; ++c) {
        const std::size_t q = static_cast<std::size_t>(c);
        rr[q] = bn[c] > 0 ? g.block(static_cast<std::ptrdiff_t>(k) * s, c, s, 1).norm() : 0.0;
        res.residual_history[q].push_back(rr[q]);
        if (rr[q] <= opt.tol) { if (res.iterations[q] == 0) res.iterations[q] = res.block_steps; }
        else all = false;
      }
      if ((progress && !progress(res.block_steps, rr)) || stopped()) { aborted = true; break; }
      if (all || !ok) break;
    }
    // ---- x += M^-1 V y
    if (aborted) { res.cancelled = true; break; }
    MatrixXc Rk = R.topLeftCorner(k * s, k * s);
    for (int i = 0; i < k * s; ++i)
      if (std::abs(Rk(i, i)) == 0.0) Rk(i, i) = 1.0;           // exact breakdown
    const MatrixXc Y = Rk.triangularView<Eigen::Upper>().solve(g.topRows(k * s));
    std::vector<const Blk*> Vp;
    for (int i = 0; i < k; ++i) Vp.push_back(&V[static_cast<std::size_t>(i)]);
    Blk U = K.make();
    K.axpy(Vp, Y, 1.0, U);
    if (M) { apply_all(*M, U, Z); std::swap(U, Z); }
    for (int q = 0; q < G; ++q) {
      float* x = Xf[static_cast<std::size_t>(q)].data();
      const float* u = U[static_cast<std::size_t>(q)].data();
#pragma omp parallel for simd schedule(static)
      for (index_t i = 0; i < 16 * n; ++i) x[i] += u[i];
    }
  }
  X.resize(n, nb);
  cols([&](int g, int r, int c) {
    const float* x = Xf[static_cast<std::size_t>(g)].data();
#pragma omp parallel for schedule(static)
    for (index_t i = 0; i < n; ++i) X(i, c) = bn[c] * cplx(x[16 * i + r], x[16 * i + 8 + r]);
    if (res.iterations[static_cast<std::size_t>(c)] == 0) res.iterations[static_cast<std::size_t>(c)] = res.block_steps;
  });
  res.seconds = timer.seconds();
  return res;
}

}  // namespace rka::solver
