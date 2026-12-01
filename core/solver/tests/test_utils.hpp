#pragma once
// Test problem generators shared by the solver tests and the benchmark.
#include <algorithm>
#include <map>
#include <random>
#include <tuple>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include "rka/solver/solver.hpp"

namespace rka::test {

using SpMat = Eigen::SparseMatrix<rka::cplx, Eigen::RowMajor>;
using SpMatF = Eigen::SparseMatrix<rka::cplxf, Eigen::RowMajor>;

inline rka::VectorXc random_vec(rka::index_t n, unsigned seed = 1) {
  std::mt19937 g(seed);
  std::normal_distribution<double> d;
  rka::VectorXc v(n);
  for (rka::index_t i = 0; i < n; ++i) v[i] = rka::cplx(d(g), d(g));
  return v;
}

inline rka::MatrixXc random_dense(rka::index_t n, unsigned seed = 2) {
  std::mt19937 g(seed);
  std::normal_distribution<double> d;
  rka::MatrixXc A(n, n);
  for (rka::index_t j = 0; j < n; ++j)
    for (rka::index_t i = 0; i < n; ++i) A(i, j) = rka::cplx(d(g), d(g));
  return A;
}

// Random complex matrix, diagonally dominant by `dom` (row sum of |off-diagonals| * dom / n ...).
inline rka::MatrixXc diag_dominant(rka::index_t n, double dom = 1.5, unsigned seed = 3) {
  rka::MatrixXc A = random_dense(n, seed);
  for (rka::index_t i = 0; i < n; ++i) {
    A(i, i) = 0.0;
    const double s = A.row(i).cwiseAbs().sum();
    A(i, i) = rka::cplx(dom * s, 0.2 * dom * s);
  }
  return A;
}

// Complex-symmetric (A = A^T, not Hermitian): EFIE-like structure, moderately conditioned.
inline rka::MatrixXc complex_symmetric(rka::index_t n, unsigned seed = 4) {
  rka::MatrixXc R = random_dense(n, seed);
  rka::MatrixXc S = (R + R.transpose()) / (2.0 * std::sqrt(double(n)));
  rka::MatrixXc A = S;
  for (rka::index_t i = 0; i < n; ++i) A(i, i) += rka::cplx(2.0 + 0.5 * (i % 5), 1.0);
  return A;
}

// 2D Helmholtz-like operator on an nx x ny grid (h = 1): A = -Lap - kh^2 (1 + i*shift).
inline SpMat helmholtz2d(int nx, int ny, double kh = 0.4, double shift = 0.1) {
  using T = Eigen::Triplet<rka::cplx>;
  std::vector<T> t;
  t.reserve(size_t(nx) * ny * 5);
  const rka::cplx d = 4.0 - kh * kh * rka::cplx(1.0, shift);
  auto id = [&](int i, int j) { return i + nx * j; };
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) {
      t.emplace_back(id(i, j), id(i, j), d);
      if (i > 0) t.emplace_back(id(i, j), id(i - 1, j), -1.0);
      if (i < nx - 1) t.emplace_back(id(i, j), id(i + 1, j), -1.0);
      if (j > 0) t.emplace_back(id(i, j), id(i, j - 1), -1.0);
      if (j < ny - 1) t.emplace_back(id(i, j), id(i, j + 1), -1.0);
    }
  SpMat A(nx * ny, nx * ny);
  A.setFromTriplets(t.begin(), t.end());
  return A;
}

inline SpMat helmholtz3d(int nx, int ny, int nz, double kh = 0.5, double shift = 0.1) {
  using T = Eigen::Triplet<rka::cplx>;
  std::vector<T> t;
  const rka::cplx d = 6.0 - kh * kh * rka::cplx(1.0, shift);
  auto id = [&](int i, int j, int k) { return i + nx * (j + ny * k); };
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        t.emplace_back(id(i, j, k), id(i, j, k), d);
        if (i > 0) t.emplace_back(id(i, j, k), id(i - 1, j, k), -1.0);
        if (i < nx - 1) t.emplace_back(id(i, j, k), id(i + 1, j, k), -1.0);
        if (j > 0) t.emplace_back(id(i, j, k), id(i, j - 1, k), -1.0);
        if (j < ny - 1) t.emplace_back(id(i, j, k), id(i, j + 1, k), -1.0);
        if (k > 0) t.emplace_back(id(i, j, k), id(i, j, k - 1), -1.0);
        if (k < nz - 1) t.emplace_back(id(i, j, k), id(i, j, k + 1), -1.0);
      }
  SpMat A(nx * ny * nz, nx * ny * nz);
  A.setFromTriplets(t.begin(), t.end());
  return A;
}

// Tile partition of an nx x ny grid into bx x by blocks (stand-in for MLFMA leaf boxes).
inline rka::solver::BlockPartition tile_partition2d(int nx, int ny, int bx, int by) {
  const int tx = (nx + bx - 1) / bx;
  std::vector<int> label(size_t(nx) * ny);
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) label[i + nx * j] = (i / bx) + tx * (j / by);
  return rka::solver::BlockPartition::from_labels(label);
}

inline SpMatF to_float(const SpMat& A) { return A.cast<rka::cplxf>(); }

inline rka::VectorXc sparse_direct(const SpMat& A, const rka::VectorXc& b) {
  Eigen::SparseMatrix<rka::cplx> Ac = A;  // column-major for SparseLU
  Eigen::SparseLU<Eigen::SparseMatrix<rka::cplx>> lu(Ac);
  return lu.solve(b);
}

// Dense "boundary-integral-like" test: N points on a sphere (radius a), single-layer-type kernel
// Z_ij = h^2 exp(-jkr)/(4 pi r), self term 0.28 h. The near-field (r < rc) is returned as a sparse
// matrix; box labels group points into cubic cells (stand-in for MLFMA leaf boxes).
struct DenseNearProblem {
  rka::MatrixXc Z;
  SpMat near;
  std::vector<int> box;
  rka::solver::BlockPartition part;
};
// hyper > 0 adds an EFIE-like "hypersingular" term  - hyper * Lg G Lg  (Lg = kNN graph Laplacian),
// which makes the system indefinite and ill-conditioned with a local (near-field) character.
inline DenseNearProblem make_dense_near(int N, double ka, double rc_over_h, double hyper = 0.0, double box_factor = 1.0, unsigned seed = 7) {
  std::mt19937 g(seed);
  std::normal_distribution<double> nd;
  const double a = 1.0, k = ka / a;
  std::vector<Eigen::Vector3d> P(N);
  // quasi-uniform points: Fibonacci sphere
  for (int i = 0; i < N; ++i) {
    const double z = 1.0 - 2.0 * (i + 0.5) / N, r = std::sqrt(1 - z * z), ph = i * 2.399963229728653;
    P[i] = a * Eigen::Vector3d(r * std::cos(ph), r * std::sin(ph), z);
  }
  const double h = std::sqrt(4 * rka::PI * a * a / N);
  DenseNearProblem pr;
  pr.Z.resize(N, N);
  std::vector<Eigen::Triplet<rka::cplx>> t;
  const double rc = rc_over_h * h;
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
      rka::cplx v;
      if (i == j) v = rka::cplx(0.28 * h, 0.0);
      else {
        const double r = (P[i] - P[j]).norm();
        v = h * h * rka::cplx(std::cos(k * r), -std::sin(k * r)) / (4 * rka::PI * r);
      }
      pr.Z(i, j) = v;
      if ((P[i] - P[j]).norm() < rc) t.emplace_back(i, j, v);
    }
  if (hyper > 0.0) {
    // kNN graph Laplacian (6 nearest neighbours, symmetrised)
    std::vector<Eigen::Triplet<double>> lt;
    std::vector<std::vector<int>> nbr(N);
    for (int i = 0; i < N; ++i) {
      std::vector<std::pair<double, int>> d;
      d.reserve(N);
      for (int j = 0; j < N; ++j)
        if (j != i) d.emplace_back((P[i] - P[j]).squaredNorm(), j);
      std::partial_sort(d.begin(), d.begin() + 6, d.end());
      for (int q = 0; q < 6; ++q) { nbr[i].push_back(d[q].second); nbr[d[q].second].push_back(i); }
    }
    for (int i = 0; i < N; ++i) {
      std::sort(nbr[i].begin(), nbr[i].end());
      nbr[i].erase(std::unique(nbr[i].begin(), nbr[i].end()), nbr[i].end());
      lt.emplace_back(i, i, double(nbr[i].size()));
      for (int j : nbr[i]) lt.emplace_back(i, j, -1.0);
    }
    Eigen::SparseMatrix<double> Lg(N, N);
    Lg.setFromTriplets(lt.begin(), lt.end());
    rka::MatrixXc LG = Lg.cast<rka::cplx>() * pr.Z;
    rka::MatrixXc H = (LG * Lg.cast<rka::cplx>()).eval();
    pr.Z -= (hyper / (6.0 * 6.0)) * H;
    t.clear();
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j)
        if ((P[i] - P[j]).norm() < rc) t.emplace_back(i, j, pr.Z(i, j));
  }
  pr.near.resize(N, N);
  pr.near.setFromTriplets(t.begin(), t.end());
  // boxes
  const double bs = box_factor * rc;  // box edge length
  pr.box.resize(N);
  std::map<std::tuple<int, int, int>, int> ids;
  for (int i = 0; i < N; ++i) {
    auto key = std::make_tuple(int(std::floor(P[i][0] / bs)), int(std::floor(P[i][1] / bs)), int(std::floor(P[i][2] / bs)));
    auto it = ids.find(key);
    if (it == ids.end()) it = ids.emplace(key, int(ids.size())).first;
    pr.box[i] = it->second;
  }
  pr.part = rka::solver::BlockPartition::from_labels(pr.box);
  return pr;
}

// Dense matrix = banded "near" part (|i-j| <= w, ill-conditioned, indefinite) + smooth,
// slowly decaying far part (like MLFMA: sparse near-field + dense far-field). The returned
// sparse matrix is the near part only.
struct BandedFarProblem {
  rka::MatrixXc Z;
  SpMat near;
};
inline BandedFarProblem make_banded_far(int N, int w = 8, double eps = 0.05, double dg = 1.0, unsigned seed = 5) {
  std::mt19937 g(seed);
  std::normal_distribution<double> nd;
  BandedFarProblem pr;
  pr.Z.resize(N, N);
  std::vector<Eigen::Triplet<rka::cplx>> t;
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
      const int d = std::abs(i - j);
      rka::cplx v;
      if (d <= w) {
        v = (d == 0) ? rka::cplx(dg, 0.3 * dg) : rka::cplx(nd(g), nd(g)) / (1.0 + d) * 0.7;
        t.emplace_back(i, j, v);
      } else {
        v = eps * std::exp(rka::cplx(0, -0.2 * d)) / double(d) * std::sqrt(double(N)) / 10.0;
      }
      pr.Z(i, j) = v;
    }
  pr.near.resize(N, N);
  pr.near.setFromTriplets(t.begin(), t.end());
  return pr;
}

}  // namespace rka::test
