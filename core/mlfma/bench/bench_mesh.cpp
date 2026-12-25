// Timing study on a mesh file: matvec breakdown (one vector / block of 8), preconditioner variants, GMRES vs block GMRES.
//   bench_mesh --mesh body.obj --ghz 9.65 [--threads 4] [--nrhs 8] [--sai 30,60] [--matrix 40,120] [--tol 1e-3] [--restart 80]
//              [--single 0|1] [--theta 85] [--alpha 0.5] [--seed 1]
#include "bench_common.hpp"

#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace rka;

static std::vector<int> ints(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');) v.push_back(std::stoi(t));
  return v;
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> a{{"ghz", "9.65"}, {"threads", "4"}, {"nrhs", "8"}, {"sai", "30"}, {"matrix", "40"}, {"tol", "1e-3"},
                                       {"restart", "80"}, {"single", "0"}, {"theta", "85"}, {"alpha", "0.5"}, {"seed", "1"}, {"mesh", ""}};
  for (int i = 1; i + 1 < argc; i += 2) a[argv[i] + 2] = argv[i + 1];
#ifdef _OPENMP
  omp_set_num_threads(std::stoi(a["threads"]));
#endif
  double t = bench::now();
  const auto pm = geometry::load_prepared_mesh(a["mesh"]);
  const index_t N = pm.rwg.size();
  const double k = wavenumber(std::stod(a["ghz"]) * 1e9);
  std::printf("N %lld, mesh %.1f s\n", static_cast<long long>(N), bench::now() - t);
  mlfma::MlfmaOptions mo;
  mo.verbose = true;
  mlfma::MlfmaOperator op(pm, k, mom::Formulation::Auto, std::stod(a["alpha"]), mo);
  auto show = [&](const char* what) {
    const auto& q = op.last_apply_timings();
    std::printf("%-8s total %.3f | near %.3f leaf_agg %.3f up %.3f trans %.3f down %.3f leaf_rcv %.3f perm %.3f\n", what, q.total, q.near, q.leaf_aggregate,
                q.upward, q.translate, q.downward, q.leaf_receive, q.permute);
    std::fflush(stdout);
  };
  const int nr = std::stoi(a["nrhs"]);
  std::mt19937 rng(static_cast<unsigned>(std::stoi(a["seed"])));
  std::uniform_real_distribution<double> uni(0.0, 180.0);
  std::vector<mom::PlaneWave> w;
  const double th = std::stod(a["theta"]) * PI / 180.0;
  for (int i = 0; i < nr; i += 2) {
    const double ph = uni(rng) * PI / 180.0;
    w.push_back({th, ph, mom::Polarization::Theta});
    if (i + 1 < nr) w.push_back({th, ph, mom::Polarization::Phi});
  }
  const MatrixXc B = mom::plane_wave_rhs(op.assembler(), w);
  {  // products: block against single
    solver::AlignedBuf x(static_cast<std::size_t>(16 * N)), y(static_cast<std::size_t>(16 * N));
    for (int c = 0; c < std::min(nr, 8); ++c)
      for (index_t i = 0; i < N; ++i) { x.data()[16 * i + c] = static_cast<float>(B(i, c).real()); x.data()[16 * i + 8 + c] = static_cast<float>(B(i, c).imag()); }
    VectorXc y1(N);
    for (int rep = 0; rep < 2; ++rep) { op.apply(B.col(0), y1); show("single"); }
    if (op.has_block()) {
      for (int rep = 0; rep < 3; ++rep) { op.apply_block(x.data(), y.data()); show("block8"); }
      double e = 0;
      for (index_t i = 0; i < N; ++i) e += std::norm(y1[i] - cplx(y.data()[16 * i], y.data()[16 * i + 8]));
      std::printf("block vs single: relative difference %.2e\n", std::sqrt(e) / y1.norm());
    }
  }
  for (int pat : ints(a["sai"]))
    for (int mat : ints(a["matrix"])) {
      solver::SAIOptions so;
      so.pattern_max_nnz = pat;
      so.matrix_max_nnz = mat;
      solver::SAIPreconditioner<cplxf> M(*op.near_field_single(), so);
      solver::SolverOptions o;
      o.tol = std::stod(a["tol"]);
      o.max_iter = 400;
      o.restart = std::stoi(a["restart"]);
      std::printf("SAI pattern %d matrix %d: setup %.1f s\n", pat, mat, M.setup_seconds());
      MatrixXc X;
      const auto r = solver::block_gmres(op, B, X, o, &M);
      std::printf("  block GMRES %d rhs: %d steps, %d cycles, %.1f s (%.2f s/rhs)  true residuals", nr, r.block_steps, r.cycles, r.seconds, r.seconds / nr);
      for (double v : r.final_rel_residual) std::printf(" %.1e", v);
      std::printf("\n");
      std::fflush(stdout);
      if (a["single"] == "1")
        for (int c = 0; c < std::min(nr, 2); ++c) {
          VectorXc xs;
          o.restart = 50;
          const auto g = solver::gmres(op, B.col(c), xs, o, &M);
          std::printf("  GMRES rhs %d: %d its %.1f s, difference to block %.2e\n", c, g.iterations, g.seconds, (xs - X.col(c)).norm() / xs.norm());
        }
    }
  std::printf("peak RSS %.2f GB\n", bench::peak_rss_gb());
}
