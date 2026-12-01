// MLFMA scaling benchmark: PEC sphere with mean edge ~ lambda/10 (N = 30 F^2 unknowns for geodesic frequency F),
// monostatic RCS vs Mie.
//   rka_mlfma_bench_scaling --freq F [--form cfie|efie] [--digits 3] [--tol 1e-3] [--precond auto|none|bj|ilu0|ilu0dd|sai]
//                           [--threads 4] [--restart 50] [--maxit 200] [--matvecs 3] [--no-solve] [--double-near]
#include <omp.h>

#include <cstring>

#include "bench_common.hpp"
#include "mie.hpp"

using namespace rka;
using namespace bench;

int main(int argc, char** argv) {
  int freq = 41, digits = 3, threads = 4, restart = 50, maxit = 200, nmv = 3;
  double tol = 1e-3, lbw = 0.25;
  std::string form = "cfie", precond = "auto";
  bool solve = true, single_near = true;
  int order = 0;
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* s) { return !std::strcmp(argv[i], s); };
    if (is("--freq")) freq = std::atoi(argv[++i]);
    else if (is("--form")) form = argv[++i];
    else if (is("--digits")) digits = std::atoi(argv[++i]);
    else if (is("--tol")) tol = std::atof(argv[++i]);
    else if (is("--precond")) precond = argv[++i];
    else if (is("--threads")) threads = std::atoi(argv[++i]);
    else if (is("--restart")) restart = std::atoi(argv[++i]);
    else if (is("--maxit")) maxit = std::atoi(argv[++i]);
    else if (is("--matvecs")) nmv = std::atoi(argv[++i]);
    else if (is("--no-solve")) solve = false;
    else if (is("--double-near")) single_near = false;
    else if (is("--order")) order = std::atoi(argv[++i]);
    else if (is("--lbw")) lbw = std::atof(argv[++i]);
  }
  omp_set_num_threads(threads);
  const double k = 2 * PI;  // lambda = 1 m
  const double radius = 0.1 * freq / 1.0515;
  const double ka = k * radius;
  double t0 = now();
  geometry::TriangleMesh m = geometry::geodesic_sphere(radius, freq);
  geometry::PreparedMesh pm = geometry::prepare_mesh(std::move(m));
  const double t_mesh = now() - t0;
  const index_t N = pm.rwg.size();
  std::printf("=== sphere F=%d  R=%.3f lambda (ka=%.2f)  triangles=%ld  N=%ld  form=%s digits=%d threads=%d\n", freq, radius, ka, (long)pm.mesh.n_triangles(),
              (long)N, form.c_str(), digits, threads);
  std::printf("mesh+RWG: %.2fs   RSS %.2f GB\n", t_mesh, current_rss_gb());

  mlfma::MlfmaOptions opt;
  opt.digits = digits;
  opt.num_threads = threads;
  opt.near_field_single = single_near;
  opt.interp_order = order;
  opt.leaf_box_wavelengths = lbw;
  opt.verbose = true;
  t0 = now();
  auto prog = [&](const std::string& stage, double f) {
    static std::string last;
    if (stage != last) { std::fprintf(stderr, "[progress] %s\n", stage.c_str()); last = stage; }
    (void)f;
  };
  mlfma::MlfmaOperator op(pm, k, mom::parse_formulation(form), 0.5, opt, prog);
  const double t_setup = now() - t0;
  std::printf("MLFMA setup: %.2fs  levels=%d  peak RSS %.2f GB (current %.2f GB)\n", t_setup, op.levels(), peak_rss_gb(), current_rss_gb());
  const auto st = op.setup_timings();
  std::printf("  stages: tree %.2f | leaf data %.2f | near field %.2f | translation %.2f | patterns %.2f\n", st.tree, st.leaf_data, st.near_field, st.translation, st.patterns);

  // matvec timing
  VectorXc x = VectorXc::Random(N), y(N);
  double tmv = 1e30;
  for (int i = 0; i < nmv; ++i) {
    const double t1 = now();
    op.apply(x, y);
    tmv = std::min(tmv, now() - t1);
  }
  const auto& at = op.last_apply_timings();
  std::printf("matvec: best %.3fs | last: near %.3f leaf_agg %.3f up %.3f translate %.3f down %.3f leaf_rcv %.3f permute %.3f\n", tmv, at.near, at.leaf_aggregate,
              at.upward, at.translate, at.downward, at.leaf_receive, at.permute);
  std::printf("RSS after matvecs: peak %.2f GB\n", peak_rss_gb());
  if (!solve) return 0;

  // RHS + precond + GMRES
  const mom::PlaneWave pw{0.0, 0.0, mom::Polarization::Theta};
  t0 = now();
  const VectorXc b = mom::plane_wave_rhs(op.assembler(), pw);
  std::printf("rhs: %.2fs\n", now() - t0);
  std::string pc = precond;
  if (pc == "auto") pc = (op.formulation() == mom::Formulation::EFIE) ? "ilu0dd" : "bj";
  t0 = now();
  PrecondHolder ph = make_precond(pc, op);
  std::printf("precond %s: setup %.2fs  memory %.1f MB   RSS peak %.2f GB\n", pc.c_str(), now() - t0, ph.bytes / 1048576.0, peak_rss_gb());
  solver::SolverOptions so;
  so.tol = tol;
  so.restart = restart;
  so.max_iter = maxit;
  so.verbose = 0;
  VectorXc xs = VectorXc::Zero(N);
  t0 = now();
  const solver::SolverResult r = solver::gmres(op, b, xs, so, ph.p.get());
  const double t_solve = now() - t0;
  std::printf("GMRES(%d): %s  iterations=%d matvecs=%d  rel.res=%.2e  time %.1fs  (%.2fs/matvec)\n", restart, r.converged ? "converged" : "NOT converged", r.iterations,
              r.matvecs, r.final_rel_residual, t_solve, t_solve / std::max(1, r.matvecs));
  mom::FarFieldEvaluator ff(pm.mesh, pm.rwg, k, 6);
  ff.set_currents(xs);
  const mom::FarField F = ff.evaluate(0.0, 0.0);
  const mie::Series ms = mie::pec_sphere(ka);
  const double sm = mie::sigma_mono(ms, k);
  std::printf("monostatic RCS: MLFMA %.3f dBsm  Mie %.3f dBsm  error %.3f dB\n", dB(F.sigma_theta()), dB(sm), dB(F.sigma_theta()) - dB(sm));
  std::printf("total time (setup+precond+solve) %.1fs   peak RSS %.2f GB\n", t_setup + t_solve, peak_rss_gb());
  return 0;
}
