// RCS validation and preconditioner study on a PEC sphere (mesh edge ~ lambda/10) with MLFMA + GMRES:
//   monostatic and bistatic (E-plane, H-plane) RCS vs Mie, iterations / setup / memory for every preconditioner.
//   rka_mlfma_bench_rcs [--freq F] [--form cfie|efie] [--digits 3] [--tol 1e-3] [--restart 100] [--threads 4]
//                       [--precond list,separated] (default none,jacobi,bj,ilu0,ilu0dd,sai)
#include <omp.h>

#include <algorithm>
#include <cstring>
#include <sstream>

#include "bench_common.hpp"
#include "mie.hpp"

using namespace rka;
using namespace bench;

int main(int argc, char** argv) {
  int freq = 42, digits = 3, threads = 4, restart = 100, maxit = 600;
  double tol = 1e-3;
  std::string form = "cfie", plist = "none,jacobi,bj,ilu0,ilu0dd,sai";
  int sai_nnz = 30;
  double ilu_shift = 0.0;
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* s) { return !std::strcmp(argv[i], s); };
    if (is("--freq")) freq = std::atoi(argv[++i]);
    else if (is("--form")) form = argv[++i];
    else if (is("--digits")) digits = std::atoi(argv[++i]);
    else if (is("--tol")) tol = std::atof(argv[++i]);
    else if (is("--threads")) threads = std::atoi(argv[++i]);
    else if (is("--restart")) restart = std::atoi(argv[++i]);
    else if (is("--maxit")) maxit = std::atoi(argv[++i]);
    else if (is("--precond")) plist = argv[++i];
    else if (is("--sai-nnz")) sai_nnz = std::atoi(argv[++i]);
    else if (is("--ilu-shift")) ilu_shift = std::atof(argv[++i]);
  }
  omp_set_num_threads(threads);
  const double k = 2 * PI;
  const double radius = 0.1 * freq / 1.0515;
  const double ka = k * radius;
  geometry::PreparedMesh pm = geometry::prepare_mesh(geometry::geodesic_sphere(radius, freq));
  const index_t N = pm.rwg.size();
  std::printf("=== sphere F=%d ka=%.2f N=%ld form=%s digits=%d tol=%.0e restart=%d threads=%d\n", freq, ka, static_cast<long>(N), form.c_str(), digits, tol, restart, threads);
  mlfma::MlfmaOptions opt;
  opt.digits = digits;
  opt.num_threads = threads;
  mlfma::MlfmaOperator op(pm, k, mom::parse_formulation(form), 0.5, opt);
  std::printf("setup %.1fs  levels %d  memory %.1f MB (%.0f B/unknown)  near nnz/row %.0f\n", op.setup_seconds(), op.levels(), op.memory_bytes() / 1048576.0,
              static_cast<double>(op.memory_bytes()) / N, static_cast<double>(op.near_field_nnz()) / N);

  const mom::PlaneWave pw{0.0, 0.0, mom::Polarization::Theta};
  const VectorXc b = mom::plane_wave_rhs(op.assembler(), pw);

  std::vector<std::string> names;
  {
    std::stringstream ss(plist);
    std::string t;
    while (std::getline(ss, t, ',')) names.push_back(t);
  }
  std::printf("\n%-8s %8s %10s %12s %8s %10s %10s\n", "precond", "iters", "setup[s]", "memory[MB]", "res", "solve[s]", "ms/iter");
  VectorXc best_x;
  int best_it = 1 << 30;
  std::string best_name;
  for (const auto& nm : names) {
    PrecondHolder ph = make_precond(nm, op, sai_nnz, ilu_shift);
    solver::SolverOptions so;
    so.tol = tol;
    so.restart = restart;
    so.max_iter = maxit;
    VectorXc x = VectorXc::Zero(N);
    const double t0 = now();
    const solver::SolverResult r = solver::gmres(op, b, x, so, ph.p.get());
    const double ts = now() - t0;
    std::printf("%-8s %8d %10.2f %12.1f %8.1e %10.1f %10.1f  %s\n", nm.c_str(), r.iterations, ph.setup_s, ph.bytes / 1048576.0, r.final_rel_residual, ts,
                1e3 * ts / std::max(1, r.matvecs), r.converged ? "" : "(NOT converged)");
    std::fflush(stdout);
    if (r.converged && r.iterations < best_it) {
      best_it = r.iterations;
      best_x = x;
      best_name = nm;
    }
  }
  if (best_x.size() == 0) { std::printf("no converged solve\n"); return 1; }
  std::printf("\nRCS from the solution with preconditioner '%s' (residual <= %.0e):\n", best_name.c_str(), tol);
  mom::FarFieldEvaluator ff(pm.mesh, pm.rwg, k, 6);
  ff.set_currents(best_x);
  const mie::Series ms = mie::pec_sphere(ka);
  const mom::FarField F0 = ff.evaluate(0.0, 0.0);
  std::printf("monostatic: MLFMA %.3f dBsm  Mie %.3f dBsm  error %.3f dB\n", dB(F0.sigma_theta()), dB(mie::sigma_mono(ms, k)), dB(F0.sigma_theta()) - dB(mie::sigma_mono(ms, k)));
  // bistatic cuts (incidence from +z, E along x): E-plane phi = 0 (F_theta), H-plane phi = 90 deg (F_phi)
  const int nang = 181;
  std::vector<double> th(nang), phE(nang, 0.0), phH(nang, PI / 2);
  for (int i = 0; i < nang; ++i) th[static_cast<std::size_t>(i)] = PI * i / (nang - 1);
  const auto bE = ff.evaluate(th, phE);
  const auto bH = ff.evaluate(th, phH);
  auto stats = [&](const char* name, bool epl) {
    std::vector<double> ref(nang), got(nang);
    for (int i = 0; i < nang; ++i) {
      const double gamma = PI - th[static_cast<std::size_t>(i)];
      ref[static_cast<std::size_t>(i)] = epl ? mie::sigma_E(ms, k, gamma) : mie::sigma_H(ms, k, gamma);
      got[static_cast<std::size_t>(i)] = epl ? bE[static_cast<std::size_t>(i)].sigma_theta() : bH[static_cast<std::size_t>(i)].sigma_phi();
    }
    const double mx = *std::max_element(ref.begin(), ref.end());
    double acc = 0, mxe = 0;
    int cnt = 0;
    for (int i = 0; i < nang; ++i)
      if (dB(ref[static_cast<std::size_t>(i)]) > dB(mx) - 30.0) {
        const double d = dB(got[static_cast<std::size_t>(i)]) - dB(ref[static_cast<std::size_t>(i)]);
        acc += d * d;
        mxe = std::max(mxe, std::abs(d));
        ++cnt;
      }
    std::printf("%s bistatic (%d angles within 30 dB of the peak): RMS error %.3f dB, max %.3f dB\n", name, cnt, std::sqrt(acc / cnt), mxe);
  };
  stats("E-plane", true);
  stats("H-plane", false);
  return 0;
}
