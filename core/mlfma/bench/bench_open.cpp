// Convergence study on an open surface (EFIE, MLFMA, one plane wave): iterations and time of several preconditioners and
// restart lengths, residual curve of every run (results: README.md, "Open surfaces").
//   rka_mlfma_bench_open MESH FREQ_GHZ [--theta deg] [--phi deg] [--pol t|p] [--tol 1e-3] [--maxit 1000] [--threads 4]
//                        [--leaf 0.25] [--curves out.csv] --runs KIND[:A[:B[:C]]]/RESTART,...
//   KIND  none | bj | sai:PATTERN:MATRIX[:FILL[:MAX]] | ilu0:SHIFT | ilu0dd:SHIFT            GMRES; SHIFT = imaginary diagonal shift
//         near-sai:PATTERN:MATRIX:ITS | near-ilu0:SHIFT:PARTS:ITS               FGMRES; the preconditioner is ITS steps of GMRES on
//                                                                             the near-field matrix
#include <omp.h>

#include <cstring>
#include <sstream>
#include <vector>

#include "bench_common.hpp"
#include "rka/geometry/io.hpp"

using namespace rka;
using namespace bench;

namespace {
std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, c)) out.push_back(t);
  return out;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  double theta = 0, phi = 0, tol = 1e-3, leaf = 0.25;
  int maxit = 1000, threads = 4;
  std::string pol = "t", runs = "sai:30:40/100", curves;
  for (int i = 3; i + 1 < argc; i += 2) {
    auto is = [&](const char* s) { return !std::strcmp(argv[i], s); };
    const char* v = argv[i + 1];
    if (is("--theta")) theta = std::atof(v);
    else if (is("--phi")) phi = std::atof(v);
    else if (is("--pol")) pol = v;
    else if (is("--tol")) tol = std::atof(v);
    else if (is("--maxit")) maxit = std::atoi(v);
    else if (is("--threads")) threads = std::atoi(v);
    else if (is("--leaf")) leaf = std::atof(v);
    else if (is("--curves")) curves = v;
    else if (is("--runs")) runs = v;
    else return 2;
  }
  omp_set_num_threads(threads);
  const double k = wavenumber(std::atof(argv[2]) * 1e9);
  const geometry::PreparedMesh pm = geometry::load_prepared_mesh(argv[1], 1.0);
  const index_t N = pm.rwg.size();
  mlfma::MlfmaOptions opt;
  opt.num_threads = threads;
  opt.leaf_box_wavelengths = leaf;
  const mlfma::MlfmaOperator op(pm, k, mom::Formulation::Auto, 0.5, opt);
  const auto& A = *op.near_field_single();
  std::printf("N=%ld closed=%d setup=%.1fs near nnz/row=%.0f operator=%.0f MB threads=%d tol=%.0e\n", static_cast<long>(N), pm.stats.closed ? 1 : 0,
              op.setup_seconds(), static_cast<double>(op.near_field_nnz()) / static_cast<double>(N), static_cast<double>(op.memory_bytes()) / 1e6, threads, tol);
  const VectorXc b = mom::plane_wave_rhs(op.assembler(), {theta * PI / 180, phi * PI / 180, pol == "p" ? mom::Polarization::Phi : mom::Polarization::Theta});
  std::FILE* csv = curves.empty() ? nullptr : std::fopen(curves.c_str(), "w");
  if (csv) (void)std::fprintf(csv, "run,iteration,residual\n");
  std::printf("%-26s %6s %9s %9s %9s %9s\n", "run", "iters", "residual", "setup[s]", "solve[s]", "precMB");

  for (const auto& r : split(runs, ',')) {
    const auto rs = split(r, '/');
    const auto p = split(rs[0], ':');
    auto num = [&](std::size_t i, double d) { return p.size() > i ? std::atof(p[i].c_str()) : d; };
    solver::SolverOptions so;
    so.tol = tol;
    so.restart = rs.size() > 1 ? std::atoi(rs[1].c_str()) : 100;
    so.max_iter = maxit;
    const double t0 = now();
    std::unique_ptr<Preconditioner> M;
    std::size_t bytes = 0;
    const bool near = p[0].rfind("near-", 0) == 0;
    const std::string kind = near ? p[0].substr(5) : p[0];
    if (kind == "sai") {
      solver::SAIOptions o;
      o.pattern_max_nnz = static_cast<int>(num(1, 30));
      o.matrix_max_nnz = static_cast<int>(num(2, 40));
      if (!near) o.adaptive_fill = num(3, 0.0);
      if (!near) o.adaptive_max = static_cast<int>(num(4, 90));
      auto q = std::make_unique<solver::SAIPreconditioner<cplxf>>(A, o);
      bytes = q->memory_bytes();
      M = std::move(q);
    } else if (kind == "ilu0" || kind == "ilu0dd") {
      solver::ILU0Options o;
      o.diag_shift = cplx(0.0, num(1, 0.0));
      o.num_parts = kind == "ilu0dd" ? 0 : (near ? static_cast<int>(num(2, 1)) : 1);
      auto q = std::make_unique<solver::ILU0Preconditioner<cplxf>>(A, o);
      bytes = q->memory_bytes();
      M = std::move(q);
    } else if (kind == "bj") {
      M = std::make_unique<solver::BlockJacobiPreconditioner<cplxf>>(A, solver::BlockPartition::from_labels(op.leaf_box_of_unknown()));
    }
    const double ts = now();
    VectorXc x = VectorXc::Zero(N);
    solver::SolverResult res;
    if (near) {
      const solver::SparseOperator<cplxf> nop(A);
      solver::SolverOptions in;
      in.max_iter = static_cast<int>(num(3, 10));
      in.restart = in.max_iter;
      in.tol = 1e-2;
      in.verify_true_residual = false;
      const solver::InnerSolvePreconditioner P(nop, M.get(), in);
      res = solver::fgmres(op, b, x, so, &P);
    } else {
      res = solver::gmres(op, b, x, so, M.get());
    }
    std::printf("%-26s %6d %9.1e %9.1f %9.1f %9.1f%s\n", r.c_str(), res.iterations, res.final_rel_residual, ts - t0, now() - ts,
                static_cast<double>(bytes) / 1e6, res.converged ? "" : "  NOT converged");
    (void)std::fflush(stdout);
    if (csv)
      for (std::size_t i = 0; i < res.residual_history.size(); ++i) (void)std::fprintf(csv, "%s,%zu,%.4e\n", r.c_str(), i + 1, res.residual_history[i]);
  }
  if (csv) (void)std::fclose(csv);
  std::printf("peak RSS %.2f GB\n", peak_rss_gb());
  return 0;
}
