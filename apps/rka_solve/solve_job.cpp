// The rka_solve pipeline: job.json -> mesh -> (dense MoM | MLFMA) -> solve -> far field -> result.h5.
#include "solve_job.hpp"

#include <cstdio>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
// old Windows headers define these words as macros
#undef near
#undef far
#undef small
#else
#include <sys/resource.h>
#endif

#include <algorithm>
#include <cmath>
#include <csignal>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <sstream>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "rka/geometry/prepare.hpp"
#include "rka/io/initial_guess.hpp"
#include "rka/io/job.hpp"
#include "rka/io/result_writer.hpp"
#include "rka/io/sha256.hpp"
#include "rka_build_info.h"
#include "rka/mom/assembler.hpp"
#include "rka/mom/excitation.hpp"
#include "rka/mom/farfield.hpp"
#include "rka/solver/solver.hpp"
#include "spatial.hpp"

#ifdef RKA_HAVE_MLFMA
#include "rka/mlfma/mlfma.hpp"
#endif

namespace rka_solve {

namespace {

using namespace rka;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

std::int64_t peak_rss_bytes() {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS c{};
  if (!GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof c)) return 0;
  return static_cast<std::int64_t>(c.PeakWorkingSetSize);
#else
  struct rusage ru;
  if (getrusage(RUSAGE_SELF, &ru) != 0) return 0;
  return static_cast<std::int64_t>(ru.ru_maxrss) * 1024;  // Linux: kilobytes
#endif
}

// Memory the process may still use: MemAvailable from /proc/meminfo, limited by the cgroup limit.
std::uint64_t available_memory_bytes() {
  std::uint64_t avail = ~0ull;
#ifdef _WIN32
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof ms;
  if (GlobalMemoryStatusEx(&ms)) return ms.ullAvailPhys;
#endif
  {
    std::ifstream in("/proc/meminfo");
    std::string key;
    std::uint64_t kb = 0;
    std::string unit;
    while (in >> key >> kb >> unit) {
      if (key == "MemAvailable:") {
        avail = kb * 1024ull;
        break;
      }
    }
  }
  for (const char* p : {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"}) {
    std::ifstream in(p);
    std::string s;
    if (in >> s && s != "max") {
      try {
        const std::uint64_t lim = std::stoull(s);
        std::uint64_t used = 0;
        std::ifstream cur("/sys/fs/cgroup/memory.current");
        if (!(cur >> used)) used = 0;
        const std::uint64_t left = lim > used ? lim - used : 0;
        if (lim < (1ull << 60)) avail = std::min(avail, left);
      } catch (...) {  // NOLINT(bugprone-empty-catch): an unreadable cgroup limit is no limit
      }
    }
  }
  return avail;
}

std::string fmt_bytes(double b) {
  char buf[64];
  (void)std::snprintf(buf, sizeof buf, "%.1f GB", b / 1e9);
  return buf;
}

// "YYYY-MM-DDTHH:MM:SSZ"
std::string utc_now() {
  const std::time_t t = std::time(nullptr);
  std::tm tm{};
#ifdef _WIN32
  if (gmtime_s(&tm, &t) != 0) return "unknown";
#else
  if (!gmtime_r(&t, &tm)) return "unknown";
#endif
  char buf[32];
  return std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm) ? std::string(buf) : std::string("unknown");
}

// ------------------------------------------------------------------------------------------------
struct Ctx {
  Ctx(const CliOptions& c, io::EventEmitter& e, const StopState& s, OutputGuard& o, Clock::time_point t)
      : cli(c), ev(e), stop(s), out(o), t0(t) {}
  const CliOptions& cli;
  io::EventEmitter& ev;
  const StopState& stop;
  OutputGuard& out;
  Clock::time_point t0;
  io::JobConfig cfg;
  int threads = 1;
  double k = 0, lambda = 0;
  mom::Formulation form = mom::Formulation::Auto;
  std::string form_name, method, solver_type, precond;
  bool open_surface = false;  // EFIE on a mesh with boundary edges: the iterative solvers need stronger settings
  std::vector<mom::PlaneWave> waves;  // per excitation (e = i_angle * n_pol + i_pol)
  std::unique_ptr<io::InitialGuessFile> guess;  // solver.initial_guess (Krylov solvers only)

  void check_stop() const {
    if (stop.flag.load()) throw Cancelled{};
  }
};

mom::Polarization pol_of(const std::string& s) { return s == "phi" ? mom::Polarization::Phi : mom::Polarization::Theta; }

// Gathers per-excitation results (RCS, far field, convergence) and streams the currents to the writer.
class Collector {
public:
  Collector(const io::JobConfig& cfg, const geometry::PreparedMesh& pm, double k, io::ResultWriter& w)
      : cfg_(cfg), pm_(pm), writer_(w), ff_(pm.mesh, pm.rwg, k, 6) {
    na_ = cfg.n_angles();
    np_ = cfg.n_pol();
    no_ = cfg.bistatic() ? cfg.n_obs() : 1;
    const std::size_t total = na_ * np_ * no_ * 2;
    sigma_.assign(total, 0.0);
    ffre_.assign(total, 0.0);
    ffim_.assign(total, 0.0);
    residuals_.resize(na_ * np_);
    iterations_.assign(na_ * np_, 0);
    converged_.assign(na_ * np_, 0);
    if (cfg.bistatic()) {
      obs_th_.resize(no_);
      obs_ph_.resize(no_);
      for (std::size_t i = 0; i < no_; ++i) {
        obs_th_[i] = cfg.obs_theta_deg[i] * PI / 180.0;
        obs_ph_[i] = cfg.obs_phi_deg[i] * PI / 180.0;
      }
    }
    // triangle-centroid currents (save_currents) and RWG coefficients (save_coefficients) are independent
    n_saved_ = cfg.save_currents == "all" ? cfg.n_excitations() : (cfg.save_currents == "first" ? 1 : 0);
    if (n_saved_ > 0) {
      std::vector<std::int32_t> idx(n_saved_);
      for (std::size_t i = 0; i < n_saved_; ++i) idx[i] = static_cast<std::int32_t>(i);
      writer_.begin_currents(idx, static_cast<std::size_t>(pm.mesh.n_triangles()), 0);
      jbuf_.resize(static_cast<std::size_t>(pm.mesh.n_triangles()) * 3);
    }
    const std::vector<std::int32_t> cidx = cfg.coefficient_excitations();
    if (!cidx.empty()) {
      writer_.begin_coefficients(cidx, static_cast<std::size_t>(pm.rwg.size()));
      coeff_slot_.assign(cfg.n_excitations(), -1);
      for (std::size_t i = 0; i < cidx.size(); ++i) coeff_slot_[static_cast<std::size_t>(cidx[i])] = static_cast<std::int32_t>(i);
    }
  }

  // x: RWG coefficients of excitation e; hist: residual history; iterations: iteration count.
  void process(std::size_t e, const VectorXc& x, std::vector<double> hist, int iterations, bool converged) {
    converged_[e] = converged ? 1 : 0;
    const std::size_t ia = e / np_, ip = e % np_;
    ff_.set_currents(x);
    if (!cfg_.bistatic()) {
      const mom::FarField F = ff_.evaluate(cfg_.inc_theta_deg[ia] * PI / 180.0, cfg_.inc_phi_deg[ia] * PI / 180.0);
      store((ia * np_ + ip) * 2, F);
    } else {
      const std::vector<mom::FarField> v = ff_.evaluate(obs_th_, obs_ph_);
      for (std::size_t io = 0; io < no_; ++io) store(((ia * np_ + ip) * no_ + io) * 2, v[io]);
    }
    if (e < n_saved_) {
      const auto J = mom::currents_at_centroids(pm_.mesh, pm_.rwg, x);
      const std::size_t nt = static_cast<std::size_t>(J.rows());
      for (std::size_t t = 0; t < nt; ++t)
        for (int c = 0; c < 3; ++c) jbuf_[t * 3 + c] = J(static_cast<Eigen::Index>(t), c);
      writer_.write_current(e, jbuf_.data(), nullptr);
    }
    if (!coeff_slot_.empty() && coeff_slot_[e] >= 0) writer_.write_coefficients(static_cast<std::size_t>(coeff_slot_[e]), x.data());
    residuals_[e] = std::move(hist);
    iterations_[e] = iterations;
  }

  // solver.type "none": nothing was solved; RCS / far field are NaN and iterations 0.
  void mark_unsolved() {
    std::fill(sigma_.begin(), sigma_.end(), std::nan(""));
    std::fill(ffre_.begin(), ffre_.end(), std::nan(""));
    std::fill(ffim_.begin(), ffim_.end(), std::nan(""));
    for (auto& r : residuals_) r.assign(1, std::nan(""));
  }

  void write_all() {
    std::vector<std::size_t> dims = cfg_.bistatic() ? std::vector<std::size_t>{na_, np_, no_, 2}
                                                    : std::vector<std::size_t>{na_, np_, 2};
    writer_.write_rcs(sigma_, ffre_, ffim_, dims, cfg_.bistatic() ? std::span<const double>(cfg_.obs_theta_deg) : std::span<const double>(),
                      cfg_.bistatic() ? std::span<const double>(cfg_.obs_phi_deg) : std::span<const double>());
    writer_.write_convergence(residuals_, iterations_, converged_, fallback_from_);
  }

  // The automatic preconditioner stalled at excitation e; the second one was used from there on.
  void note_fallback(std::size_t e) { fallback_from_ = static_cast<std::int64_t>(e); }

private:
  void store(std::size_t base, const mom::FarField& F) {
    sigma_[base] = F.sigma_theta();
    sigma_[base + 1] = F.sigma_phi();
    ffre_[base] = F.F_theta.real();
    ffim_[base] = F.F_theta.imag();
    ffre_[base + 1] = F.F_phi.real();
    ffim_[base + 1] = F.F_phi.imag();
  }

  const io::JobConfig& cfg_;
  const geometry::PreparedMesh& pm_;
  io::ResultWriter& writer_;
  mom::FarFieldEvaluator ff_;
  std::size_t na_ = 0, np_ = 0, no_ = 1, n_saved_ = 0;
  std::vector<std::int32_t> coeff_slot_;  // excitation -> coefficient slot (-1 = not saved)
  std::vector<double> sigma_, ffre_, ffim_, obs_th_, obs_ph_;
  std::vector<std::vector<double>> residuals_;
  std::vector<std::int32_t> iterations_, converged_;
  std::int64_t fallback_from_ = -1;
  std::vector<cplx> jbuf_;
};

void emit_excitation_done(Ctx& c, std::size_t e, int iterations, double residual, double seconds) {
  c.ev.emit({{"event", "excitation_done"},
             {"excitation", e},
             {"n_excitations", c.cfg.n_excitations()},
             {"iterations", iterations},
             {"residual", std::isfinite(residual) ? residual : 1.0},
             {"seconds", seconds}});
}

// ------------------------------------------------------------------------------------------------
// Operator outputs (outputs.save_rhs, outputs.apply_operator): the right-hand sides of all excitations and the
// products y = A x of user vectors (e.g. a reduced basis for a Galerkin / least-squares projection of model
// predictions, docs/arsiv/hybrid-subspace.md). Works with the dense matrix and with the MLFMA operator.
void operator_outputs(Ctx& c, const LinearOperator& A, const mom::Assembler& asmb, io::ResultWriter& writer) {
  const index_t N = A.size();
  if (c.cfg.save_rhs) {
    c.ev.stage("solve", "Sağ taraf vektörleri yazılıyor");
    const std::size_t n_exc = c.cfg.n_excitations();
    std::vector<std::int32_t> idx(n_exc);
    for (std::size_t e = 0; e < n_exc; ++e) idx[e] = static_cast<std::int32_t>(e);
    const int h = writer.begin_operator_rows("rhs", idx, static_cast<std::size_t>(N));
    for (std::size_t e = 0; e < n_exc; ++e) {
      c.check_stop();
      const VectorXc b = mom::plane_wave_rhs(asmb, c.waves[e]);
      writer.write_operator_row(h, e, b.data());
    }
  }
  if (!c.cfg.apply_operator.empty()) {
    std::unique_ptr<io::InitialGuessFile> vf;
    try {
      vf = std::make_unique<io::InitialGuessFile>(c.cfg.apply_operator, static_cast<std::size_t>(N));
    } catch (const io::ConfigError& e) {
      throw JobError(kExitInput, std::string("outputs.apply_operator: ") + e.what());
    }
    const auto& labels = vf->excitations();
    c.ev.stage("solve", "Operatör " + std::to_string(labels.size()) + " vektöre uygulanıyor");
    if (labels.empty()) return;
    const int h = writer.begin_operator_rows("applied", labels, static_cast<std::size_t>(N));
    VectorXc x(N), y(N);
    for (std::size_t i = 0; i < labels.size(); ++i) {
      c.check_stop();
      vf->read(static_cast<std::size_t>(labels[i]), x.data());
      y.resize(N);
      A.apply(x, y);
      writer.write_operator_row(h, i, y.data());
      c.ev.progress("solve", static_cast<double>(i + 1) / static_cast<double>(labels.size()), i + 1 == labels.size());
    }
  }
}

// ------------------------------------------------------------------------------------------------
// Krylov loop shared by dense-iterative MoM and MLFMA.  `make_stronger` (may be empty): builds a second preconditioner for an
// excitation that M does not bring to the tolerance; it is then used for the rest of the job.  nullptr: not available.
using PrecondMaker = std::function<std::unique_ptr<Preconditioner>()>;
void iterative_solve_all(Ctx& c, const LinearOperator& A, const Preconditioner* M, const mom::Assembler& asmb,
                         Collector& col, PrecondMaker make_stronger = {}) {
  const std::size_t n_exc = c.cfg.n_excitations(), np = c.cfg.n_pol();
  const index_t N = A.size();
  const solver::SolverType st = solver::parse_solver_type(c.solver_type);

  solver::SolverOptions opt;
  opt.tol = c.cfg.tol;
  opt.max_iter = c.cfg.max_iter;
  opt.restart = c.cfg.restart;
  // MLFMA + EFIE and every open surface need a long Krylov memory (core/mlfma/README.md): enforce restart >= 100.
  if (((c.method == "mlfma" && c.form_name == "EFIE") || c.open_surface) && opt.restart < 100) {
    (void)std::fprintf(stderr, "[rka_solve] EFIE: GMRES restart %d -> 100\n", opt.restart);
    opt.restart = 100;
  }
  opt.stop_flag = &c.stop.flag;

  // Warm start: previous solution of the same polarisation, used only when the right-hand sides are
  // close enough that it is guaranteed to reduce the initial residual:
  //   ||b - A x_prev|| <= ||b - b_prev|| + tol ||b_prev||.
  std::vector<VectorXc> prev_x(np), prev_b(np);
  std::vector<bool> have(np, false);
  VectorXc b, x;
  int n_unconverged = 0;

  // One excitation.  With `make_stronger`, M gets at most 200 iterations (half of max_iter if that is less) and the stronger
  // preconditioner goes on from there; max_iter stays the limit of the sum.
  std::unique_ptr<Preconditioner> strong;
  auto solve_one = [&](std::size_t e, const VectorXc& rhs, VectorXc& sol) {
    if (!make_stronger || opt.max_iter < 2) return solver::solve(st, A, rhs, sol, opt, strong ? strong.get() : M);
    solver::SolverOptions o = opt;
    o.max_iter = std::min(200, opt.max_iter / 2);
    solver::SolverResult r = solver::solve(st, A, rhs, sol, o, M);
    if (r.converged || r.cancelled || c.stop.flag.load()) return r;
    (void)std::fprintf(stderr, "[rka_solve] residual %.3e after %d iterations with %s: changing to ilu0\n", r.final_rel_residual, r.iterations,
                       c.precond.c_str());
    strong = make_stronger();
    if (strong) col.note_fallback(e);
    make_stronger = {};
    c.check_stop();
    const int used = r.iterations;
    o.max_iter = opt.max_iter - used;
    if (opt.callback) o.callback = [&](int it, double res) { return opt.callback(used + it, res); };
    solver::SolverResult r2 = solver::solve(st, A, rhs, sol, o, strong ? strong.get() : M);
    r2.iterations += used;
    r2.residual_history.insert(r2.residual_history.begin(), r.residual_history.begin(), r.residual_history.end());
    return r2;
  };

  // Block GMRES (solver.block_size > 1): the excitations are solved in groups.  Every right-hand side that a group leaves
  // above the tolerance (nearly dependent right-hand sides, stagnation) is finished below by plain GMRES from the block solution.
  const std::size_t bs = static_cast<std::size_t>(c.cfg.block_size);
  if (bs > 1 && n_exc > 1 && !c.guess && st == solver::SolverType::GMRES && A.has_block() && M && M->has_block()) {
    for (std::size_t e0 = 0; e0 < n_exc; e0 += bs) {
      c.check_stop();
      const auto te = Clock::now();
      const std::size_t ne = std::min(bs, n_exc - e0);
      const MatrixXc B = mom::plane_wave_rhs(asmb, std::vector<mom::PlaneWave>(c.waves.begin() + static_cast<std::ptrdiff_t>(e0),
                                                                                c.waves.begin() + static_cast<std::ptrdiff_t>(e0 + ne)));
      MatrixXc X;
      auto prog = [&](int it, const std::vector<double>& r) {
        c.ev.iteration(static_cast<long>(e0), static_cast<long>(n_exc), it, *std::max_element(r.begin(), r.end()), it == 1 && e0 == 0);
        return !c.stop.flag.load();
      };
      const solver::BlockSolverResult br = solver::block_gmres(A, B, X, opt, M, prog);
      if (br.cancelled || c.stop.flag.load()) throw Cancelled{};
      const double share = seconds_since(te) / static_cast<double>(ne);
      for (std::size_t i = 0; i < ne; ++i) {
        const auto tf = Clock::now();
        const index_t col_i = static_cast<index_t>(i);
        std::vector<double> hist = br.residual_history[i];
        int its = br.iterations[i];
        double resid = br.final_rel_residual[i];
        x = X.col(col_i);
        bool converged = br.converged[i];
        if (!converged) {
          opt.callback = [&](int, double) { return !c.stop.flag.load(); };
          const solver::SolverResult res = solve_one(e0 + i, VectorXc(B.col(col_i)), x);
          if (res.cancelled || c.stop.flag.load()) throw Cancelled{};
          hist.insert(hist.end(), res.residual_history.begin(), res.residual_history.end());
          its = br.block_steps + res.iterations;
          resid = res.final_rel_residual;
          converged = res.converged;
          if (!converged) {
            ++n_unconverged;
            (void)std::fprintf(stderr, "[rka_solve] excitation %zu did not converge: residual %.3e after %d iterations\n", e0 + i, resid, its);
          }
        }
        if (hist.empty()) hist.push_back(resid);
        hist.back() = resid;  // the true residual
        col.process(e0 + i, x, std::move(hist), its, converged);
        emit_excitation_done(c, e0 + i, its, resid, share + seconds_since(tf));
      }
    }
    if (n_unconverged)
      (void)std::fprintf(stderr, "[rka_solve] WARNING: %d of %zu excitations did not reach tol=%g\n", n_unconverged, n_exc, c.cfg.tol);
    return;
  }

  for (std::size_t e = 0; e < n_exc; ++e) {
    c.check_stop();
    const std::size_t ip = e % np;
    const auto te = Clock::now();
    b = mom::plane_wave_rhs(asmb, c.waves[e]);
    const double bn = b.norm();
    if (c.guess && c.guess->has(e)) {  // user-supplied initial guess (e.g. surrogate prediction) replaces the warm start
      x.resize(N);
      c.guess->read(e, x.data());
    } else if (have[ip] && (b - prev_b[ip]).norm() < 0.7 * bn) x = prev_x[ip];
    else x = VectorXc::Zero(N);

    const long ex = static_cast<long>(e), nex = static_cast<long>(n_exc);
    opt.callback = [&, ex, nex](int it, double r) {
      c.ev.iteration(ex, nex, it, r, it == 1 && ex == 0);
      return !c.stop.flag.load();
    };
    const solver::SolverResult res = solve_one(e, b, x);
    if (res.cancelled || c.stop.flag.load()) throw Cancelled{};
    if (!res.converged) {
      ++n_unconverged;
      (void)std::fprintf(stderr, "[rka_solve] excitation %zu did not converge: residual %.3e after %d iterations%s\n", e,
                   res.final_rel_residual, res.iterations, res.breakdown ? " (breakdown)" : "");
    }
    prev_x[ip] = x;
    prev_b[ip] = b;
    have[ip] = true;

    std::vector<double> hist = res.residual_history;
    if (hist.empty()) hist.push_back(res.final_rel_residual);  // already converged from the warm start
    col.process(e, x, std::move(hist), res.iterations, res.converged);
    emit_excitation_done(c, e, res.iterations, res.final_rel_residual, seconds_since(te));
  }
  if (n_unconverged)
    (void)std::fprintf(stderr, "[rka_solve] WARNING: %d of %zu excitations did not reach tol=%g\n", n_unconverged, n_exc, c.cfg.tol);
}

// ------------------------------------------------------------------------------------------------
// Dense MoM
solver::PrecondType parse_precond(const std::string& s) { return solver::parse_precond_type(s); }

// Options of the near-field preconditioners. Closed bodies: SAI with 30 entries per row, ILU(0) in one part per thread.
// Open surfaces (EFIE; core/mlfma/README.md, "Open surfaces"): the SAI pattern grows with the local mesh density, because 30
// entries stop converging on meshes finer than ~lambda/15, and ILU(0) needs a diagonal shift and one part.
solver::PreconditionerConfig near_precond_config(const Ctx& c, solver::PrecondType type) {
  solver::PreconditionerConfig pc;
  pc.type = type;
  pc.ilu0.num_parts = 0;
  pc.sai.pattern_max_nnz = 30;
  pc.sai.matrix_max_nnz = 40;
  if (c.open_surface) {
    pc.sai.adaptive_fill = 1.0 / 12.0;
    pc.sai.adaptive_max = 90;
    pc.ilu0.diag_shift = cplx(0.0, 0.1);
    pc.ilu0.num_parts = 1;
  }
  return pc;
}

// Second preconditioner of an open surface with automatic settings (two sheets close to each other: SAI stalls, the shifted
// ILU(0) converges; core/mlfma/README.md).  It needs about the memory of the near field once more: skipped if that is short.
template <class S>
PrecondMaker ilu0_fallback(const Ctx& c, const Eigen::SparseMatrix<S, Eigen::RowMajor>& near) {
  if (!c.open_surface || c.cfg.preconditioner != "auto") return {};
  return [&c, &near]() -> std::unique_ptr<Preconditioner> {
    const double bytes = static_cast<double>(near.nonZeros()) * static_cast<double>(sizeof(S) + sizeof(int));
    if (bytes > 0.8 * static_cast<double>(available_memory_bytes())) {
      (void)std::fprintf(stderr, "[rka_solve] ilu0 needs %s, not enough memory\n", fmt_bytes(bytes).c_str());
      return nullptr;
    }
    return solver::make_preconditioner<S>(near, near_precond_config(c, solver::PrecondType::ILU0));
  };
}

void run_dense(Ctx& c, const geometry::PreparedMesh& pm, io::ResultWriter& writer, double& solve_seconds) {
  const index_t N = pm.rwg.size();
  mom::Assembler asmb(pm.mesh, pm.rwg, c.k, c.form, c.cfg.alpha);

  c.ev.stage("fill", "Yoğun MoM matrisi dolduruluyor (N=" + std::to_string(N) + ")");
  c.ev.progress("fill", 0.0, true);
  MatrixXc Z;
  try {
    Z.resize(N, N);
  } catch (const std::bad_alloc&) {
    throw JobError(kExitRuntime, "Yoğun MoM için bellek ayrılamadı (N=" + std::to_string(N) + ")");
  }
  asmb.assemble_dense(Z);
  c.check_stop();
  c.ev.progress("fill", 1.0, true);

  Collector col(c.cfg, pm, c.k, writer);
  const std::size_t n_exc = c.cfg.n_excitations(), np = c.cfg.n_pol();
  for (std::size_t e = 0; e < n_exc; ++e) {
    const auto& cf = c.cfg;
    c.waves.push_back({cf.inc_theta_deg[e / np] * PI / 180.0, cf.inc_phi_deg[e / np] * PI / 180.0, pol_of(cf.polarizations[e % np])});
  }
  {
    const DenseOperator dop(Z);
    operator_outputs(c, dop, asmb, writer);
  }

  if (c.solver_type == "none") {
    col.mark_unsolved();
    solve_seconds = 0;
  } else if (c.solver_type == "direct") {
    // ---- LU once, all right-hand sides in chunks
    c.ev.stage("precondition", "LU ayrıştırması (doğrudan çözücü)");
    c.ev.progress("precondition", 0.0, true);
    // sampled rows of Z (copy before the in-place factorisation) for an honest residual estimate
    const index_t ns = std::min<index_t>(N, 96);
    std::vector<index_t> rows(static_cast<std::size_t>(ns));
    for (index_t i = 0; i < ns; ++i) rows[static_cast<std::size_t>(i)] = i * N / ns;
    MatrixXc Zs(ns, N);
    for (index_t i = 0; i < ns; ++i) Zs.row(i) = Z.row(rows[static_cast<std::size_t>(i)]);
    solver::DenseLUSolver lu(std::move(Z));
    c.check_stop();
    c.ev.progress("precondition", 1.0, true);

    c.ev.stage("solve", std::to_string(n_exc) + " uyarım çözülüyor");
    const auto ts = Clock::now();
    const std::size_t chunk = std::clamp<std::size_t>(static_cast<std::size_t>(256e6 / (16.0 * static_cast<double>(N))), 1, 256);
    for (std::size_t e0 = 0; e0 < n_exc; e0 += chunk) {
      c.check_stop();
      const std::size_t e1 = std::min(n_exc, e0 + chunk);
      const auto tc = Clock::now();
      MatrixXc B = mom::plane_wave_rhs(asmb, std::span<const mom::PlaneWave>(c.waves.data() + e0, e1 - e0));
      MatrixXc X = lu.solve(B);
      const double t_solve_each = seconds_since(tc) / static_cast<double>(e1 - e0);
      for (std::size_t j = 0; j < e1 - e0; ++j) {
        c.check_stop();
        const std::size_t e = e0 + j;
        const auto te = Clock::now();
        const VectorXc x = X.col(static_cast<Eigen::Index>(j));
        VectorXc bs(ns);
        for (index_t i = 0; i < ns; ++i) bs[i] = B(rows[static_cast<std::size_t>(i)], static_cast<Eigen::Index>(j));
        const double res = (bs - Zs * x).norm() / std::max(bs.norm(), 1e-300);
        c.ev.iteration(static_cast<long>(e), static_cast<long>(n_exc), 1, res, e == 0);
        col.process(e, x, {res}, 1, res <= c.cfg.tol);  // false for NaN
        emit_excitation_done(c, e, 1, res, t_solve_each + seconds_since(te));
      }
    }
    solve_seconds = seconds_since(ts);
  } else {
    // ---- iterative on the dense operator
    c.ev.stage("precondition", "Ön koşullayıcı kuruluyor (" + c.precond + ")");
    c.ev.progress("precondition", 0.0, true);
    std::unique_ptr<Preconditioner> M;
    Eigen::SparseMatrix<cplx, Eigen::RowMajor> S;  // near field (ilu0, sai)
    const solver::PrecondType pt = parse_precond(c.precond);
    if (pt == solver::PrecondType::Jacobi) {
      M = std::make_unique<solver::DiagonalPreconditioner>(Z);
    } else if (pt == solver::PrecondType::BlockJacobi) {
      const Boxes bx = make_boxes(pm, 64);
      const auto part = solver::BlockPartition::from_labels(bx.label);
      M = std::make_unique<solver::BlockJacobiPreconditioner<cplx>>(Z, part);
    } else if (pt == solver::PrecondType::ILU0 || pt == solver::PrecondType::SAI) {
      // sparse near-field of the dense matrix: entries between a box and its 26 neighbours.  Open surfaces: boxes of 0.25
      // wavelength as in the MLFMA, so that a row has as many entries as the SAI pattern rule expects.
      const double per_box = static_cast<double>(N) * 0.0625 * c.lambda * c.lambda / pm.stats.total_area;
      const Boxes bx = make_boxes(pm, c.open_surface ? std::clamp(per_box, 16.0, 250.0) : 64.0);
      std::vector<std::vector<int>> cols(static_cast<std::size_t>(N));
#pragma omp parallel for schedule(static)
      for (index_t i = 0; i < N; ++i) {
        auto& row = cols[static_cast<std::size_t>(i)];
        const auto& ci = bx.cell[static_cast<std::size_t>(i)];
        for (index_t j = 0; j < N; ++j) {
          const auto& cj = bx.cell[static_cast<std::size_t>(j)];
          if (std::abs(ci[0] - cj[0]) <= 1 && std::abs(ci[1] - cj[1]) <= 1 && std::abs(ci[2] - cj[2]) <= 1)
            row.push_back(static_cast<int>(j));
        }
      }
      S.resize(N, N);
      Eigen::VectorXi sizes(N);
      for (index_t i = 0; i < N; ++i) sizes[i] = static_cast<int>(cols[static_cast<std::size_t>(i)].size());
      S.reserve(sizes);
      for (index_t i = 0; i < N; ++i)
        for (int j : cols[static_cast<std::size_t>(i)]) S.insert(i, j) = Z(i, j);
      S.makeCompressed();
      M = solver::make_preconditioner<cplx>(S, near_precond_config(c, pt));
      if (!c.open_surface) S.resize(0, 0);  // only ilu0_fallback needs it later
    }
    c.check_stop();
    c.ev.progress("precondition", 1.0, true);

    c.ev.stage("solve", std::to_string(n_exc) + " uyarım çözülüyor");
    const auto ts = Clock::now();
    DenseOperator op(Z);
    iterative_solve_all(c, op, M.get(), asmb, col, ilu0_fallback(c, S));
    solve_seconds = seconds_since(ts);
  }

  c.ev.stage("farfield", "Uzak alan ve RCS toplandı");
  c.ev.progress("farfield", 1.0, true);
  c.ev.stage("write", "Sonuçlar yazılıyor");
  col.write_all();
}

// ------------------------------------------------------------------------------------------------
#ifdef RKA_HAVE_MLFMA
void run_mlfma(Ctx& c, const geometry::PreparedMesh& pm, io::ResultWriter& writer, double& solve_seconds) {
  const index_t N = pm.rwg.size();
  mlfma::MlfmaOptions mo;
  mo.digits = c.cfg.mlfma_digits;
  mo.leaf_box_wavelengths = c.cfg.mlfma_leaf_box_wavelengths;
  mo.near_field_single = c.cfg.mlfma_near_field_single;
#ifdef _OPENMP
  mo.num_threads = omp_get_max_threads();
#endif

  c.ev.stage("fill", "MLFMA operatörü kuruluyor (N=" + std::to_string(N) + ")");
  c.ev.progress("fill", 0.0, true);
  // sub-stage weights of the fill progress bar
  auto weight = [](const std::string& s, double& lo, double& hi) {
    if (s == "tree") { lo = 0.00; hi = 0.05; }
    else if (s == "near_field") { lo = 0.05; hi = 0.70; }
    else if (s == "translation") { lo = 0.70; hi = 0.80; }
    else { lo = 0.80; hi = 1.00; }  // patterns / unknown
  };
  auto progress = [&](const std::string& s, double f) {
    double lo, hi;
    weight(s, lo, hi);
    c.ev.progress("fill", lo + (hi - lo) * std::min(1.0, std::max(0.0, f)), false, s);
    // the operator build cannot be interrupted; the watchdog in main() handles prompt termination
  };
  mlfma::MlfmaOperator op(pm, c.k, c.form, c.cfg.alpha, mo, progress);
  c.check_stop();
  c.ev.progress("fill", 1.0, true);

  const auto* nf_s = op.near_field_single();
  const auto* nf_d = op.near_field_double();
  c.ev.emit({{"event", "setup"},
             {"method", "mlfma"},
             {"formulation", c.form_name},
             {"levels", op.levels()},
             {"memory_bytes", static_cast<std::int64_t>(op.memory_bytes())}});

  // ---- preconditioner from the near-field matrix
  c.ev.stage("precondition", "Ön koşullayıcı kuruluyor (" + c.precond + ")");
  c.ev.progress("precondition", 0.0, true);
  std::unique_ptr<Preconditioner> M;
  const solver::PrecondType pt = parse_precond(c.precond);
  if (pt != solver::PrecondType::None) {
    const auto part = solver::BlockPartition::from_labels(op.leaf_box_of_unknown());
    solver::PreconditionerConfig pc = near_precond_config(c, pt);
    pc.partition = &part;
    if (nf_s) M = solver::make_preconditioner<cplxf>(*nf_s, pc);
    else if (nf_d) M = solver::make_preconditioner<cplx>(*nf_d, pc);
    else throw JobError(kExitRuntime, "MLFMA yakın alan matrisi yok");
  }
  c.check_stop();
  c.ev.progress("precondition", 1.0, true);

  Collector col(c.cfg, pm, c.k, writer);
  const std::size_t n_exc = c.cfg.n_excitations(), np = c.cfg.n_pol();
  for (std::size_t e = 0; e < n_exc; ++e) {
    const auto& cf = c.cfg;
    c.waves.push_back({cf.inc_theta_deg[e / np] * PI / 180.0, cf.inc_phi_deg[e / np] * PI / 180.0, pol_of(cf.polarizations[e % np])});
  }
  operator_outputs(c, op, op.assembler(), writer);
  if (c.solver_type == "none") {
    col.mark_unsolved();
  } else {
    c.ev.stage("solve", std::to_string(n_exc) + " uyarım çözülüyor");
    const auto ts = Clock::now();
    iterative_solve_all(c, op, M.get(), op.assembler(), col, nf_s ? ilu0_fallback(c, *nf_s) : ilu0_fallback(c, *nf_d));
    solve_seconds = seconds_since(ts);
  }

  c.ev.stage("farfield", "Uzak alan ve RCS toplandı");
  c.ev.progress("farfield", 1.0, true);
  c.ev.stage("write", "Sonuçlar yazılıyor");
  col.write_all();
}
#endif

}  // namespace

// ------------------------------------------------------------------------------------------------
static int run_inner(Ctx& c) {
  const CliOptions& cli = c.cli;
  io::EventEmitter& ev = c.ev;

  int& threads = c.threads;
#ifdef _OPENMP
  if (cli.threads > 0) omp_set_num_threads(cli.threads);
  threads = omp_get_max_threads();
#endif
  ev.emit({{"event", "start"}, {"version", RKA_SOLVER_VERSION}, {"threads", threads}});

  // ---- job.json
  try {
    c.cfg = io::load_job_config(cli.config);
  } catch (const io::ConfigError& e) {
    throw JobError(kExitInput, e.what());
  }
  const io::JobConfig& cfg = c.cfg;
  c.k = wavenumber(cfg.frequency_hz);
  c.lambda = wavelength(cfg.frequency_hz);

  // ---- mesh
  if (!fs::is_regular_file(cfg.mesh_file)) throw JobError(kExitInput, "Ağ dosyası okunamadı: dosya yok: " + cfg.mesh_file);
  std::optional<geometry::PreparedMesh> pm_opt;
  try {
    pm_opt.emplace(geometry::load_prepared_mesh(cfg.mesh_file, cfg.mesh_scale));
  } catch (const std::exception& e) {
    throw JobError(kExitInput, std::string("Ağ dosyası okunamadı: ") + e.what());
  }
  geometry::PreparedMesh& pm = *pm_opt;  // not moved from here on (Assembler keeps references)
  for (const auto& w : pm.warnings) (void)std::fprintf(stderr, "[rka_solve] mesh warning: %s\n", w.c_str());
  const index_t N = pm.rwg.size();
  if (pm.stats.n_triangles == 0 || N == 0)
    throw JobError(kExitInput, "Ağda çözülecek bilinmeyen yok (kapalı/kenar paylaşan üçgen bulunamadı)");
  ev.emit({{"event", "mesh"},
           {"n_vertices", pm.stats.n_vertices},
           {"n_triangles", pm.stats.n_triangles},
           {"n_unknowns", N},
           {"closed", pm.stats.closed},
           {"max_edge_wavelengths", pm.stats.edge_max / c.lambda},
           {"bbox_min", {pm.stats.bbox_min[0], pm.stats.bbox_min[1], pm.stats.bbox_min[2]}},
           {"bbox_max", {pm.stats.bbox_max[0], pm.stats.bbox_max[1], pm.stats.bbox_max[2]}}});
  c.check_stop();

  // ---- formulation
  c.form = mom::parse_formulation(cfg.formulation);
  if (c.form == mom::Formulation::Auto) c.form = pm.stats.closed ? mom::Formulation::CFIE : mom::Formulation::EFIE;
  c.form_name = mom::to_string(c.form);
  for (auto& ch : c.form_name) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  if ((c.form == mom::Formulation::MFIE || c.form == mom::Formulation::CFIE) && !pm.stats.closed)
    throw JobError(kExitUnsupported, c.form_name + " yalnızca kapalı yüzeylerde kullanılabilir");

  c.open_surface = !pm.stats.closed;

  // ---- method
  const double dense_bytes = 16.0 * static_cast<double>(N) * static_cast<double>(N);
  const double avail = static_cast<double>(available_memory_bytes());
  c.method = cfg.method;
#ifdef RKA_HAVE_MLFMA
  constexpr bool have_mlfma = true;
#else
  constexpr bool have_mlfma = false;
#endif
  if (c.method == "auto") {
    c.method = N <= 15000 ? "mom" : "mlfma";
    if (c.method == "mlfma" && !have_mlfma) {
      (void)std::fprintf(stderr, "[rka_solve] MLFMA bu derlemede yok; yoğun MoM'a düşülüyor (N=%lld)\n", static_cast<long long>(N));
      c.method = "mom";
    }
  }
  if (c.method == "mlfma" && !have_mlfma) throw JobError(kExitUnsupported, "MLFMA bu derlemede yok");
  if (c.method == "mom" && dense_bytes > 0.9 * avail) {
    throw JobError(kExitUnsupported, "Yoğun MoM için bellek yetersiz: " + fmt_bytes(dense_bytes) + " gerekli, " + fmt_bytes(avail) +
                                         " kullanılabilir" + (have_mlfma ? " (method=mlfma kullanın)" : " (MLFMA bu derlemede yok)"));
  }

  // ---- solver.initial_guess (used by the Krylov solvers; the direct LU solver ignores it)
  if (!cfg.initial_guess.empty()) {
    try {
      c.guess = std::make_unique<io::InitialGuessFile>(cfg.initial_guess, static_cast<std::size_t>(N));
    } catch (const io::ConfigError& e) {
      throw JobError(kExitInput, e.what());
    }
  }

  // ---- solver / preconditioner policy
  c.solver_type = cfg.solver;
  if (c.solver_type == "auto") c.solver_type = c.method == "mom" ? "direct" : "gmres";
  if (c.solver_type == "direct" && c.method != "mom") throw JobError(kExitUnsupported, "direct çözücü yalnızca method=mom ile kullanılabilir");
  c.precond = cfg.preconditioner;
  // auto: MLFMA and open surfaces -> SAI on the near field (core/mlfma/README.md: block-Jacobi does not converge for EFIE);
  // dense iterative on closed bodies -> block-Jacobi on spatial boxes.
  if (c.precond == "auto")
    c.precond = c.solver_type == "direct" ? "none" : (c.method == "mlfma" || c.open_surface ? "sai" : "block_jacobi");
  if (c.solver_type == "direct" || c.solver_type == "none") c.precond = "none";
  if (c.guess && c.solver_type == "direct")
    (void)std::fprintf(stderr, "[rka_solve] solver.initial_guess is ignored by the direct solver\n");

  // ---- setup event (MLFMA emits its own once the octree exists: levels/memory are known only then)
  if (c.method == "mom") {
    ev.emit({{"event", "setup"},
             {"method", "mom"},
             {"formulation", c.form_name},
             {"levels", 0},
             {"memory_bytes", static_cast<std::int64_t>(dense_bytes)}});
  }

  // ---- result file (written next to the target as <output>.tmp, renamed at the end)
  const fs::path out_path = fs::absolute(cli.output);
  std::error_code ec;
  fs::create_directories(out_path.parent_path(), ec);
  const std::string tmp = out_path.string() + ".tmp";
  c.out.set_tmp(tmp);

  std::vector<double> verts(static_cast<std::size_t>(pm.mesh.n_vertices()) * 3);
  std::vector<std::int32_t> tris(static_cast<std::size_t>(pm.mesh.n_triangles()) * 3);
  for (std::size_t i = 0; i < pm.mesh.vertices.size(); ++i)
    for (int d = 0; d < 3; ++d) verts[3 * i + d] = pm.mesh.vertices[i][d];
  for (std::size_t i = 0; i < pm.mesh.triangles.size(); ++i)
    for (int d = 0; d < 3; ++d) tris[3 * i + d] = pm.mesh.triangles[i][d];

  double solve_seconds = 0;
  {
    std::unique_ptr<io::ResultWriter> writer;
    try {
      writer = std::make_unique<io::ResultWriter>(tmp);
      io::ResultHeader h;
      h.solver_version = RKA_SOLVER_VERSION;
      h.frequency_hz = cfg.frequency_hz;
      h.wavelength_m = c.lambda;
      h.alpha = cfg.alpha;
      h.n_unknowns = N;
      h.method = c.method;
      h.formulation = c.form_name;
      h.mode = cfg.mode;
      h.config_json = cfg.raw_json;
      h.git_commit = RKA_BUILD_GIT_COMMIT;
      h.git_dirty = RKA_BUILD_GIT_DIRTY;
      h.compiler = RKA_BUILD_COMPILER;
      h.build_flags = RKA_BUILD_FLAGS;
      h.created_at = utc_now();
      h.mesh_sha256 = io::sha256_file(cfg.mesh_file);
      h.threads = c.threads;
      h.tolerance = cfg.tol;
      h.vertices = verts;
      h.triangles = tris;
      h.theta_deg = cfg.inc_theta_deg;
      h.phi_deg = cfg.inc_phi_deg;
      h.polarizations = cfg.polarizations;
      writer->write_header(h);
      if (cfg.save_rwg)
        writer->write_rwg(pm.rwg.edge_v0, pm.rwg.edge_v1, pm.rwg.tri_plus, pm.rwg.tri_minus, pm.rwg.vert_plus, pm.rwg.vert_minus);

      if (c.method == "mom") run_dense(c, pm, *writer, solve_seconds);
#ifdef RKA_HAVE_MLFMA
      else run_mlfma(c, pm, *writer, solve_seconds);
#endif
      c.check_stop();
      const double total = seconds_since(c.t0);
      const std::int64_t peak = peak_rss_bytes();
      writer->write_timings(solve_seconds, total, peak);
      writer->close();
    } catch (const io::ResultError& e) {
      throw JobError(kExitRuntime, std::string("Sonuç dosyası yazılamadı: ") + e.what());
    }
  }
  c.check_stop();
  try {
    c.out.commit(out_path.string());
  } catch (const std::exception& e) {
    throw JobError(kExitRuntime, std::string("Sonuç dosyası taşınamadı: ") + e.what());
  }
  ev.emit({{"event", "done"},
           {"output", out_path.string()},
           {"seconds", seconds_since(c.t0)},
           {"peak_memory_bytes", peak_rss_bytes()}});
  return kExitOk;
}

int run_job(const CliOptions& cli, io::EventEmitter& ev, const StopState& stop, OutputGuard& out, Clock::time_point t0) {
  Ctx c(cli, ev, stop, out, t0);
  try {
    return run_inner(c);
  } catch (const Cancelled&) {
    out.remove_tmp();
    return stop.signal.load() == SIGINT ? kExitSigInt : kExitSigTerm;
  } catch (const JobError& e) {
    out.remove_tmp();
    ev.error(e.what());
    return e.code;
  } catch (const io::ConfigError& e) {  // a wrong row of a vector file, found while solving
    out.remove_tmp();
    ev.error(e.what());
    return kExitInput;
  } catch (const std::bad_alloc&) {
    out.remove_tmp();
    ev.error("Bellek yetersiz (std::bad_alloc)");
    return kExitRuntime;
  } catch (const std::invalid_argument& e) {
    out.remove_tmp();
    ev.error(e.what());
    return kExitUnsupported;
  } catch (const std::exception& e) {
    out.remove_tmp();
    ev.error(std::string("Çözücü hatası: ") + e.what());
    return kExitRuntime;
  }
}

}  // namespace rka_solve
