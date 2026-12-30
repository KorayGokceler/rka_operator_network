// Benchmark (not a test): dense MoM fill + LU timing on a sphere with ~lambda/10 mesh.
//   rka_mom_bench [--freq F] [--form efie|mfie|cfie] [--threads T]
// F = geodesic frequency, N = 30 F^2 unknowns (F=13 -> 5070, F=18 -> 9720).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "rka/geometry/generators.hpp"
#include "rka/geometry/topology.hpp"
#include "rka/mom/solver.hpp"

using namespace rka;
using namespace rka::mom;
using namespace rka::geometry;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
  int freq = 13, threads = 2;
  std::string form = "efie";
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--freq")) freq = std::atoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--form")) form = argv[i + 1];
    else if (!std::strcmp(argv[i], "--threads")) threads = std::atoi(argv[i + 1]);
  }
#ifdef _OPENMP
  omp_set_num_threads(threads);
#endif
  const double k = 2 * PI;                        // lambda = 1 m
  const double radius = 0.1 * freq / 1.0515;      // mean edge ~ lambda/10
  double t0 = now();
  TriangleMesh m = geodesic_sphere(radius, freq);
  MeshTopology topo = build_topology(m);
  RwgBasis rwg = build_rwg(m, topo);
  double t1 = now();
  std::printf("mesh: R=%.3f lambda, Nt=%ld N=%ld  (setup %.3fs), threads=%d\n", radius, static_cast<long>(m.n_triangles()), static_cast<long>(rwg.size()), t1 - t0, threads);

  AssemblyOptions opt;
  opt.num_threads = threads;
  DenseMomSolver solver(m, rwg, k, parse_formulation(form), 0.5, opt);
  const PlaneWave w{0.0, 0.0, Polarization::Theta};
  const PlaneWave ws[1] = {w};
  t0 = now();
  auto r = solver.monostatic(ws);  // assembles, factorises, solves, far field
  t1 = now();
  std::printf("%s: fill %.2fs  LU %.2fs  total(first RCS) %.2fs   sigma_mono = %.4f m^2 (%.2f dBsm)\n", to_string(solver.assembler().formulation()).c_str(),
              solver.fill_seconds(), solver.lu_seconds(), t1 - t0, r[0].sigma_theta, 10 * std::log10(r[0].sigma_theta));
  // extra incidences: solve cost
  std::vector<PlaneWave> many;
  for (int i = 0; i < 20; ++i) many.push_back({PI * i / 20.0, 0.0, Polarization::Theta});
  t0 = now();
  auto r2 = solver.monostatic(many);
  t1 = now();
  std::printf("20 further monostatic angles (rhs + solve + farfield): %.2fs\n", t1 - t0);
  std::printf("matrix memory: %.2f GB\n", 16.0 * rwg.size() * rwg.size() / 1e9);
  return 0;
}
