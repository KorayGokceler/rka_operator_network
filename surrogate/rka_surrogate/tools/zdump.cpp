// Dense MoM impedance matrix dump for the warm-start benchmark (surrogate/rka_surrogate/tools/warmstart_bench.py).
//
//   zdump <mesh.obj> <frequency_hz> <out.bin> [formulation=auto] [alpha=0.5]
//
// Builds exactly the operator rka_solve uses with method "mom" (same mesh preparation, RWG ordering, formulation and
// CFIE alpha) and writes Z as raw complex128, column-major (N, N) (numpy: np.fromfile(p, np.complex128).reshape(N, N).T).
// One line of JSON with N and the formulation goes to stdout. Only meant for small N (16 N^2 bytes).
// Build (against an existing rka build tree B, sources S):
//   c++ -O2 -std=gnu++20 -fopenmp -I$S/core/{common,geometry,mom,quadrature}/include -isystem /usr/include/eigen3 \
//       zdump.cpp $B/core/mom/librka_mom.a $B/core/quadrature/librka_quadrature.a $B/core/geometry/librka_geometry.a -o zdump
#include <cstdio>
#include <fstream>
#include <string>

#include "rka/geometry/prepare.hpp"
#include "rka/mom/assembler.hpp"

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: zdump mesh.obj frequency_hz out.bin [formulation] [alpha]\n");
    return 2;
  }
  using namespace rka;
  const double f = std::stod(argv[2]);
  const std::string form_s = argc > 4 ? argv[4] : "auto";
  const double alpha = argc > 5 ? std::stod(argv[5]) : 0.5;
  geometry::PreparedMesh pm = geometry::load_prepared_mesh(argv[1], 1.0);
  mom::Formulation form = mom::parse_formulation(form_s);
  if (form == mom::Formulation::Auto) form = pm.stats.closed ? mom::Formulation::CFIE : mom::Formulation::EFIE;
  mom::Assembler asmb(pm.mesh, pm.rwg, wavenumber(f), form, alpha);
  const MatrixXc Z = asmb.assemble_dense();
  std::ofstream os(argv[3], std::ios::binary);
  os.write(reinterpret_cast<const char*>(Z.data()), static_cast<std::streamsize>(sizeof(cplx) * Z.size()));
  std::printf("{\"n_unknowns\": %lld, \"formulation\": \"%s\"}\n", static_cast<long long>(Z.rows()),
              mom::to_string(form).c_str());
  return os.good() ? 0 : 1;
}
