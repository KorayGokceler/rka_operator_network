#include <chrono>
#include <cstdio>
#include <cstdlib>
#include "rka/geometry/generators.hpp"
#include "rka/geometry/topology.hpp"
#include "rka/mom/assembler.hpp"
using namespace rka; using namespace rka::mom; using namespace rka::geometry;
int main(int argc, char** argv) {
  double h = argc > 1 ? atof(argv[1]) : 0.628; double R = argc > 2 ? atof(argv[2]) : 1.0;
  TriangleMesh m = sphere_by_edge_length(R, h); auto topo = build_topology(m); auto rwg = build_rwg(m, topo);
  std::printf("N=%ld\n", (long)rwg.size());
  AssemblyOptions ref; ref.singular_outer_m = 14; ref.vertex_outer_points = 256; ref.near_outer_points = 256; ref.near_inner_points = 64; ref.near_ratio = 1e9;
  for (auto f : {Formulation::EFIE, Formulation::MFIE}) {
    Assembler Rr(m, rwg, 1.0, f, 0.5, ref); MatrixXc Zr = Rr.assemble_dense();
    auto test = [&](const char* name, AssemblyOptions o) { Assembler A(m, rwg, 1.0, f, 0.5, o); MatrixXc Z = A.assemble_dense(); std::printf("%s %-28s rel err %.3e\n", to_string(f).c_str(), name, (Z - Zr).norm() / Zr.norm()); };
    test("default", {});
    for (int sm : {4, 5, 6, 8}) for (int vp : {7, 12, 16}) { AssemblyOptions o; o.singular_outer_m = sm; o.vertex_outer_points = vp; char b[64]; std::snprintf(b, 64, "sing m=%d vert=%d", sm, vp); test(b, o); }
    for (int np : {3, 7, 12}) { AssemblyOptions o; o.near_outer_points = np; char b[64]; std::snprintf(b, 64, "near=%d", np); test(b, o); }
    { AssemblyOptions o; o.near_ratio = 1.0; test("near_ratio 1.0", o); }
    { AssemblyOptions o; o.near_ratio = 4.0; test("near_ratio 4.0", o); }
    { AssemblyOptions o; o.mid_points = 3; test("mid 3", o); }
    { AssemblyOptions o; o.far_points = 1; o.mid_ratio = 0.1; test("all far 1pt", o); }
    { AssemblyOptions o; o.far_points = 3; o.mid_ratio = 0.1; test("all far 3pt", o); }
  }
}
