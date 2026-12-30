#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>

#include "rka/geometry/generators.hpp"
#include "rka/geometry/io.hpp"
#include "rka/geometry/prepare.hpp"
#include "rka/geometry/rwg.hpp"
#include "rka/geometry/topology.hpp"

using namespace rka;
using namespace rka::geometry;

namespace {
std::string tmp_path(const std::string& name) {
  return (std::filesystem::temp_directory_path() / ("rka_geom_test_" + name)).string();
}

void expect_same_geometry(const TriangleMesh& a, const TriangleMesh& b, double tol = 1e-12) {
  ASSERT_EQ(a.n_triangles(), b.n_triangles());
  ASSERT_EQ(a.n_vertices(), b.n_vertices());
  for (index_t t = 0; t < a.n_triangles(); ++t) {
    auto va = a.tri_vertices(t), vb = b.tri_vertices(t);
    for (int k = 0; k < 3; ++k) EXPECT_LT((va[k] - vb[k]).norm(), tol);
  }
}
}  // namespace

TEST(Generators, IcosphereCounts) {
  for (int level = 0; level <= 3; ++level) {
    TriangleMesh m = icosphere(2.0, level);
    const int f = 1 << level;
    EXPECT_EQ(m.n_triangles(), 20 * f * f);
    EXPECT_EQ(m.n_vertices(), 10 * f * f + 2);
    MeshTopology topo = build_topology(m);
    EXPECT_EQ(topo.n_edges, 30 * f * f);
    EXPECT_TRUE(topo.closed());
    EXPECT_EQ(topo.n_interior_edges, 30 * f * f);
    EXPECT_TRUE(is_consistently_oriented(m, topo));
    EXPECT_GT(m.signed_volume(), 0);
    for (index_t t = 0; t < m.n_triangles(); ++t) EXPECT_GT(m.normal[t].dot(m.centroid[t]), 0.0);
    // Euler characteristic V - E + F = 2
    EXPECT_EQ(m.n_vertices() - topo.n_edges + m.n_triangles(), 2);
  }
  TriangleMesh m = icosphere(1.0, 4);
  EXPECT_NEAR(m.total_area(), 4 * PI, 4 * PI * 2e-3);
  EXPECT_NEAR(m.signed_volume(), 4.0 / 3.0 * PI, 4.0 / 3.0 * PI * 5e-3);
  for (const Vec3& v : m.vertices) EXPECT_NEAR(v.norm(), 1.0, 1e-14);
}

TEST(Generators, GeodesicNonPowerOfTwoAndEdgeLength) {
  TriangleMesh m = geodesic_sphere(1.0, 7);
  EXPECT_EQ(m.n_triangles(), 20 * 49);
  MeshTopology topo = build_topology(m);
  EXPECT_TRUE(topo.closed());
  EXPECT_GT(m.signed_volume(), 0);
  TriangleMesh s = sphere_by_edge_length(1.0, 0.1);
  MeshStats st = compute_stats(s, build_topology(s));
  EXPECT_LT(st.edge_mean, 0.11);
  EXPECT_GT(st.edge_mean, 0.07);
  EXPECT_LT(st.edge_max, 0.125);
}

TEST(Generators, PlateAndBox) {
  TriangleMesh p = plate(3.0, 2.0, 6, 4);
  EXPECT_EQ(p.n_triangles(), 48);
  MeshTopology tp = build_topology(p);
  EXPECT_FALSE(tp.closed());
  EXPECT_EQ(tp.n_boundary_edges, 2 * (6 + 4));
  EXPECT_NEAR(p.total_area(), 6.0, 1e-13);
  for (const Vec3& n : p.normal) EXPECT_NEAR(n.z(), 1.0, 1e-14);
  // interior edges: total edges - boundary
  EXPECT_EQ(tp.n_interior_edges, tp.n_edges - tp.n_boundary_edges);
  EXPECT_EQ(build_rwg(p, tp).size(), tp.n_interior_edges);

  TriangleMesh b = box(1.0, 2.0, 3.0, 2, 3, 4);
  MeshTopology tb = build_topology(b);
  EXPECT_TRUE(tb.closed());
  EXPECT_NEAR(b.signed_volume(), 6.0, 1e-12);
  EXPECT_NEAR(b.total_area(), 2 * (2 + 3 + 6), 1e-12);
  EXPECT_TRUE(is_consistently_oriented(b, tb));
  for (index_t t = 0; t < b.n_triangles(); ++t) EXPECT_GT(b.normal[t].dot(b.centroid[t]), 0.0);
  TriangleMesh c = cube(2.0, 3);
  EXPECT_EQ(c.n_triangles(), 6 * 9 * 2);
  EXPECT_NEAR(c.signed_volume(), 8.0, 1e-12);
}

TEST(Topology, OrientationFix) {
  TriangleMesh ref = icosphere(1.0, 2);
  TriangleMesh m = ref;
  std::mt19937 rng(7);
  index_t nflip = 0;
  for (index_t t = 0; t < m.n_triangles(); ++t)
    if (rng() % 3 == 0) { m.flip_triangle(t); ++nflip; }
  MeshTopology topo = build_topology(m);
  EXPECT_FALSE(is_consistently_oriented(m, topo));
  OrientationReport rep = orient_surface(m, topo);
  EXPECT_TRUE(rep.consistent);
  EXPECT_EQ(rep.n_components, 1);
  EXPECT_EQ(rep.n_closed_components, 1);
  topo = build_topology(m);
  m.compute_geometry();
  EXPECT_TRUE(is_consistently_oriented(m, topo));
  EXPECT_GT(m.signed_volume(), 0);
  for (index_t t = 0; t < m.n_triangles(); ++t) EXPECT_GT(m.normal[t].dot(m.centroid[t]), 0.0);

  // fully inverted sphere is fixed to outward
  TriangleMesh inv = ref;
  for (index_t t = 0; t < inv.n_triangles(); ++t) inv.flip_triangle(t);
  orient_surface(inv, build_topology(inv));
  inv.compute_geometry();
  EXPECT_GT(inv.signed_volume(), 0);
}

TEST(Topology, NonManifoldDetected) {
  // three triangles sharing one edge
  TriangleMesh m;
  m.vertices = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}};
  m.triangles = {{0, 1, 2}, {1, 0, 3}, {0, 1, 4}};
  m.compute_geometry();
  MeshTopology topo = build_topology(m);
  EXPECT_EQ(topo.n_nonmanifold_edges, 1);
  EXPECT_EQ(topo.n_interior_edges, 0);
  EXPECT_FALSE(topo.closed());
  RwgBasis rwg = build_rwg(m, topo);
  EXPECT_EQ(rwg.size(), 0);
  RwgOptions strict;
  strict.strict_manifold = true;
  EXPECT_THROW(build_rwg(m, topo, strict), std::runtime_error);
}

TEST(Rwg, DefinitionAndContinuity) {
  TriangleMesh m = icosphere(1.0, 2);
  MeshTopology topo = build_topology(m);
  RwgBasis rwg = build_rwg(m, topo);
  ASSERT_EQ(rwg.size(), topo.n_interior_edges);
  double div_sum_max = 0;
  for (index_t n = 0; n < rwg.size(); ++n) {
    const Vec3 mid = rwg.edge_midpoint(m, n);
    const Vec3& a = m.vertices[rwg.edge_v0[n]];
    const Vec3& b = m.vertices[rwg.edge_v1[n]];
    EXPECT_NEAR(rwg.length[n], (a - b).norm(), 1e-14);
    // normal-to-edge flux continuity at the edge midpoint: f+.nu == f-.nu with nu pointing T+ -> T-
    Vec3 e = (b - a).normalized();
    // in-plane normal of T+ edge pointing out of T+: use the plane of T+
    const Vec3 fp = rwg.f(m, n, +1, mid), fm = rwg.f(m, n, -1, mid);
    auto perp = [&](Vec3 v) { v -= v.dot(e) * e; return v.normalized(); };
    const Vec3 nup = perp(mid - m.vertices[rwg.vert_plus[n]]);  // outward from T+ across the edge
    EXPECT_NEAR(fp.dot(nup), 1.0, 1e-12);                                  // l*h/(2A) = 1
    const Vec3 num = perp(m.vertices[rwg.vert_minus[n]] - mid);   // from edge into T-
    EXPECT_NEAR(fm.dot(num), 1.0, 1e-12);
    // divergence times area gives the flux through the edge
    EXPECT_NEAR(rwg.div(m, n, +1) * m.area[rwg.tri_plus[n]], rwg.length[n], 1e-13);
    EXPECT_NEAR(rwg.div(m, n, -1) * m.area[rwg.tri_minus[n]], -rwg.length[n], 1e-13);
    div_sum_max = std::max(div_sum_max, std::abs(rwg.div(m, n, +1) * m.area[rwg.tri_plus[n]] + rwg.div(m, n, -1) * m.area[rwg.tri_minus[n]]));
    // tri_rwg table consistency
    EXPECT_EQ(rwg.rwg_of(rwg.tri_plus[n], rwg.local_plus[n]), n);
    EXPECT_EQ(rwg.rwg_of(rwg.tri_minus[n], rwg.local_minus[n]), n);
    EXPECT_EQ(rwg.sign_in(n, rwg.tri_plus[n]), +1);
    EXPECT_EQ(rwg.sign_in(n, rwg.tri_minus[n]), -1);
  }
  EXPECT_LT(div_sum_max, 1e-13);
}

TEST(Io, ObjRoundTripWithQuads) {
  const std::string p = tmp_path("quad.obj");
  {
    std::ofstream f(p);
    f << "# comment\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvn 0 0 1\nvt 0 0\nf 1/1/1 2/1/1 3/1/1 4/1/1\nf -4 -3 -2\n";
  }
  TriangleMesh m = load_mesh(p, 2.0);
  EXPECT_EQ(m.n_triangles(), 3);
  EXPECT_NEAR(m.total_area(), 4.0 + 2.0, 1e-12);
  std::filesystem::remove(p);

  TriangleMesh s = icosphere(1.0, 1);
  write_obj(p, s);
  TriangleMesh r = read_obj(p);
  expect_same_geometry(s, r, 1e-15);
  std::filesystem::remove(p);
}

TEST(Io, StlAsciiAndBinaryWeld) {
  TriangleMesh s = icosphere(1.5, 1);
  const std::string pa = tmp_path("a.stl"), pb = tmp_path("b.stl");
  {
    std::ofstream f(pa);
    f << "solid test\n";
    for (index_t t = 0; t < s.n_triangles(); ++t) {
      auto v = s.tri_vertices(t);
      f << "facet normal " << s.normal[t].x() << " " << s.normal[t].y() << " " << s.normal[t].z() << "\n outer loop\n";
      for (int k = 0; k < 3; ++k) { char buf[128]; std::snprintf(buf, sizeof buf, "vertex %.9e %.9e %.9e\n", v[k].x(), v[k].y(), v[k].z()); f << buf; }
      f << " endloop\nendfacet\n";
    }
    f << "endsolid test\n";
  }
  {
    std::ofstream f(pb, std::ios::binary);
    char hdr[80] = {};
    f.write(hdr, 80);
    std::uint32_t nt = static_cast<std::uint32_t>(s.n_triangles());
    f.write(reinterpret_cast<char*>(&nt), 4);
    for (index_t t = 0; t < s.n_triangles(); ++t) {
      float nrm[3] = {0, 0, 0};
      f.write(reinterpret_cast<char*>(nrm), 12);
      auto v = s.tri_vertices(t);
      for (int k = 0; k < 3; ++k) { float c[3] = {float(v[k].x()), float(v[k].y()), float(v[k].z())}; f.write(reinterpret_cast<char*>(c), 12); }
      std::uint16_t attr = 0;
      f.write(reinterpret_cast<char*>(&attr), 2);
    }
  }
  for (const std::string& p : {pa, pb}) {
    TriangleMesh m = load_mesh(p, 1.0);
    EXPECT_EQ(m.n_triangles(), s.n_triangles());
    EXPECT_EQ(m.n_vertices(), s.n_vertices());  // welded
    MeshTopology topo = build_topology(m);
    EXPECT_TRUE(topo.closed());
    EXPECT_NEAR(m.signed_volume(), s.signed_volume(), 1e-5);
    std::filesystem::remove(p);
  }
}

TEST(Io, GmshV22AndV41) {
  TriangleMesh s = icosphere(1.0, 1);
  const std::string p2 = tmp_path("v2.msh"), p4 = tmp_path("v4.msh");
  {  // v2.2 with non-contiguous node ids, a line element and a tetra-ish ignored element
    std::ofstream f(p2);
    f.precision(17);
    f << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n" << s.n_vertices() + 1 << "\n";
    f << "100 5 5 5\n";  // unused node
    for (index_t i = 0; i < s.n_vertices(); ++i) f << (i * 3 + 1) << " " << s.vertices[i].x() << " " << s.vertices[i].y() << " " << s.vertices[i].z() << "\n";
    f << "$EndNodes\n$Elements\n" << s.n_triangles() + 2 << "\n";
    f << "1 1 2 0 1 1 4\n";
    f << "2 4 2 0 1 1 4 7 10\n";
    for (index_t t = 0; t < s.n_triangles(); ++t)
      f << (t + 3) << " 2 2 0 1 " << (s.triangles[t][0] * 3 + 1) << " " << (s.triangles[t][1] * 3 + 1) << " " << (s.triangles[t][2] * 3 + 1) << "\n";
    f << "$EndElements\n";
  }
  {  // v4.1 with 2 entity blocks
    std::ofstream f(p4);
    f.precision(17);
    const index_t nv = s.n_vertices(), half = nv / 2;
    f << "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Entities\n0 0 0 1\n1 0 0 0 1 1 1 0 0\n$EndEntities\n";
    f << "$Nodes\n2 " << nv << " 1 " << nv << "\n";
    f << "2 1 0 " << half << "\n";
    for (index_t i = 0; i < half; ++i) f << i + 1 << "\n";
    for (index_t i = 0; i < half; ++i) f << s.vertices[i].x() << " " << s.vertices[i].y() << " " << s.vertices[i].z() << "\n";
    f << "2 2 0 " << nv - half << "\n";
    for (index_t i = half; i < nv; ++i) f << i + 1 << "\n";
    for (index_t i = half; i < nv; ++i) f << s.vertices[i].x() << " " << s.vertices[i].y() << " " << s.vertices[i].z() << "\n";
    f << "$EndNodes\n$Elements\n2 " << s.n_triangles() + 1 << " 1 " << s.n_triangles() + 1 << "\n";
    f << "1 1 1 1\n1 1 2\n";  // line element block
    f << "2 1 2 " << s.n_triangles() << "\n";
    for (index_t t = 0; t < s.n_triangles(); ++t)
      f << t + 2 << " " << s.triangles[t][0] + 1 << " " << s.triangles[t][1] + 1 << " " << s.triangles[t][2] + 1 << "\n";
    f << "$EndElements\n";
  }
  for (const std::string& p : {p2, p4}) {
    TriangleMesh m = load_mesh(p, 1.0);
    expect_same_geometry(s, m, 1e-14);
    std::filesystem::remove(p);
  }
}

#ifndef RKA_GEOMETRY_TEST_DATA
#define RKA_GEOMETRY_TEST_DATA "tests/data"
#endif

// Real Gmsh 4.15 output (unit sphere, OpenCASCADE, 322-ish triangles; contains line/point elements
// and an $Entities section that must be skipped) in the three supported file types.
TEST(Io, RealGmshAndStlFiles) {
  const std::string dir = RKA_GEOMETRY_TEST_DATA;
  index_t nt = -1;
  for (const char* f : {"sphere_v22.msh", "sphere_v41.msh", "sphere.stl"}) {
    TriangleMesh m = load_mesh(dir + "/" + f, 1.0);
    MeshTopology topo = build_topology(m);
    OrientationReport rep = orient_surface(m, topo);
    m.compute_geometry();
    topo = build_topology(m);
    EXPECT_TRUE(rep.consistent) << f;
    EXPECT_TRUE(topo.closed()) << f;
    EXPECT_GT(m.signed_volume(), 0.0) << f;
    EXPECT_NEAR(m.signed_volume(), 4.0 / 3.0 * PI, 0.2) << f;
    EXPECT_EQ(m.n_vertices() - topo.n_edges + m.n_triangles(), 2) << f;  // sphere topology
    if (nt < 0) nt = m.n_triangles();
    EXPECT_EQ(m.n_triangles(), nt) << f;
    EXPECT_GT(build_rwg(m, topo).size(), 0) << f;
  }
  TriangleMesh mm = load_mesh(dir + "/sphere_v22.msh", 0.001);  // scale mm -> m
  EXPECT_NEAR(mm.vertices[0].norm(), 0.001, 1e-9);
}

TEST(Prepare, LoadAndFix) {
  PreparedMesh p = load_prepared_mesh(std::string(RKA_GEOMETRY_TEST_DATA) + "/sphere_v41.msh", 2.0);
  EXPECT_TRUE(p.stats.closed);
  EXPECT_TRUE(p.stats.consistent_orientation);
  EXPECT_GT(p.stats.volume, 0.0);
  EXPECT_EQ(p.stats.n_unknowns, p.rwg.size());
  EXPECT_EQ(p.stats.n_unknowns, 3 * p.stats.n_triangles / 2);
  EXPECT_NEAR(p.stats.bbox_max.x() - p.stats.bbox_min.x(), 4.0, 0.05);
  EXPECT_GT(p.stats.edge_min, 0);
  EXPECT_LE(p.stats.edge_min, p.stats.edge_mean);
  EXPECT_LE(p.stats.edge_mean, p.stats.edge_max);
  // inverted + scrambled mesh gets repaired
  TriangleMesh m = icosphere(1.0, 2);
  for (index_t t = 0; t < m.n_triangles(); t += 2) m.flip_triangle(t);
  PreparedMesh q = prepare_mesh(std::move(m));
  EXPECT_FALSE(q.warnings.empty());
  EXPECT_GT(q.stats.volume, 0.0);
  EXPECT_TRUE(q.stats.consistent_orientation);
  EXPECT_FALSE(to_string(q.stats).empty());
}

TEST(Performance, LargeMeshTopologySeconds) {
  TriangleMesh m = geodesic_sphere(1.0, 190);  // 722,000 triangles
  auto t0 = std::chrono::steady_clock::now();
  MeshTopology topo = build_topology(m);
  auto t1 = std::chrono::steady_clock::now();
  RwgBasis rwg = build_rwg(m, topo);
  OrientationReport rep = orient_surface(m, topo);
  MeshStats st = compute_stats(m, topo);
  auto t2 = std::chrono::steady_clock::now();
  const double d1 = std::chrono::duration<double>(t1 - t0).count(), d2 = std::chrono::duration<double>(t2 - t1).count();
  std::printf("[perf] Nt=%ld unknowns=%ld topology %.2fs, rwg+orient+stats %.2fs\n", static_cast<long>(m.n_triangles()), static_cast<long>(rwg.size()), d1, d2);
  EXPECT_EQ(rwg.size(), 30 * 190 * 190);
  EXPECT_TRUE(rep.consistent);
  EXPECT_TRUE(st.closed);
  EXPECT_LT(d1 + d2, 10.0);
}

TEST(Io, ReaderPerformance) {
  TriangleMesh m = geodesic_sphere(1.0, 120);
  const std::string p = tmp_path("big.msh");
  {
    std::ofstream f(p);
    f.precision(17);
    f << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n" << m.n_vertices() << "\n";
    for (index_t i = 0; i < m.n_vertices(); ++i) f << i + 1 << " " << m.vertices[i].x() << " " << m.vertices[i].y() << " " << m.vertices[i].z() << "\n";
    f << "$EndNodes\n$Elements\n" << m.n_triangles() << "\n";
    for (index_t t = 0; t < m.n_triangles(); ++t) f << t + 1 << " 2 2 0 1 " << m.triangles[t][0] + 1 << " " << m.triangles[t][1] + 1 << " " << m.triangles[t][2] + 1 << "\n";
    f << "$EndElements\n";
  }
  auto t0 = std::chrono::steady_clock::now();
  TriangleMesh r = load_mesh(p);
  auto t1 = std::chrono::steady_clock::now();
  std::printf("[perf] read msh with %ld triangles: %.2fs\n", static_cast<long>(r.n_triangles()), std::chrono::duration<double>(t1 - t0).count());
  EXPECT_EQ(r.n_triangles(), m.n_triangles());
  EXPECT_LT(std::chrono::duration<double>(t1 - t0).count(), 5.0);
  std::filesystem::remove(p);
}
