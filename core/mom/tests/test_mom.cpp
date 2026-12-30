#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include "mie.hpp"
#include "rka/geometry/generators.hpp"
#include "rka/geometry/rwg.hpp"
#include "rka/geometry/topology.hpp"
#include "rka/mom/assembler.hpp"
#include "rka/mom/basis_quadrature.hpp"
#include "rka/mom/excitation.hpp"
#include "rka/mom/farfield.hpp"
#include "rka/mom/solver.hpp"

using namespace rka;
using namespace rka::mom;
using namespace rka::geometry;

namespace {

struct MeshSetup {
  TriangleMesh mesh;
  MeshTopology topo;
  RwgBasis rwg;
  explicit MeshSetup(TriangleMesh m) : mesh(std::move(m)) {
    mesh.compute_geometry();
    topo = build_topology(mesh);
    rwg = build_rwg(mesh, topo);
  }
};

double dB(double s) { return 10.0 * std::log10(std::max(s, 1e-300)); }

struct SphereResult {
  index_t N = 0;
  double mono_err_db = 0;       // |dB(sigma_mom) - dB(sigma_mie)| at theta_i = 0
  double rms_E = 0, rms_H = 0;  // RMS dB error of bistatic co-pol over the angles within 30 dB of the peak
  double fill_s = 0, lu_s = 0;
};

// Sphere of radius a = ka (k = 1), mesh edge ~ lambda/ppw.
SphereResult run_sphere(double ka, Formulation f, double ppw = 10.0, double alpha = 0.5, const AssemblyOptions& opt = {}) {
  const double k = 1.0, a = ka / k, lambda = 2 * PI / k;
  MeshSetup s(sphere_by_edge_length(a, lambda / ppw));
  DenseMomSolver solver(s.mesh, s.rwg, k, f, alpha, opt);
  SphereResult res;
  res.N = s.rwg.size();
  const mie::Series ms = mie::pec_sphere(ka);

  // incidence from +z, E along x (theta-pol at theta=0, phi=0)
  PlaneWave w;
  w.theta = 0; w.phi = 0; w.pol = Polarization::Theta;
  const PlaneWave ws[1] = {w};
  auto mono = solver.monostatic(ws);
  res.mono_err_db = std::abs(dB(mono[0].sigma_theta) - dB(mie::sigma_mono(ms, k)));
  res.fill_s = solver.fill_seconds();
  res.lu_s = solver.lu_seconds();

  // bistatic: E-plane phi = 0 (F_theta), H-plane phi = 90 deg (F_phi)
  const int nang = 73;
  std::vector<double> th(nang), phE(nang, 0.0), phH(nang, PI / 2);
  for (int i = 0; i < nang; ++i) th[static_cast<std::size_t>(i)] = PI * i / (nang - 1);
  auto bE = solver.bistatic(w, th, phE);
  auto bH = solver.bistatic(w, th, phH);
  std::vector<double> refE(nang), refH(nang), momE(nang), momH(nang);
  for (int i = 0; i < nang; ++i) {
    const double gamma = PI - th[static_cast<std::size_t>(i)];
    refE[static_cast<std::size_t>(i)] = mie::sigma_E(ms, k, gamma);
    refH[static_cast<std::size_t>(i)] = mie::sigma_H(ms, k, gamma);
    momE[static_cast<std::size_t>(i)] = bE[static_cast<std::size_t>(i)].sigma_theta;
    momH[static_cast<std::size_t>(i)] = bH[static_cast<std::size_t>(i)].sigma_phi;
  }
  auto rms = [&](const std::vector<double>& ref, const std::vector<double>& mom) {
    const double mx = *std::max_element(ref.begin(), ref.end());
    double acc = 0;
    int cnt = 0;
    for (int i = 0; i < nang; ++i)
      if (dB(ref[static_cast<std::size_t>(i)]) > dB(mx) - 30.0) {
        const double d = dB(mom[static_cast<std::size_t>(i)]) - dB(ref[static_cast<std::size_t>(i)]);
        acc += d * d;
        ++cnt;
      }
    return std::sqrt(acc / cnt);
  };
  res.rms_E = rms(refE, momE);
  res.rms_H = rms(refH, momH);
  return res;
}

void report(const char* name, double ka, const SphereResult& r) {
  std::printf("[sphere] %-5s ka=%.1f N=%ld mono_err=%.3f dB  rmsE=%.3f dB  rmsH=%.3f dB  fill=%.2fs lu=%.2fs\n", name, ka, static_cast<long>(r.N),
              r.mono_err_db, r.rms_E, r.rms_H, r.fill_s, r.lu_s);
}
}  // namespace

TEST(MieHelper, RayleighAndOptical) {
  const double k = 1.0;
  {
    const double ka = 0.05;
    const mie::Series s = mie::pec_sphere(ka);
    const double sig = mie::sigma_mono(s, k);
    const double ray = 9 * PI * ka * ka * std::pow(ka, 4);  // a^2 = ka^2 for k = 1
    EXPECT_NEAR(sig / ray, 1.0, 0.02);
  }
  {
    // known value: PEC sphere ka = 1 monostatic RCS / (pi a^2) ~ 3.6 (resonance region, 5.6 dB)
    const mie::Series s = mie::pec_sphere(1.0);
    const double r = mie::sigma_mono(s, k) / (PI * 1.0);
    EXPECT_GT(r, 3.0);
    EXPECT_LT(r, 4.5);
  }
  {
    // large sphere: sigma -> pi a^2 (oscillating around it)
    const mie::Series s = mie::pec_sphere(20.0);
    const double r = mie::sigma_mono(s, k) / (PI * 400.0);
    EXPECT_GT(r, 0.7);
    EXPECT_LT(r, 1.4);
  }
}

TEST(Assembler, BlockAndSymmetry) {
  MeshSetup s(icosphere(1.0, 1));
  const double k = 2.0;
  for (Formulation f : {Formulation::EFIE, Formulation::MFIE, Formulation::CFIE}) {
    Assembler A(s.mesh, s.rwg, k, f);
    const MatrixXc Z = A.assemble_dense();
    const index_t N = A.size();
    ASSERT_EQ(Z.rows(), N);
    // entry / block agree with dense
    double maxdiff = 0, maxabs = Z.cwiseAbs().maxCoeff();
    std::vector<index_t> rows = {3, 7, 0, 11, 29}, cols = {5, 2, 29, 17, 44, 3};
    MatrixXc blk;
    A.fill_block(rows, cols, blk);
    for (std::size_t i = 0; i < rows.size(); ++i)
      for (std::size_t j = 0; j < cols.size(); ++j) maxdiff = std::max(maxdiff, std::abs(blk(i, j) - Z(rows[i], cols[j])));
    EXPECT_LT(maxdiff, 1e-12 * maxabs) << to_string(f);
    EXPECT_LT(std::abs(A.entry(7, 17) - Z(7, 17)), 1e-12 * maxabs);
    if (f == Formulation::EFIE) {
      EXPECT_EQ((Z - Z.transpose()).cwiseAbs().maxCoeff(), 0.0);  // exactly symmetric
    } else {
      EXPECT_GT((Z - Z.transpose()).cwiseAbs().maxCoeff(), 1e-6 * maxabs);
    }
  }
}

TEST(Assembler, DefaultOptionsAccuracyVsReference) {
  MeshSetup s(sphere_by_edge_length(1.0, 0.628));  // k = 1: ~ lambda/10
  const double k = 1.0;
  AssemblyOptions ref;  // analytic extraction for ALL pairs with very high outer orders
  ref.singular_outer_m = 14; ref.vertex_outer_points = 256; ref.near_outer_points = 256; ref.near_inner_points = 64; ref.near_ratio = 1e9;
  for (Formulation f : {Formulation::EFIE, Formulation::MFIE}) {
    Assembler A(s.mesh, s.rwg, k, f), R(s.mesh, s.rwg, k, f, 0.5, ref);
    const MatrixXc Za = A.assemble_dense(), Zr = R.assemble_dense();
    const double rel = (Za - Zr).norm() / Zr.norm();
    std::printf("[assembler] %s default-vs-reference relative Frobenius error %.2e (N=%ld)\n", to_string(f).c_str(), rel, static_cast<long>(A.size()));
    EXPECT_LT(rel, 1e-3);
  }
}

TEST(Sphere, Convergence) {
  for (double ka : {1.0, 3.0})
    for (double ppw : {10.0, 15.0, 20.0, 30.0}) {
      if (ka == 3.0 && ppw > 20) continue;
      auto r = run_sphere(ka, Formulation::CFIE, ppw);
      std::printf("[sphere] CFIE ka=%.0f ppw=%.0f N=%ld mono=%.3f rmsE=%.3f rmsH=%.3f\n", ka, ppw, static_cast<long>(r.N), r.mono_err_db, r.rms_E, r.rms_H);
    }
}
TEST(Sphere, EfieKa1) {
  auto r = run_sphere(1.0, Formulation::EFIE, 15.0);
  report("EFIE", 1.0, r);
  EXPECT_LT(r.mono_err_db, 0.5);
  EXPECT_LT(r.rms_E, 1.0);
  EXPECT_LT(r.rms_H, 1.0);
}
TEST(Sphere, CfieKa1) {
  auto r = run_sphere(1.0, Formulation::CFIE, 15.0);
  report("CFIE", 1.0, r);
  EXPECT_LT(r.mono_err_db, 0.5);
  EXPECT_LT(r.rms_E, 1.0);
  EXPECT_LT(r.rms_H, 1.0);
}
TEST(Sphere, MfieKa1) {
  auto r = run_sphere(1.0, Formulation::MFIE, 15.0);
  report("MFIE", 1.0, r);
  EXPECT_LT(r.mono_err_db, 1.0);
  EXPECT_LT(r.rms_E, 1.5);
  EXPECT_LT(r.rms_H, 1.5);
}
TEST(Sphere, EfieKa3) {
  auto r = run_sphere(3.0, Formulation::EFIE, 10.0);
  report("EFIE", 3.0, r);
  EXPECT_LT(r.mono_err_db, 0.5);
  EXPECT_LT(r.rms_E, 1.0);
  EXPECT_LT(r.rms_H, 1.0);
}
TEST(Sphere, CfieKa3) {
  auto r = run_sphere(3.0, Formulation::CFIE, 10.0);
  report("CFIE", 3.0, r);
  EXPECT_LT(r.mono_err_db, 0.5);
  EXPECT_LT(r.rms_E, 1.0);
  EXPECT_LT(r.rms_H, 1.0);
}
TEST(Sphere, MfieKa3) {
  auto r = run_sphere(3.0, Formulation::MFIE, 10.0);
  report("MFIE", 3.0, r);
  EXPECT_LT(r.mono_err_db, 0.5);
  EXPECT_LT(r.rms_E, 1.0);
  EXPECT_LT(r.rms_H, 1.0);
}

TEST(Sphere, ReciprocityEfie) {
  MeshSetup s(sphere_by_edge_length(1.0, 2 * PI / 15.0));
  DenseMomSolver solver(s.mesh, s.rwg, 1.0, Formulation::EFIE);
  const PlaneWave a{40 * PI / 180, 20 * PI / 180, Polarization::Theta}, a_phi{40 * PI / 180, 20 * PI / 180, Polarization::Phi};
  const PlaneWave b{110 * PI / 180, 200 * PI / 180, Polarization::Theta}, b_phi{110 * PI / 180, 200 * PI / 180, Polarization::Phi};
  auto F = [&](const PlaneWave& inc, const PlaneWave& obs) {
    const double th[1] = {obs.theta}, ph[1] = {obs.phi};
    auto r = solver.bistatic(inc, th, ph);
    return obs.pol == Polarization::Theta ? r[0].F_theta : r[0].F_phi;
  };
  // transmit pol q at a, receive pol p at b  ==  transmit p at b, receive q at a
  for (auto [qa, pb] : {std::pair{a, b}, std::pair{a_phi, b}, std::pair{a, b_phi}, std::pair{a_phi, b_phi}}) {
    const cplx f1 = F(qa, pb), f2 = F(pb, qa);
    EXPECT_LT(std::abs(f1 - f2), 3e-3 * std::max(std::abs(f1), std::abs(f2)) + 1e-6) << f1 << " vs " << f2;
  }
}

TEST(Sphere, IlluminatedPoleCurrentIsPhysicalOptics) {
  MeshSetup s(sphere_by_edge_length(3.0, 2 * PI / 12.0));
  DenseMomSolver solver(s.mesh, s.rwg, 1.0, Formulation::CFIE);
  const PlaneWave w{0.0, 0.0, Polarization::Theta};
  const VectorXc x = solver.solve_plane_wave(w);
  auto Jc = currents_at_centroids(s.mesh, s.rwg, x);
  // triangle closest to the +z pole: PO says J = 2 n x H_inc = (2/eta0) x_hat (phase ~ exp(+jk z) at z = a)
  index_t best = 0;
  for (index_t t = 0; t < s.mesh.n_triangles(); ++t)
    if (s.mesh.centroid[t].z() > s.mesh.centroid[best].z()) best = t;
  const cplx jx = Jc(best, 0) * std::exp(cplx(0.0, -1.0 * s.mesh.centroid[best].z())) * phys::eta0 / 2.0;  // remove incident phase
  std::printf("[current] pole Jx*eta0/2 (phase removed) = %.3f%+.3fj\n", jx.real(), jx.imag());
  EXPECT_GT(jx.real(), 0.6);
  EXPECT_LT(jx.real(), 1.4);
  EXPECT_LT(std::abs(Jc(best, 1)), 0.25 * std::abs(Jc(best, 0)));
}

TEST(Plate, BroadsideMonostaticVsPO) {
  const double k = 2 * PI;  // lambda = 1
  MeshSetup s(plate(3.0, 3.0, 30, 30));
  DenseMomSolver solver(s.mesh, s.rwg, k, Formulation::Auto);
  EXPECT_EQ(solver.assembler().formulation(), Formulation::EFIE);
  EXPECT_FALSE(solver.assembler().closed_surface());
  const PlaneWave ws[2] = {{0.0, 0.0, Polarization::Theta}, {0.0, 0.0, Polarization::Phi}};
  auto r = solver.monostatic(ws);
  const double po = 4 * PI * std::pow(9.0, 2) / 1.0;  // 4 pi A^2 / lambda^2
  std::printf("[plate] N=%ld  sigma_theta=%.2f dBsm  sigma_phi=%.2f dBsm  PO=%.2f dBsm\n", static_cast<long>(s.rwg.size()), dB(r[0].sigma_theta),
              dB(r[1].sigma_phi), dB(po));
  EXPECT_NEAR(dB(r[0].sigma_theta), dB(po), 1.0);
  EXPECT_NEAR(dB(r[1].sigma_phi), dB(po), 1.0);
  // cross-pol is negligible at broadside
  EXPECT_LT(dB(r[0].sigma_phi), dB(po) - 40.0);
}

TEST(Formulation, AutoAndErrors) {
  MeshSetup closed(icosphere(1.0, 1)), open(plate(1.0, 1.0, 4, 4));
  EXPECT_EQ(Assembler(closed.mesh, closed.rwg, 1.0).formulation(), Formulation::CFIE);
  EXPECT_EQ(Assembler(open.mesh, open.rwg, 1.0).formulation(), Formulation::EFIE);
  EXPECT_THROW(Assembler(open.mesh, open.rwg, 1.0, Formulation::MFIE), std::invalid_argument);
  EXPECT_THROW(Assembler(open.mesh, open.rwg, 1.0, Formulation::CFIE), std::invalid_argument);
  EXPECT_EQ(parse_formulation("cfie"), Formulation::CFIE);
  EXPECT_THROW(parse_formulation("xyz"), std::invalid_argument);
  Assembler a(closed.mesh, closed.rwg, 1.0, Formulation::CFIE, 0.3);
  EXPECT_DOUBLE_EQ(a.weight_efie(), 0.3);
  EXPECT_NEAR(a.weight_mfie(), 0.7 * phys::eta0, 1e-12);
}

TEST(Excitation, RhsConsistency) {
  MeshSetup s(sphere_by_edge_length(1.0, 0.5));
  const double k = 3.0;
  for (Formulation f : {Formulation::EFIE, Formulation::MFIE, Formulation::CFIE}) {
    Assembler A(s.mesh, s.rwg, k, f, 0.4);
    const std::vector<PlaneWave> ws = {{0.3, 0.2, Polarization::Theta}, {1.9, 4.0, Polarization::Phi}, {PI, 0.0, Polarization::Theta}};
    MatrixXc V = plane_wave_rhs(A, ws);
    ASSERT_EQ(V.cols(), 3);
    for (std::size_t i = 0; i < ws.size(); ++i) {
      const VectorXc v1 = plane_wave_rhs(A, ws[i]);
      EXPECT_LT((v1 - V.col(static_cast<Eigen::Index>(i))).norm(), 1e-13 * v1.norm());
      // independent evaluation with a different rule and direct use of E(r), H(r)
      const VectorXc v2 = plane_wave_rhs(A, ws[i], 16);
      EXPECT_LT((v1 - v2).norm(), 2e-3 * v1.norm()) << to_string(f);
    }
    // direct brute-force check of a few entries with the field functions
    const PlaneWave& w = ws[1];
    const quad::TriRule& rule = quad::triangle_rule(19);
    for (index_t n : {0, 17, 55}) {
      cplx acc = 0;
      for (int side = 0; side < 2; ++side) {
        const index_t t = side == 0 ? s.rwg.tri_plus[n] : s.rwg.tri_minus[n];
        for (int q = 0; q < rule.size(); ++q) {
          const auto vv = s.mesh.tri_vertices(t);
          const Vec3 r = quad::map_point(rule, q, vv[0], vv[1], vv[2]);
          const Vec3 fn = s.rwg.f(s.mesh, n, side == 0 ? +1 : -1, r);
          const CVec3 E = w.E(k, r), H = w.H(k, r);
          const Vec3& nn = s.mesh.normal[t];  // (Eigen's cross() conjugates complex operands: do it by hand)
          const cplx nxH[3] = {nn[1] * H[2] - nn[2] * H[1], nn[2] * H[0] - nn[0] * H[2], nn[0] * H[1] - nn[1] * H[0]};
          cplx val = 0;
          if (A.weight_efie() != 0) val += A.weight_efie() * (fn[0] * E[0] + fn[1] * E[1] + fn[2] * E[2]);
          if (A.weight_mfie() != 0) val += A.weight_mfie() * (fn[0] * nxH[0] + fn[1] * nxH[1] + fn[2] * nxH[2]);
          acc += rule.w[q] * s.mesh.area[t] * val;
        }
      }
      EXPECT_LT(std::abs(acc - plane_wave_rhs(A, w)[n]), 2e-3 * std::abs(acc) + 1e-9) << to_string(f) << " n=" << n;
    }
  }
}

TEST(BasisQuadrature, FarPairsMatchAssembler) {
  MeshSetup s(sphere_by_edge_length(2.0, 0.5));
  const double k = 3.0;
  AssemblyOptions opt;
  opt.far_points = 3;
  opt.mid_ratio = 0.0;  // everything non-near uses the 3 x 3 rule
  Assembler A(s.mesh, s.rwg, k, Formulation::EFIE, 0.5, opt);
  // choose two basis functions on opposite sides of the sphere
  index_t m = 0, n = 0;
  for (index_t i = 0; i < s.rwg.size(); ++i) {
    if (s.rwg.edge_midpoint(s.mesh, i).z() > s.rwg.edge_midpoint(s.mesh, m).z()) m = i;
    if (s.rwg.edge_midpoint(s.mesh, i).z() < s.rwg.edge_midpoint(s.mesh, n).z()) n = i;
  }
  std::vector<RwgQuadPoint> qm, qn;
  basis_quadrature(s.mesh, s.rwg, m, 3, qm);
  basis_quadrature(s.mesh, s.rwg, n, 3, qn);
  ASSERT_EQ(qm.size(), 6u);
  cplx z = 0;
  for (const auto& p : qm)
    for (const auto& q : qn) {
      const double R = (p.r - q.r).norm();
      z += (p.wf.dot(q.wf) - p.wdiv * q.wdiv / (k * k)) * green(k, R);
    }
  z *= J * k * phys::eta0;
  const cplx ref = A.entry(m, n);
  EXPECT_LT(std::abs(z - ref), 1e-12 * std::abs(ref));
  // table consistent with the on-the-fly evaluation
  RwgQuadTable tb = build_rwg_quad_table(s.mesh, s.rwg, 3);
  const std::size_t off = static_cast<std::size_t>(tb.offset(m));
  for (std::size_t i = 0; i < qm.size(); ++i) {
    EXPECT_DOUBLE_EQ(tb.x[off + i], qm[i].r.x());
    EXPECT_DOUBLE_EQ(tb.fz[off + i], qm[i].wf.z());
    EXPECT_DOUBLE_EQ(tb.div[off + i], qm[i].wdiv);
  }
  // integral of div f over the support is zero, integral of f . n_edge ... (charge neutrality)
  double sdiv = 0;
  for (const auto& p : qm) sdiv += p.wdiv;
  EXPECT_NEAR(sdiv, 0.0, 1e-13);
}

TEST(Assembler, ParallelFillBlockIsThreadSafe) {
  MeshSetup s(sphere_by_edge_length(1.0, 0.4));
  Assembler A(s.mesh, s.rwg, 2.0, Formulation::CFIE);
  const MatrixXc Z = A.assemble_dense();
  const index_t N = A.size();
  const double zmax = Z.cwiseAbs().maxCoeff();
  double worst = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(max : worst)
  for (int b = 0; b < 64; ++b) {
    std::vector<index_t> rows, cols;
    for (index_t i = 0; i < 20; ++i) {
      rows.push_back((b * 37 + i * 11) % N);
      cols.push_back((b * 53 + i * 7 + 3) % N);
    }
    MatrixXc blk;
    A.fill_block(rows, cols, blk);
    for (std::size_t i = 0; i < rows.size(); ++i)
      for (std::size_t j = 0; j < cols.size(); ++j) worst = std::max(worst, std::abs(blk(i, j) - Z(rows[i], cols[j])) / zmax);
  }
  EXPECT_LT(worst, 1e-10);
}

TEST(Assembler, MfieRequiresOutwardNormals) {
  TriangleMesh m = icosphere(1.0, 1);
  for (index_t t = 0; t < m.n_triangles(); ++t) m.flip_triangle(t);
  MeshSetup s(m);
  EXPECT_THROW(Assembler(s.mesh, s.rwg, 1.0, Formulation::CFIE), std::invalid_argument);
  EXPECT_NO_THROW(Assembler(s.mesh, s.rwg, 1.0, Formulation::EFIE));
}
