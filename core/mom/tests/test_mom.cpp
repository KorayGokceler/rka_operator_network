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
  std::printf("[sphere] %-5s ka=%.1f N=%ld mono_err=%.3f dB  rmsE=%.3f dB  rmsH=%.3f dB  fill=%.2fs lu=%.2fs\n", name, ka, (long)r.N,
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
  AssemblyOptions ref;
  ref.near_outer_points = 16; ref.near_inner_points = 16; ref.near_ratio = 1e9;  // analytic extraction for ALL pairs
  for (Formulation f : {Formulation::EFIE, Formulation::MFIE}) {
    Assembler A(s.mesh, s.rwg, k, f), R(s.mesh, s.rwg, k, f, 0.5, ref);
    const MatrixXc Za = A.assemble_dense(), Zr = R.assemble_dense();
    const double rel = (Za - Zr).norm() / Zr.norm();
    std::printf("[assembler] %s default-vs-reference relative Frobenius error %.2e (N=%ld)\n", to_string(f).c_str(), (long)A.size(), rel);
    EXPECT_LT(rel, 2e-3);
  }
}

TEST(Sphere, EfieKa1) {
  auto r = run_sphere(1.0, Formulation::EFIE, 10.0);
  report("EFIE", 1.0, r);
  EXPECT_LT(r.mono_err_db, 0.5);
  EXPECT_LT(r.rms_E, 1.0);
  EXPECT_LT(r.rms_H, 1.0);
}
TEST(Sphere, CfieKa1) {
  auto r = run_sphere(1.0, Formulation::CFIE, 10.0);
  report("CFIE", 1.0, r);
  EXPECT_LT(r.mono_err_db, 0.5);
  EXPECT_LT(r.rms_E, 1.0);
  EXPECT_LT(r.rms_H, 1.0);
}
TEST(Sphere, MfieKa1) {
  auto r = run_sphere(1.0, Formulation::MFIE, 10.0);
  report("MFIE", 1.0, r);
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
}
