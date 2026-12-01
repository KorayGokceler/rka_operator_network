// Unit tests of core/mlfma: translation theorem, interpolation, far-field kernel vs dense entries, matvec vs dense MoM.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

#include "rka/geometry/generators.hpp"
#include "rka/geometry/prepare.hpp"
#include "rka/mlfma/mlfma.hpp"
#include "rka/mlfma/octree.hpp"
#include "rka/mlfma/sampling.hpp"
#include "rka/mlfma/translation.hpp"
#include "rka/mom/assembler.hpp"

using namespace rka;
using namespace rka::mlfma;

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

VectorXc random_vector(index_t n, unsigned seed = 7) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  VectorXc v(n);
  for (index_t i = 0; i < n; ++i) v[i] = cplx(u(gen), u(gen));
  return v;
}

// sphere with mean edge ~ lambda/10 for k = 2 pi (lambda = 1): geodesic frequency f -> N = 30 f^2
geometry::PreparedMesh sphere_pm(int freq) {
  const double radius = 0.1 * freq / 1.0515;
  return geometry::prepare_mesh(geometry::geodesic_sphere(radius, freq));
}

double rel_err(const VectorXc& a, const VectorXc& ref) { return (a - ref).norm() / ref.norm(); }

}  // namespace

TEST(Translation, AdditionTheorem) {
  // G(D + d) = (-jk/16pi^2) sum_quad e^{-jk khat.d} T_L(khat.Dhat) for well separated D, d
  const double k = 2 * PI;
  // deterministic well separated configurations (D = centre offset, d = offset of the points inside the two boxes)
  const double Dv[6][3] = {{2.1, 0.7, -0.4}, {2.0, 0.0, 0.0}, {2.3, 1.9, 0.2}, {2.0, 2.0, 2.0}, {-2.6, 0.5, 1.1}, {0.3, -2.2, 0.9}};
  const double dv[6][3] = {{0.3, -0.2, 0.25}, {0.4, 0.4, 0.4}, {-0.3, 0.3, -0.2}, {0.2, -0.3, 0.1}, {0.1, 0.35, -0.3}, {-0.4, 0.2, 0.3}};
  for (int trial = 0; trial < 6; ++trial) {
    const double edge = 0.5 * (1 + trial);  // box edge [wavelengths]
    const double diag = std::sqrt(3.0) * edge;
    const Vec3 D = edge * Vec3(Dv[trial][0], Dv[trial][1], Dv[trial][2]);
    const Vec3 d = edge * Vec3(dv[trial][0], dv[trial][1], dv[trial][2]);  // |d| <= diag
    for (int digits : {3, 5, 8}) {
      const int L = truncation_number(k, diag, digits);
      SphereGrid g(L);
      std::vector<double> re(g.S), im(g.S);
      translation_table<double>(g, k, D, L, re.data(), im.data());
      cplx sum = 0;
      for (int i = 0; i < g.nth; ++i)
        for (int j = 0; j < g.nph; ++j) {
          const std::size_t s = static_cast<std::size_t>(i * g.nph + j);
          const double kd = g.d.kx[s] * d[0] + g.d.ky[s] * d[1] + g.d.kz[s] * d[2];
          sum += g.ring_omega(i) * std::exp(cplx(0, -k * kd)) * cplx(re[s], im[s]);
        }
      const cplx G = cplx(0, -k) / (16.0 * PI * PI) * sum;
      const cplx ref = green(k, (D + d).norm());
      const double err = std::abs(G - ref) / std::abs(ref);
      std::printf("[translation] edge=%.2f lambda digits=%d L=%d rel.err=%.2e\n", edge, digits, L, err);
      EXPECT_LT(err, digits == 3 ? 1e-3 : (digits == 5 ? 1e-5 : 1e-6));
    }
  }
}

TEST(Interpolation, BandlimitedPattern) {
  // pattern of a point source inside a child box (radius a) sampled on the child grid, interpolated to the parent grid
  const double k = 2 * PI;
  const double edge_c = 1.0, edge_p = 2.0;
  const double dc = std::sqrt(3.0) * edge_c, dp = std::sqrt(3.0) * edge_p;
  const int Lc = truncation_number(k, dc, 3), Lp = truncation_number(k, dp, 3);
  SphereGrid gc(Lc), gp(Lp);
  const Vec3 r0(0.31 * edge_c, -0.4 * edge_c, 0.45 * edge_c);
  const Vec3 a(0.3, -0.7, 0.5);
  auto fill = [&](const SphereGrid& g, std::vector<float>& slab) {
    slab.assign(4 * g.S, 0.0f);
    for (std::size_t s = 0; s < g.S; ++s) {
      const cplx e = std::exp(cplx(0, k * (g.f.kx[s] * r0[0] + g.f.ky[s] * r0[1] + g.f.kz[s] * r0[2])));
      const cplx t = (a[0] * g.f.thx[s] + a[1] * g.f.thy[s] + a[2] * g.f.thz[s]) * e;
      const cplx p = (a[0] * g.f.phx[s] + a[1] * g.f.phy[s]) * e;
      slab[s] = static_cast<float>(t.real());
      slab[g.S + s] = static_cast<float>(t.imag());
      slab[2 * g.S + s] = static_cast<float>(p.real());
      slab[3 * g.S + s] = static_cast<float>(p.imag());
    }
  };
  std::vector<float> sc, sp, ip(4 * gp.S, 0.0f);
  fill(gc, sc);
  fill(gp, sp);
  for (int order : {4, 6, 8}) {
    const InterpTables t = make_interp_tables(gc, gp, order);
    InterpScratch scr;
    std::fill(ip.begin(), ip.end(), 0.0f);
    interp_accumulate<float, float>(t, gc, gp, sc.data(), nullptr, ip.data(), scr);
    double num = 0, den = 0;
    for (std::size_t i = 0; i < ip.size(); ++i) {
      num += (ip[i] - sp[i]) * (ip[i] - sp[i]);
      den += sp[i] * sp[i];
    }
    const double err = std::sqrt(num / den);
    std::printf("[interp] Lc=%d Lp=%d order=%d rel.err=%.2e\n", Lc, Lp, order, err);
    if (order == 6) { EXPECT_LT(err, 6e-4); }
    if (order == 8) { EXPECT_LT(err, 1.5e-4); }

    // adjointness: sum_p omega_p (Interp x) y = sum_c omega_c x (Anterp y) (bilinear, no conjugation), with a phase
    std::vector<float> phase(2 * gp.S), phase_conj(2 * gp.S), x = sc, y = sp;
    for (std::size_t s = 0; s < gp.S; ++s) {
      const double arg = 0.37 * s;
      phase[s] = phase_conj[s] = static_cast<float>(std::cos(arg));
      phase[gp.S + s] = static_cast<float>(std::sin(arg));
      phase_conj[gp.S + s] = -phase[gp.S + s];
    }
    std::fill(ip.begin(), ip.end(), 0.0f);
    interp_accumulate<float, float>(t, gc, gp, x.data(), phase_conj.data(), ip.data(), scr);
    std::vector<float> ay(4 * gc.S, 0.0f);
    anterp_accumulate<float, float>(t, gc, gp, y.data(), phase.data(), ay.data(), scr);
    cplx lhs = 0, rhs = 0;
    for (int comp = 0; comp < 2; ++comp)
      for (std::size_t s = 0; s < gp.S; ++s)
        lhs += static_cast<double>(gp.f.omega[s]) * cplx(ip[(2 * comp) * gp.S + s], ip[(2 * comp + 1) * gp.S + s]) * cplx(y[(2 * comp) * gp.S + s], y[(2 * comp + 1) * gp.S + s]);
    // forward uses conj(phase) here, so that the anterpolation (which applies conj of the table it is given) uses `phase`
    for (int comp = 0; comp < 2; ++comp)
      for (std::size_t s = 0; s < gc.S; ++s)
        rhs += static_cast<double>(gc.f.omega[s]) * cplx(x[(2 * comp) * gc.S + s], x[(2 * comp + 1) * gc.S + s]) * cplx(ay[(2 * comp) * gc.S + s], ay[(2 * comp + 1) * gc.S + s]);
    EXPECT_NEAR(std::abs(lhs - rhs) / std::abs(lhs), 0.0, 5e-5);
  }
}

TEST(Octree, StructureAndLists) {
  const auto pm = sphere_pm(10);
  std::vector<Vec3> pos;
  for (index_t n = 0; n < pm.rwg.size(); ++n) pos.push_back(pm.rwg.edge_midpoint(pm.mesh, n));
  Octree t(pos, 0.25, 2);
  EXPECT_GE(t.leaf_level(), 2);
  // every unknown in exactly one leaf; ranges consistent
  std::vector<int> seen(pos.size(), 0);
  for (std::size_t b = 0; b + 1 < t.leaf_start.size(); ++b)
    for (int u = t.leaf_start[b]; u < t.leaf_start[b + 1]; ++u) {
      ++seen[static_cast<std::size_t>(t.perm[static_cast<std::size_t>(u)])];
      EXPECT_EQ(t.leaf_of[static_cast<std::size_t>(t.perm[static_cast<std::size_t>(u)])], static_cast<int>(b));
    }
  for (int s : seen) EXPECT_EQ(s, 1);
  // near + interaction lists of all levels partition the box pairs: for every unknown pair the interaction is either near
  // at the leaf or in exactly one IL of an ancestor pair -> check counts through a brute-force count on a few leaf pairs.
  const auto& Lf = t.leaf();
  const std::size_t nb = Lf.code.size();
  std::size_t checked = 0;
  for (std::size_t a = 0; a < nb && checked < 200; a += std::max<std::size_t>(1, nb / 40)) {
    for (std::size_t b = 0; b < nb; ++b) {
      int cover = 0;
      // near at leaf?
      for (int q = Lf.near_ptr[a]; q < Lf.near_ptr[a + 1]; ++q) cover += (Lf.near_idx[static_cast<std::size_t>(q)] == static_cast<int>(b));
      // IL at each level of the ancestors
      std::int32_t x = static_cast<std::int32_t>(a), y = static_cast<std::int32_t>(b);
      for (int l = t.leaf_level(); l >= 2; --l) {
        const auto& L = t.lev[static_cast<std::size_t>(l)];
        for (int e = L.il_ptr[static_cast<std::size_t>(x)]; e < L.il_ptr[static_cast<std::size_t>(x) + 1]; ++e) cover += (L.il_idx[static_cast<std::size_t>(e)] == y);
        x = L.parent[static_cast<std::size_t>(x)];
        y = L.parent[static_cast<std::size_t>(y)];
      }
      EXPECT_EQ(cover, 1) << "leaf pair " << a << "," << b;
    }
    ++checked;
  }
}

namespace {
struct MatvecResult {
  double err = 0, setup = 0, apply = 0;
  std::size_t mem = 0;
  int levels = 0;
  index_t N = 0;
};

MatvecResult matvec_vs_dense(const geometry::PreparedMesh& pm, double k, mom::Formulation f, const MlfmaOptions& opt, double alpha = 0.5, const char* tag = "") {
  MatvecResult r;
  double t0 = now();
  MlfmaOperator op(pm, k, f, alpha, opt);
  r.setup = now() - t0;
  r.N = op.size();
  const MatrixXc Z = op.assembler().assemble_dense();
  const VectorXc x = random_vector(op.size());
  VectorXc y(op.size());
  t0 = now();
  op.apply(x, y);
  r.apply = now() - t0;
  const VectorXc yref = Z * x;
  r.err = rel_err(y, yref);
  r.mem = op.memory_bytes();
  r.levels = op.levels();
  VectorXc yn, yf;
  op.apply_near(x, yn);
  op.apply_far(x, yf);
  // far part only: reference = dense matrix without the near-field structure
  {
    const auto* A = op.near_field_single();
    VectorXc zn = VectorXc::Zero(op.size());
    for (index_t i = 0; i < op.size(); ++i)
      for (Eigen::SparseMatrix<cplxf, Eigen::RowMajor>::InnerIterator it(*A, i); it; ++it) zn[i] += Z(i, it.col()) * x[it.col()];
    const VectorXc yfref = yref - zn;
    std::printf("[matvec]   far-only rel.err = %.3e (|far|/|total| = %.3f), contribution to total = %.3e\n", rel_err(yf, yfref), yfref.norm() / yref.norm(),
                (yf - yfref).norm() / yref.norm());
  }
  std::printf("[matvec] %s N=%ld form=%s digits=%d interp=%d levels=%d: rel.err=%.3e  setup=%.2fs apply=%.3fs  (near-only err %.2e)\n", tag, (long)r.N,
              mom::to_string(op.formulation()).c_str(), opt.digits, opt.interp_order, r.levels, r.err, r.setup, r.apply, rel_err(yn, yref));
  return r;
}
}  // namespace

TEST(Matvec, SphereEfie) {
  const auto pm = sphere_pm(11);
  const double k = 2 * PI;
  for (int digits : {3, 4, 5}) {
    MlfmaOptions o;
    o.digits = digits;
    const auto r = matvec_vs_dense(pm, k, mom::Formulation::EFIE, o);
    if (digits == 3) { EXPECT_LT(r.err, 1e-3); }
    if (digits == 4) { EXPECT_LT(r.err, 5e-4); }
  }
}
