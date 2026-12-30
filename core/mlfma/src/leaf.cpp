#include "rka/mlfma/leaf.hpp"

#include <algorithm>
#include <cmath>

#include "rka/mom/basis_quadrature.hpp"
#include "rka/solver/block_vec.hpp"

namespace rka::mlfma {

void build_leaf_data(const geometry::TriangleMesh& mesh, const geometry::RwgBasis& rwg, const Octree& tree, double k, int np, bool normals,
                     int num_threads, LeafData& out) {
  const std::size_t N = tree.perm.size();
  out.np = np;
  out.normals = normals;
  out.N = N;
  const std::size_t np2 = static_cast<std::size_t>(2) * np;
  out.pts.assign(N * np2 * 6, 0.0f);
  if (normals) out.nrm.assign(N * 6, 0.0f);
  const OctreeLevel& Lf = tree.leaf();
  double max_rho = 0;
  const int leaf_lev = tree.leaf_level();
#pragma omp parallel num_threads(num_threads > 0 ? num_threads : 1) reduction(max : max_rho)
  {
    std::vector<mom::RwgQuadPoint> tmp;
#pragma omp for schedule(static)
    for (std::ptrdiff_t u = 0; u < static_cast<std::ptrdiff_t>(N); ++u) {
      const index_t n = tree.perm[static_cast<std::size_t>(u)];
      const std::int32_t b = tree.leaf_of[static_cast<std::size_t>(n)];
      const Vec3 c = tree.center(leaf_lev, b);
      mom::basis_quadrature(mesh, rwg, n, np, tmp);
      float* o = out.pts.data() + static_cast<std::size_t>(u) * np2 * 6;
      for (std::size_t q = 0; q < np2; ++q) {
        const Vec3 rho = tmp[q].r - c;
        max_rho = std::max(max_rho, rho.norm());
        o[6 * q + 0] = static_cast<float>(k * rho[0]);
        o[6 * q + 1] = static_cast<float>(k * rho[1]);
        o[6 * q + 2] = static_cast<float>(k * rho[2]);
        o[6 * q + 3] = static_cast<float>(tmp[q].wf[0]);
        o[6 * q + 4] = static_cast<float>(tmp[q].wf[1]);
        o[6 * q + 5] = static_cast<float>(tmp[q].wf[2]);
      }
      if (normals) {
        const Vec3& np_ = mesh.normal[static_cast<std::size_t>(rwg.tri_plus[static_cast<std::size_t>(n)])];
        const Vec3& nm_ = mesh.normal[static_cast<std::size_t>(rwg.tri_minus[static_cast<std::size_t>(n)])];
        float* on = out.nrm.data() + static_cast<std::size_t>(u) * 6;
        for (int a = 0; a < 3; ++a) {
          on[a] = static_cast<float>(np_[a]);
          on[3 + a] = static_cast<float>(nm_[a]);
        }
      }
    }
  }
  (void)Lf;
  out.max_rho = max_rho;
  out.max_kr = k * max_rho;
}

int sincos_halvings(double max_kr) {
  int nd = 2;
  while (max_kr > 4.0 * std::ldexp(1.0, nd - 2) && nd < 8) ++nd;
  return nd;
}

namespace {

constexpr int kMaxTerms = 10;
struct SinCosCoef {
  double s[kMaxTerms], c[kMaxTerms];
  constexpr SinCosCoef() : s(), c() {
    double fs = 1.0, fc = 1.0;  // 1/(2k+1)!, 1/(2k)!
    for (int k = 0; k < kMaxTerms; ++k) {
      if (k > 0) {
        fc /= (2.0 * k - 1.0) * (2.0 * k);
        fs /= (2.0 * k) * (2.0 * k + 1.0);
      }
      const double sg = (k & 1) ? -1.0 : 1.0;
      s[k] = sg * fs;
      c[k] = sg * fc;
    }
  }
};
constexpr SinCosCoef kCoef;

// sin/cos of x by polynomial evaluation at x / 2^ND followed by ND angle doublings. |x| <= 4 * 2^(ND-2).
template <class R, int ND>
inline void sincos_poly(R x, R& s, R& c) {
  constexpr int NT = std::is_same_v<R, float> ? 6 : 10;
  const R y = x * static_cast<R>(1.0 / static_cast<double>(1 << ND));
  const R y2 = y * y;
  R sn = static_cast<R>(kCoef.s[NT - 1]);
  R cs = static_cast<R>(kCoef.c[NT - 1]);
#pragma GCC unroll 10
  for (int k = NT - 2; k >= 0; --k) {
    sn = sn * y2 + static_cast<R>(kCoef.s[k]);
    cs = cs * y2 + static_cast<R>(kCoef.c[k]);
  }
  sn *= y;
#pragma GCC unroll 8
  for (int t = 0; t < ND; ++t) {
    const R s2 = static_cast<R>(2) * sn * cs;
    const R c2 = static_cast<R>(1) - static_cast<R>(2) * sn * sn;
    sn = s2;
    cs = c2;
  }
  s = sn;
  c = cs;
}

template <class R>
std::vector<R>& scratch_a(LeafScratch& sc) {
  if constexpr (std::is_same_v<R, float>) return sc.fa; else return sc.da;
}
template <class R>
std::vector<R>& scratch_b(LeafScratch& sc) {
  if constexpr (std::is_same_v<R, float>) return sc.fb; else return sc.db;
}

template <class R, int ND>
void agg_impl(const LeafData& d, const SphereGrid& g, const std::complex<float>* x, int u0, int u1, R* slab, LeafScratch& scr) {
  const GridTab<R>& G = g.tab<R>();
  const std::size_t Sp = g.Sp, S = g.S;
  std::vector<R>& acc = scratch_a<R>(scr);
  if (acc.size() < 6 * Sp) acc.resize(6 * Sp);
  R* __restrict axr = acc.data();
  R* __restrict axi = axr + Sp;
  R* __restrict ayr = axi + Sp;
  R* __restrict ayi = ayr + Sp;
  R* __restrict azr = ayi + Sp;
  R* __restrict azi = azr + Sp;
  std::fill(acc.begin(), acc.begin() + 6 * static_cast<std::ptrdiff_t>(Sp), R(0));
  const R* __restrict kx = G.kx.data();
  const R* __restrict ky = G.ky.data();
  const R* __restrict kz = G.kz.data();
  const std::size_t np2 = static_cast<std::size_t>(2) * d.np;
  const int Spi = static_cast<int>(Sp);
  for (int u = u0; u < u1; ++u) {
    const R xr = x[u].real(), xi = x[u].imag();
    if (xr == R(0) && xi == R(0)) continue;
    const float* P = d.pts.data() + static_cast<std::size_t>(u) * np2 * 6;
    for (std::size_t q = 0; q < np2; ++q, P += 6) {
      const R r0 = P[0], r1 = P[1], r2 = P[2];
      const R jxr = xr * P[3], jxi = xi * P[3];
      const R jyr = xr * P[4], jyi = xi * P[4];
      const R jzr = xr * P[5], jzi = xi * P[5];
#pragma omp simd
      for (int s = 0; s < Spi; ++s) {
        const R arg = r0 * kx[s] + r1 * ky[s] + r2 * kz[s];
        R sn, cs;
        sincos_poly<R, ND>(arg, sn, cs);
        axr[s] += jxr * cs - jxi * sn;
        axi[s] += jxr * sn + jxi * cs;
        ayr[s] += jyr * cs - jyi * sn;
        ayi[s] += jyr * sn + jyi * cs;
        azr[s] += jzr * cs - jzi * sn;
        azi[s] += jzr * sn + jzi * cs;
      }
    }
  }
  const R* thx = G.thx.data();
  const R* thy = G.thy.data();
  const R* thz = G.thz.data();
  const R* phx = G.phx.data();
  const R* phy = G.phy.data();
  R* o0 = slab;
  R* o1 = slab + S;
  R* o2 = slab + 2 * S;
  R* o3 = slab + 3 * S;
  for (std::size_t s = 0; s < S; ++s) {
    o0[s] = axr[s] * thx[s] + ayr[s] * thy[s] + azr[s] * thz[s];
    o1[s] = axi[s] * thx[s] + ayi[s] * thy[s] + azi[s] * thz[s];
    o2[s] = axr[s] * phx[s] + ayr[s] * phy[s];
    o3[s] = axi[s] * phx[s] + ayi[s] * phy[s];
  }
}

template <class R, int ND>
void rcv_impl(const LeafData& d, const SphereGrid& g, const R* islab, int u0, int u1, double ce, double ch, double scale, std::complex<double>* yout,
              LeafScratch& scr) {
  const GridTab<R>& G = g.tab<R>();
  const std::size_t Sp = g.Sp, S = g.S;
  const int Spi = static_cast<int>(Sp);
  // scratch layout: I (6 arrays) then Y (6 arrays)
  std::vector<R>& sc = scratch_b<R>(scr);
  if (sc.size() < 12 * Sp) sc.resize(12 * Sp);
  R* __restrict I = sc.data();
  R* __restrict Ixr = I;
  R* __restrict Ixi = I + Sp;
  R* __restrict Iyr = I + 2 * Sp;
  R* __restrict Iyi = I + 3 * Sp;
  R* __restrict Izr = I + 4 * Sp;
  R* __restrict Izi = I + 5 * Sp;
  R* __restrict Y = I + 6 * Sp;
  R* __restrict Yxr = Y;
  R* __restrict Yxi = Y + Sp;
  R* __restrict Yyr = Y + 2 * Sp;
  R* __restrict Yyi = Y + 3 * Sp;
  R* __restrict Yzr = Y + 4 * Sp;
  R* __restrict Yzi = Y + 5 * Sp;
  const R* __restrict kx = G.kx.data();
  const R* __restrict ky = G.ky.data();
  const R* __restrict kz = G.kz.data();
  const R* thx = G.thx.data();
  const R* thy = G.thy.data();
  const R* thz = G.thz.data();
  const R* phx = G.phx.data();
  const R* phy = G.phy.data();
  const R* om = G.omega.data();
  const R* i0 = islab;
  const R* i1 = islab + S;
  const R* i2 = islab + 2 * S;
  const R* i3 = islab + 3 * S;
  const bool mfie = (ch != 0.0);
  const R fce = static_cast<R>(ce), fch = static_cast<R>(ch);
  // Cartesian incoming field times the quadrature weights (padding = 0). Without MFIE the weight ce is folded in directly.
  const R fold = mfie ? R(1) : fce;
  for (std::size_t s = 0; s < Sp; ++s) {
    if (s < S) {
      const R w = om[s] * fold;
      Ixr[s] = w * (i0[s] * thx[s] + i2[s] * phx[s]);
      Ixi[s] = w * (i1[s] * thx[s] + i3[s] * phx[s]);
      Iyr[s] = w * (i0[s] * thy[s] + i2[s] * phy[s]);
      Iyi[s] = w * (i1[s] * thy[s] + i3[s] * phy[s]);
      Izr[s] = w * (i0[s] * thz[s]);
      Izi[s] = w * (i1[s] * thz[s]);
    } else {
      Ixr[s] = Ixi[s] = Iyr[s] = Iyi[s] = Izr[s] = Izi[s] = R(0);
    }
  }
  const R *ay0 = Ixr, *ay1 = Ixi, *ay2 = Iyr, *ay3 = Iyi, *ay4 = Izr, *ay5 = Izi;  // Y source (EFIE: Y = I)
  const std::size_t np = static_cast<std::size_t>(d.np);
  const std::size_t np2 = 2 * np;
  for (int u = u0; u < u1; ++u) {
    const float* P = d.pts.data() + static_cast<std::size_t>(u) * np2 * 6;
    double yr = 0, yi = 0;
    for (int side = 0; side < 2; ++side) {
      const R *py0 = ay0, *py1 = ay1, *py2 = ay2, *py3 = ay3, *py4 = ay4, *py5 = ay5;
      if (mfie) {
        const float* n = d.nrm.data() + static_cast<std::size_t>(u) * 6 + 3 * static_cast<std::size_t>(side);
        const R nx = n[0], ny = n[1], nz = n[2];
#pragma omp simd
        for (int s = 0; s < Spi; ++s) {
          const R nk = nx * kx[s] + ny * ky[s] + nz * kz[s];
          const R ndr = nx * Ixr[s] + ny * Iyr[s] + nz * Izr[s];
          const R ndi = nx * Ixi[s] + ny * Iyi[s] + nz * Izi[s];
          Yxr[s] = fce * Ixr[s] - fch * (Ixr[s] * nk - kx[s] * ndr);
          Yxi[s] = fce * Ixi[s] - fch * (Ixi[s] * nk - kx[s] * ndi);
          Yyr[s] = fce * Iyr[s] - fch * (Iyr[s] * nk - ky[s] * ndr);
          Yyi[s] = fce * Iyi[s] - fch * (Iyi[s] * nk - ky[s] * ndi);
          Yzr[s] = fce * Izr[s] - fch * (Izr[s] * nk - kz[s] * ndr);
          Yzi[s] = fce * Izi[s] - fch * (Izi[s] * nk - kz[s] * ndi);
        }
        py0 = Yxr; py1 = Yxi; py2 = Yyr; py3 = Yyi; py4 = Yzr; py5 = Yzi;
      }
      for (std::size_t q = 0; q < np; ++q) {
        const float* Q = P + (static_cast<std::size_t>(side) * np + q) * 6;
        const R r0 = Q[0], r1 = Q[1], r2 = Q[2];
        const R wx = Q[3], wy = Q[4], wz = Q[5];
        R accr = 0, acci = 0;
#pragma omp simd reduction(+ : accr, acci)
        for (int s = 0; s < Spi; ++s) {
          const R arg = r0 * kx[s] + r1 * ky[s] + r2 * kz[s];
          R sn, cs;
          sincos_poly<R, ND>(arg, sn, cs);
          const R tr = wx * py0[s] + wy * py2[s] + wz * py4[s];
          const R ti = wx * py1[s] + wy * py3[s] + wz * py5[s];
          accr += tr * cs + ti * sn;
          acci += ti * cs - tr * sn;
        }
        yr += accr;
        yi += acci;
      }
    }
    yout[u] = std::complex<double>(scale * yr, scale * yi);
  }
}

using solver::v8f;
constexpr int kBatch = 4;   // basis functions whose patterns are held at once

// Pattern of one basis function, planes re/im theta, re/im phi (Sp samples each).
//   receive = false:  sum_q (wf_q . e) exp(+jk khat.rho_q),   e = theta-hat, phi-hat
//   receive = true :  omega sum_p (g_p . e) exp(-jk khat.rho_p),   g_p = (ce - ch n.khat) wf_p + ch (wf_p.khat) n
template <int ND, bool Receive>
void basis_pattern(const LeafData& d, const GridTab<float>& G, int Sp, int u, float ce, float ch, float* out) {
  float* __restrict a0 = out;
  float* __restrict a1 = out + Sp;
  float* __restrict a2 = out + std::ptrdiff_t{2} * Sp;
  float* __restrict a3 = out + std::ptrdiff_t{3} * Sp;
  const float *__restrict kx = G.kx.data(), *__restrict ky = G.ky.data(), *__restrict kz = G.kz.data();
  const float *__restrict thx = G.thx.data(), *__restrict thy = G.thy.data(), *__restrict thz = G.thz.data();
  const float *__restrict phx = G.phx.data(), *__restrict phy = G.phy.data(), *__restrict om = G.omega.data();
  std::fill(out, out + std::ptrdiff_t{4} * Sp, 0.0f);
  const int np = d.np;
  const float* P = d.pts.data() + static_cast<std::size_t>(u) * static_cast<std::size_t>(12 * np);
  const bool mfie = Receive && ch != 0.0f;
  for (int q = 0; q < 2 * np; ++q, P += 6) {
    const float r0 = P[0], r1 = P[1], r2 = P[2], wx = P[3], wy = P[4], wz = P[5];
    if (mfie) {
      const float* n = d.nrm.data() + static_cast<std::size_t>(u) * 6 + (q < np ? 0 : 3);
      const float nx = n[0], ny = n[1], nz = n[2];
#pragma omp simd
      for (int s = 0; s < Sp; ++s) {
        float sn = 0.0f, cs = 0.0f;
        sincos_poly<float, ND>(r0 * kx[s] + r1 * ky[s] + r2 * kz[s], sn, cs);
        const float A = ce - ch * (nx * kx[s] + ny * ky[s] + nz * kz[s]), B = ch * (wx * kx[s] + wy * ky[s] + wz * kz[s]);
        const float gx = A * wx + B * nx, gy = A * wy + B * ny, gz = A * wz + B * nz;
        const float gt = gx * thx[s] + gy * thy[s] + gz * thz[s], gp = gx * phx[s] + gy * phy[s];
        a0[s] += gt * cs; a1[s] -= gt * sn; a2[s] += gp * cs; a3[s] -= gp * sn;
      }
    } else {
      const float sg = Receive ? -1.0f : 1.0f, w = Receive ? ce : 1.0f;
#pragma omp simd
      for (int s = 0; s < Sp; ++s) {
        float sn = 0.0f, cs = 0.0f;
        sincos_poly<float, ND>(r0 * kx[s] + r1 * ky[s] + r2 * kz[s], sn, cs);
        const float gt = w * (wx * thx[s] + wy * thy[s] + wz * thz[s]), gp = w * (wx * phx[s] + wy * phy[s]);
        a0[s] += gt * cs; a1[s] += sg * gt * sn; a2[s] += gp * cs; a3[s] += sg * gp * sn;
      }
    }
  }
  if (Receive)
#pragma omp simd
    for (int s = 0; s < Sp; ++s) { a0[s] *= om[s]; a1[s] *= om[s]; a2[s] *= om[s]; a3[s] *= om[s]; }
}

template <int ND>
void agg_block(const LeafData& d, const SphereGrid& g, const float* x, int u0, int u1, float* slab, LeafScratch& scr) {
  const int Sp = static_cast<int>(g.Sp), S = static_cast<int>(g.S);
  if (scr.fa.size() < static_cast<std::size_t>(4) * kBatch * Sp) scr.fa.resize(static_cast<std::size_t>(4) * kBatch * Sp);
  std::fill(slab, slab + static_cast<std::size_t>(S) * 32, 0.0f);
  for (int u = u0; u < u1; u += kBatch) {
    const int nb = std::min(kBatch, u1 - u);
    for (int b = 0; b < nb; ++b) basis_pattern<ND, false>(d, g.f, Sp, u + b, 1.0f, 0.0f, scr.fa.data() + std::ptrdiff_t{4} * b * Sp);
    for (int s = 0; s < S; ++s) {
      v8f* o = reinterpret_cast<v8f*>(slab + 32 * static_cast<std::size_t>(s));
      v8f p0 = o[0], p1 = o[1], p2 = o[2], p3 = o[3], m0{}, m1{}, m2{}, m3{};
      for (int b = 0; b < nb; ++b) {
        const float* F = scr.fa.data() + std::ptrdiff_t{4} * b * Sp + s;
        const v8f* X = reinterpret_cast<const v8f*>(x + 16 * static_cast<std::size_t>(u + b));
        p0 += F[0] * X[0]; m0 += F[Sp] * X[1]; p1 += F[0] * X[1]; m1 += F[Sp] * X[0];
        p2 += F[std::ptrdiff_t{2} * Sp] * X[0]; m2 += F[std::ptrdiff_t{3} * Sp] * X[1]; p3 += F[std::ptrdiff_t{2} * Sp] * X[1]; m3 += F[std::ptrdiff_t{3} * Sp] * X[0];
      }
      o[0] = p0 - m0; o[1] = p1 + m1; o[2] = p2 - m2; o[3] = p3 + m3;
    }
  }
}

template <int ND>
void rcv_block(const LeafData& d, const SphereGrid& g, const float* islab, int u0, int u1, double ce, double ch, double scale, float* yout,
               LeafScratch& scr) {
  const int Sp = static_cast<int>(g.Sp), S = static_cast<int>(g.S);
  if (scr.fa.size() < static_cast<std::size_t>(4) * Sp) scr.fa.resize(static_cast<std::size_t>(4) * Sp);
  const float sc = static_cast<float>(scale);
  for (int u = u0; u < u1; ++u) {
    basis_pattern<ND, true>(d, g.f, Sp, u, static_cast<float>(ce), static_cast<float>(ch), scr.fa.data());
    const float* F = scr.fa.data();
    v8f r0{}, r1{}, r2{}, r3{}, i0{}, i1{}, i2{}, i3{};
    for (int s = 0; s < S; ++s, ++F) {
      const v8f* I = reinterpret_cast<const v8f*>(islab + 32 * static_cast<std::size_t>(s));
      const float a = F[0], b = F[Sp], c = F[std::ptrdiff_t{2} * Sp], e = F[std::ptrdiff_t{3} * Sp];
      r0 += a * I[0]; r1 += b * I[1]; i0 += a * I[1]; i1 += b * I[0];
      r2 += c * I[2]; r3 += e * I[3]; i2 += c * I[3]; i3 += e * I[2];
    }
    v8f* Y = reinterpret_cast<v8f*>(yout + 16 * static_cast<std::size_t>(u));
    Y[0] = sc * ((r0 + r2) - (r1 + r3));
    Y[1] = sc * ((i0 + i2) + (i1 + i3));
  }
}
}  // namespace

void leaf_aggregate_block(const LeafData& d, const SphereGrid& g, int nd, const float* x, int u0, int u1, float* slab, LeafScratch& sc) {
  switch (nd) {
    case 2: agg_block<2>(d, g, x, u0, u1, slab, sc); break;
    case 3: agg_block<3>(d, g, x, u0, u1, slab, sc); break;
    case 4: agg_block<4>(d, g, x, u0, u1, slab, sc); break;
    case 5: agg_block<5>(d, g, x, u0, u1, slab, sc); break;
    default: agg_block<6>(d, g, x, u0, u1, slab, sc); break;
  }
}

void leaf_receive_block(const LeafData& d, const SphereGrid& g, int nd, const float* islab, int u0, int u1, double ce, double ch, double scale,
                        float* yout, LeafScratch& sc) {
  switch (nd) {
    case 2: rcv_block<2>(d, g, islab, u0, u1, ce, ch, scale, yout, sc); break;
    case 3: rcv_block<3>(d, g, islab, u0, u1, ce, ch, scale, yout, sc); break;
    case 4: rcv_block<4>(d, g, islab, u0, u1, ce, ch, scale, yout, sc); break;
    case 5: rcv_block<5>(d, g, islab, u0, u1, ce, ch, scale, yout, sc); break;
    default: rcv_block<6>(d, g, islab, u0, u1, ce, ch, scale, yout, sc); break;
  }
}

template <class R>
void leaf_aggregate(const LeafData& d, const SphereGrid& g, int nd, const std::complex<float>* x, int u0, int u1, R* slab, LeafScratch& sc) {
  switch (nd) {
    case 2: agg_impl<R, 2>(d, g, x, u0, u1, slab, sc); break;
    case 3: agg_impl<R, 3>(d, g, x, u0, u1, slab, sc); break;
    case 4: agg_impl<R, 4>(d, g, x, u0, u1, slab, sc); break;
    case 5: agg_impl<R, 5>(d, g, x, u0, u1, slab, sc); break;
    default: agg_impl<R, 6>(d, g, x, u0, u1, slab, sc); break;
  }
}

template <class R>
void leaf_receive(const LeafData& d, const SphereGrid& g, int nd, const R* islab, int u0, int u1, double ce, double ch, double scale,
                  std::complex<double>* yout, LeafScratch& sc) {
  switch (nd) {
    case 2: rcv_impl<R, 2>(d, g, islab, u0, u1, ce, ch, scale, yout, sc); break;
    case 3: rcv_impl<R, 3>(d, g, islab, u0, u1, ce, ch, scale, yout, sc); break;
    case 4: rcv_impl<R, 4>(d, g, islab, u0, u1, ce, ch, scale, yout, sc); break;
    case 5: rcv_impl<R, 5>(d, g, islab, u0, u1, ce, ch, scale, yout, sc); break;
    default: rcv_impl<R, 6>(d, g, islab, u0, u1, ce, ch, scale, yout, sc); break;
  }
}

template void leaf_aggregate<float>(const LeafData&, const SphereGrid&, int, const std::complex<float>*, int, int, float*, LeafScratch&);
template void leaf_aggregate<double>(const LeafData&, const SphereGrid&, int, const std::complex<float>*, int, int, double*, LeafScratch&);
template void leaf_receive<float>(const LeafData&, const SphereGrid&, int, const float*, int, int, double, double, double, std::complex<double>*, LeafScratch&);
template void leaf_receive<double>(const LeafData&, const SphereGrid&, int, const double*, int, int, double, double, double, std::complex<double>*, LeafScratch&);

}  // namespace rka::mlfma
