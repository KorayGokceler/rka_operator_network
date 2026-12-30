#include "rka/mlfma/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "rka/quadrature/triangle_rules.hpp"

namespace rka::mlfma {

int truncation_number(double k, double d, int digits, int min_L) {
  const double kd = k * d;
  const double d0 = std::max(1, digits);
  const int L = static_cast<int>(std::ceil(kd + 1.8 * std::pow(d0, 2.0 / 3.0) * std::cbrt(kd)));
  return std::max(L, min_L);
}

namespace {
template <class R>
void fill_tab(GridTab<R>& t, const SphereGrid& g) {
  for (auto* v : {&t.kx, &t.ky, &t.kz, &t.thx, &t.thy, &t.thz, &t.phx, &t.phy, &t.omega}) v->assign(g.Sp, R(0));
  for (int i = 0; i < g.nth; ++i) {
    const double c = g.ct[static_cast<std::size_t>(i)], s = g.st[static_cast<std::size_t>(i)];
    for (int j = 0; j < g.nph; ++j) {
      const std::size_t idx = static_cast<std::size_t>(i) * static_cast<std::size_t>(g.nph) + static_cast<std::size_t>(j);
      const double cp = std::cos(g.phi[static_cast<std::size_t>(j)]), sp = std::sin(g.phi[static_cast<std::size_t>(j)]);
      t.kx[idx] = static_cast<R>(s * cp);
      t.ky[idx] = static_cast<R>(s * sp);
      t.kz[idx] = static_cast<R>(c);
      t.thx[idx] = static_cast<R>(c * cp);
      t.thy[idx] = static_cast<R>(c * sp);
      t.thz[idx] = static_cast<R>(-s);
      t.phx[idx] = static_cast<R>(-sp);
      t.phy[idx] = static_cast<R>(cp);
      t.omega[idx] = static_cast<R>(g.ring_omega(i));
    }
  }
}
}  // namespace

SphereGrid::SphereGrid(int L_, bool want_float, bool want_double) : L(L_) {
  nth = L + 1;
  nph = 2 * (L + 1);
  S = static_cast<std::size_t>(nth) * static_cast<std::size_t>(nph);
  Sp = (S + 15) / 16 * 16;
  std::vector<double> x, w;
  quad::gauss_legendre(nth, x, w);  // ascending cos(theta)
  ct.resize(static_cast<std::size_t>(nth));
  st.resize(ct.size());
  th.resize(ct.size());
  wth.resize(ct.size());
  for (int i = 0; i < nth; ++i) {  // theta ascending = cos descending
    const std::size_t src = static_cast<std::size_t>(nth - 1 - i);
    ct[static_cast<std::size_t>(i)] = x[src];
    wth[static_cast<std::size_t>(i)] = w[src];
    th[static_cast<std::size_t>(i)] = std::acos(x[src]);
    st[static_cast<std::size_t>(i)] = std::sin(th[static_cast<std::size_t>(i)]);
  }
  phi.resize(static_cast<std::size_t>(nph));
  for (int j = 0; j < nph; ++j) phi[static_cast<std::size_t>(j)] = 2.0 * PI * j / nph;
  if (want_float) fill_tab(f, *this);
  if (want_double) fill_tab(d, *this);
}

std::size_t SphereGrid::bytes() const {
  return (4 * static_cast<std::size_t>(nth) + static_cast<std::size_t>(nph)) * sizeof(double) + 9 * Sp * (f.kx.empty() ? 0 : sizeof(float)) +
         9 * Sp * (d.kx.empty() ? 0 : sizeof(double));
}

std::size_t InterpTables::bytes() const {
  return th_src.capacity() * 4 + th_flip.capacity() + th_w.capacity() * 8 + ph_start.capacity() * 4 + ph_w.capacity() * 8 + tr_ptr.capacity() * 4 +
         tr_ring.capacity() * 4 + tr_flip.capacity() + tr_w.capacity() * 8;
}

namespace {
// Lagrange weights of nodes xs[0..p) at point x.
void lagrange(const double* xs, int p, double x, double* w) {
  for (int k = 0; k < p; ++k) {
    double num = 1.0, den = 1.0;
    for (int m = 0; m < p; ++m) {
      if (m == k) continue;
      num *= (x - xs[m]);
      den *= (xs[k] - xs[m]);
    }
    w[k] = num / den;
  }
}
}  // namespace

InterpTables make_interp_tables(const SphereGrid& child, const SphereGrid& parent, int p, int pp) {
  if (pp <= 0) pp = p;
  if (p < 2 || (p & 1) || pp < 2 || (pp & 1)) throw std::invalid_argument("make_interp_tables: stencil size must be even and >= 2");
  if (p > 64 || pp > 64) throw std::invalid_argument("make_interp_tables: stencil too large");
  InterpTables t;
  t.p = p;
  t.pp = pp;
  t.nthc = child.nth;
  t.mc = child.nph;
  t.nthp = parent.nth;
  t.mp = parent.nph;
  const int nc = child.nth;
  if (nc < p / 2 + 1) throw std::invalid_argument("make_interp_tables: child grid too small for the stencil");
  const std::size_t P = static_cast<std::size_t>(p);
  t.th_src.resize(static_cast<std::size_t>(t.nthp) * P);
  t.th_flip.resize(t.th_src.size());
  t.th_w.resize(t.th_src.size());
  // extended child theta nodes: e < 0 -> -theta[-1-e] (flip, ring -1-e); e >= nc -> 2pi - theta[2nc-1-e] (flip, ring 2nc-1-e)
  auto ext_theta = [&](int e, int& ring, bool& flip) {
    if (e < 0) {
      ring = -1 - e;
      flip = true;
      return -child.th[static_cast<std::size_t>(ring)];
    }
    if (e >= nc) {
      ring = 2 * nc - 1 - e;
      flip = true;
      return 2.0 * PI - child.th[static_cast<std::size_t>(ring)];
    }
    ring = e;
    flip = false;
    return child.th[static_cast<std::size_t>(e)];
  };
  std::vector<double> xs(P), wv(P);
  for (int i = 0; i < t.nthp; ++i) {
    const double x = parent.th[static_cast<std::size_t>(i)];
    const int lo = static_cast<int>(std::upper_bound(child.th.begin(), child.th.end(), x) - child.th.begin()) - 1;  // largest node <= x
    const int start = lo - p / 2 + 1;
    int rings[64];
    bool flips[64];
    for (int k = 0; k < p; ++k) xs[static_cast<std::size_t>(k)] = ext_theta(start + k, rings[k], flips[k]);
    lagrange(xs.data(), p, x, wv.data());
    for (int k = 0; k < p; ++k) {
      const std::size_t idx = static_cast<std::size_t>(i) * P + static_cast<std::size_t>(k);
      t.th_src[idx] = rings[k];
      t.th_flip[idx] = flips[k] ? 1 : 0;
      t.th_w[idx] = flips[k] ? -wv[static_cast<std::size_t>(k)] : wv[static_cast<std::size_t>(k)];
    }
  }
  // transposed lists
  t.tr_ptr.assign(static_cast<std::size_t>(nc) + 1, 0);
  for (std::size_t e = 0; e < t.th_src.size(); ++e) ++t.tr_ptr[static_cast<std::size_t>(t.th_src[e]) + 1];
  for (int r = 0; r < nc; ++r) t.tr_ptr[static_cast<std::size_t>(r) + 1] += t.tr_ptr[static_cast<std::size_t>(r)];
  t.tr_ring.resize(t.th_src.size());
  t.tr_flip.resize(t.th_src.size());
  t.tr_w.resize(t.th_src.size());
  {
    std::vector<std::int32_t> fill(t.tr_ptr.begin(), t.tr_ptr.end() - 1);
    for (int i = 0; i < t.nthp; ++i)
      for (int k = 0; k < p; ++k) {
        const std::size_t e = static_cast<std::size_t>(i) * P + static_cast<std::size_t>(k);
        const std::size_t pos = static_cast<std::size_t>(fill[static_cast<std::size_t>(t.th_src[e])]++);
        t.tr_ring[pos] = i;
        t.tr_flip[pos] = t.th_flip[e];
        t.tr_w[pos] = t.th_w[e];
      }
  }
  // phi: parent column jp at u = jp * mc / mp (child index units)
  const int mc = t.mc, mp = t.mp;
  t.ph_start.resize(static_cast<std::size_t>(mp));
  const std::size_t PP = static_cast<std::size_t>(pp);
  t.ph_w.resize(PP * static_cast<std::size_t>(mp));
  std::vector<double> nodes(PP), wvp(PP);
  for (int k = 0; k < pp; ++k) nodes[static_cast<std::size_t>(k)] = k - (pp / 2 - 1);
  for (int jp = 0; jp < mp; ++jp) {
    const double u = static_cast<double>(jp) * mc / mp;
    const int i0 = static_cast<int>(std::floor(u + 1e-12));
    const double frac = u - i0;
    // extended row: ext[q] = row[(q - pad) mod mc], pad = pp/2 - 1, so the stencil (nodes i0-pad .. i0+pp/2) starts at ext index i0
    t.ph_start[static_cast<std::size_t>(jp)] = i0;
    lagrange(nodes.data(), pp, frac, wvp.data());
    for (int k = 0; k < pp; ++k) t.ph_w[static_cast<std::size_t>(k) * static_cast<std::size_t>(mp) + static_cast<std::size_t>(jp)] = wvp[static_cast<std::size_t>(k)];
  }
  return t;
}

namespace {
template <class R>
inline void ensure(std::vector<R>& v, std::size_t n) {
  if (v.size() < n) v.resize(n);
}
template <class Rc, class Rp>
using Arith = std::conditional_t<std::is_same_v<Rc, double> || std::is_same_v<Rp, double>, double, float>;
template <class Ra>
ScratchBuf<Ra>& scratch_of(InterpScratch& s) {
  if constexpr (std::is_same_v<Ra, float>) return s.sf; else return s.sd;
}
}  // namespace

template <class Rc, class Rp>
void interp_accumulate(const InterpTables& t, const SphereGrid& c, const SphereGrid& pg, const Rc* child, const Rp* phase, Rp* parent, InterpScratch& isc) {
  using Ra = Arith<Rc, Rp>;
  ScratchBuf<Ra>& sc = scratch_of<Ra>(isc);
  const int p = t.p, pp = t.pp, Mc = t.mc, Mp = t.mp, nthp = t.nthp;
  const int pad = pp / 2 - 1;
  const int half = Mc / 2;
  ensure(sc.a, static_cast<std::size_t>(Mc) + static_cast<std::size_t>(pp) + static_cast<std::size_t>(8));
  ensure(sc.b, static_cast<std::size_t>(Mc) + static_cast<std::size_t>(pp) + static_cast<std::size_t>(8));
  ensure(sc.c, 2 * static_cast<std::size_t>(Mp + 8));
  Ra* __restrict er = sc.a.data();
  Ra* __restrict ei = sc.b.data();
  Ra* __restrict ar = sc.c.data();
  Ra* __restrict ai = sc.c.data() + (Mp + 8);
  for (int comp = 0; comp < 2; ++comp) {
    const Rc* cre = child + static_cast<std::size_t>(comp * 2) * c.S;
    const Rc* cim = child + static_cast<std::size_t>(comp * 2 + 1) * c.S;
    Rp* pre = parent + static_cast<std::size_t>(comp * 2) * pg.S;
    Rp* pim = parent + static_cast<std::size_t>(comp * 2 + 1) * pg.S;
    for (int i = 0; i < nthp; ++i) {
      Ra* rr = er + pad;
      Ra* ri = ei + pad;
      for (int j = 0; j < Mc; ++j) { rr[j] = 0; ri[j] = 0; }
      for (int k = 0; k < p; ++k) {
        const std::size_t e = static_cast<std::size_t>(i) * static_cast<std::size_t>(p) + static_cast<std::size_t>(k);
        const Ra w = static_cast<Ra>(t.th_w[e]);
        const std::size_t r = static_cast<std::size_t>(t.th_src[e]) * static_cast<std::size_t>(Mc);
        const Rc* sr = cre + r;
        const Rc* si = cim + r;
        if (!t.th_flip[e]) {
#pragma omp simd
          for (int j = 0; j < Mc; ++j) { rr[j] += w * static_cast<Ra>(sr[j]); ri[j] += w * static_cast<Ra>(si[j]); }
        } else {
          const int n1 = Mc - half;
#pragma omp simd
          for (int j = 0; j < n1; ++j) { rr[j] += w * static_cast<Ra>(sr[j + half]); ri[j] += w * static_cast<Ra>(si[j + half]); }
#pragma omp simd
          for (int j = n1; j < Mc; ++j) { rr[j] += w * static_cast<Ra>(sr[j - n1]); ri[j] += w * static_cast<Ra>(si[j - n1]); }
        }
      }
      // periodic extension: ext[q] = row[(q - pad) mod Mc]
      for (int q = 0; q < pad; ++q) { er[q] = rr[Mc - pad + q]; ei[q] = ri[Mc - pad + q]; }
      for (int q = pad + Mc; q < Mc + pp; ++q) { er[q] = rr[q - pad - Mc]; ei[q] = ri[q - pad - Mc]; }
      for (int jp = 0; jp < Mp; ++jp) { ar[jp] = 0; ai[jp] = 0; }
      for (int k = 0; k < pp; ++k) {
        const double* w = t.ph_w.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(Mp);
        const std::int32_t* st = t.ph_start.data();
#pragma omp simd
        for (int jp = 0; jp < Mp; ++jp) {
          const Ra wk = static_cast<Ra>(w[jp]);
          ar[jp] += wk * er[st[jp] + k];
          ai[jp] += wk * ei[st[jp] + k];
        }
      }
      const std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(Mp);
      if (phase) {
        const Rp* phr = phase + base;
        const Rp* phi_ = phase + pg.S + base;
#pragma omp simd
        for (int jp = 0; jp < Mp; ++jp) {
          const Ra a = ar[jp], b = ai[jp], cr = static_cast<Ra>(phr[jp]), ci = static_cast<Ra>(phi_[jp]);
          pre[base + static_cast<std::size_t>(jp)] += static_cast<Rp>(a * cr - b * ci);
          pim[base + static_cast<std::size_t>(jp)] += static_cast<Rp>(a * ci + b * cr);
        }
      } else {
#pragma omp simd
        for (int jp = 0; jp < Mp; ++jp) {
          pre[base + static_cast<std::size_t>(jp)] += static_cast<Rp>(ar[jp]);
          pim[base + static_cast<std::size_t>(jp)] += static_cast<Rp>(ai[jp]);
        }
      }
    }
  }
}

template <class Rc, class Rp>
void anterp_accumulate(const InterpTables& t, const SphereGrid& c, const SphereGrid& pg, const Rp* parent, const Rp* phase, Rc* child, InterpScratch& isc) {
  using Ra = Arith<Rc, Rp>;
  ScratchBuf<Ra>& sc = scratch_of<Ra>(isc);
  const int pp = t.pp, Mc = t.mc, Mp = t.mp, nthp = t.nthp, nthc = t.nthc;
  const int pad = pp / 2 - 1;
  const int half = Mc / 2;
  const std::size_t tmpn = static_cast<std::size_t>(nthp) * static_cast<std::size_t>(Mc);
  ensure(sc.a, 2 * tmpn);
  ensure(sc.b, static_cast<std::size_t>(Mc + pp + 8) * 2);
  ensure(sc.c, static_cast<std::size_t>(Mp + 8) * 2);
  Ra* tmpr = sc.a.data();
  Ra* tmpi = sc.a.data() + tmpn;
  Ra* er = sc.b.data();
  Ra* ei = sc.b.data() + (Mc + pp + 8);
  Ra* zr = sc.c.data();
  Ra* zi = sc.c.data() + (Mp + 8);
  for (int comp = 0; comp < 2; ++comp) {
    const Rp* pre = parent + static_cast<std::size_t>(comp * 2) * pg.S;
    const Rp* pim = parent + static_cast<std::size_t>(comp * 2 + 1) * pg.S;
    for (int i = 0; i < nthp; ++i) {
      const std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(Mp);
      const Ra om = static_cast<Ra>(pg.ring_omega(i));
      if (phase) {
        const Rp* phr = phase + base;
        const Rp* phi_ = phase + pg.S + base;
#pragma omp simd
        for (int jp = 0; jp < Mp; ++jp) {
          const Ra a = static_cast<Ra>(pre[base + static_cast<std::size_t>(jp)]), b = static_cast<Ra>(pim[base + static_cast<std::size_t>(jp)]);
          const Ra cr = static_cast<Ra>(phr[jp]), ci = static_cast<Ra>(phi_[jp]);
          zr[jp] = om * (a * cr + b * ci);
          zi[jp] = om * (b * cr - a * ci);
        }
      } else {
#pragma omp simd
        for (int jp = 0; jp < Mp; ++jp) {
          zr[jp] = om * static_cast<Ra>(pre[base + static_cast<std::size_t>(jp)]);
          zi[jp] = om * static_cast<Ra>(pim[base + static_cast<std::size_t>(jp)]);
        }
      }
      for (int q = 0; q < Mc + pp; ++q) { er[q] = 0; ei[q] = 0; }
      for (int jp = 0; jp < Mp; ++jp) {
        const int s0 = t.ph_start[static_cast<std::size_t>(jp)];
        const Ra a = zr[jp], b = zi[jp];
        for (int k = 0; k < pp; ++k) {
          const Ra w = static_cast<Ra>(t.ph_w[static_cast<std::size_t>(k) * static_cast<std::size_t>(Mp) + static_cast<std::size_t>(jp)]);
          er[s0 + k] += w * a;
          ei[s0 + k] += w * b;
        }
      }
      // fold the periodic extension back: column (q - pad) mod Mc
      Ra* row_r = tmpr + static_cast<std::size_t>(i) * static_cast<std::size_t>(Mc);
      Ra* row_i = tmpi + static_cast<std::size_t>(i) * static_cast<std::size_t>(Mc);
      for (int j = 0; j < Mc; ++j) { row_r[j] = er[j + pad]; row_i[j] = ei[j + pad]; }
      for (int q = 0; q < pad; ++q) { row_r[Mc - pad + q] += er[q]; row_i[Mc - pad + q] += ei[q]; }
      for (int q = pad + Mc; q < Mc + pp; ++q) { row_r[q - pad - Mc] += er[q]; row_i[q - pad - Mc] += ei[q]; }
    }
    Rc* cre = child + static_cast<std::size_t>(comp * 2) * c.S;
    Rc* cim = child + static_cast<std::size_t>(comp * 2 + 1) * c.S;
    for (int r = 0; r < nthc; ++r) {
      const double inv = 1.0 / c.ring_omega(r);
      Rc* dr = cre + static_cast<std::size_t>(r) * static_cast<std::size_t>(Mc);
      Rc* di = cim + static_cast<std::size_t>(r) * static_cast<std::size_t>(Mc);
      // accumulate the ring in Ra, then add to the (possibly lower precision) destination
      Ra* accr = er;
      Ra* acci = ei;
      for (int j = 0; j < Mc; ++j) { accr[j] = 0; acci[j] = 0; }
      for (std::int32_t e = t.tr_ptr[static_cast<std::size_t>(r)]; e < t.tr_ptr[static_cast<std::size_t>(r) + 1]; ++e) {
        const Ra w = static_cast<Ra>(t.tr_w[static_cast<std::size_t>(e)] * inv);
        const Ra* sr = tmpr + static_cast<std::size_t>(t.tr_ring[static_cast<std::size_t>(e)]) * static_cast<std::size_t>(Mc);
        const Ra* si = tmpi + static_cast<std::size_t>(t.tr_ring[static_cast<std::size_t>(e)]) * static_cast<std::size_t>(Mc);
        if (!t.tr_flip[static_cast<std::size_t>(e)]) {
#pragma omp simd
          for (int j = 0; j < Mc; ++j) { accr[j] += w * sr[j]; acci[j] += w * si[j]; }
        } else {
          const int n1 = Mc - half;
#pragma omp simd
          for (int j = 0; j < n1; ++j) { accr[j] += w * sr[j + half]; acci[j] += w * si[j + half]; }
#pragma omp simd
          for (int j = n1; j < Mc; ++j) { accr[j] += w * sr[j - n1]; acci[j] += w * si[j - n1]; }
        }
      }
#pragma omp simd
      for (int j = 0; j < Mc; ++j) { dr[j] += static_cast<Rc>(accr[j]); di[j] += static_cast<Rc>(acci[j]); }
    }
  }
}

namespace {
using solver::v8f;
inline const v8f* smp(const float* s, int row, int mc, int j) { return reinterpret_cast<const v8f*>(s + 32 * (static_cast<std::size_t>(row) * static_cast<std::size_t>(mc) + static_cast<std::size_t>(j))); }
inline v8f* smp(float* s, int row, int mc, int j) { return reinterpret_cast<v8f*>(s + 32 * (static_cast<std::size_t>(row) * static_cast<std::size_t>(mc) + static_cast<std::size_t>(j))); }
// dst[0..4n) += w src[0..4n) (n samples)
inline void add_samples(v8f* __restrict dst, const v8f* __restrict src, float w, int n) {
  for (int q = 0; q < 4 * n; ++q) dst[q] += w * src[q];
}
}  // namespace

void interp_accumulate_block(const InterpTables& t, const SphereGrid&, const SphereGrid&, const float* child, const float* phase, float* parent,
                             solver::AlignedBuf& sc) {
  const int p = t.p, pp = t.pp, Mc = t.mc, Mp = t.mp, half = Mc / 2, pad = pp / 2 - 1;
  const std::size_t need = 32 * static_cast<std::size_t>(Mc + pp + 8);
  if (sc.size() < need) sc.reset(need);
  float* ext = sc.data();
  const std::size_t Sp = static_cast<std::size_t>(t.nthp) * static_cast<std::size_t>(Mp);
  for (int i = 0; i < t.nthp; ++i) {
    v8f* row = smp(ext, 0, 0, pad);
    std::fill(ext + std::ptrdiff_t{32} * pad, ext + std::ptrdiff_t{32} * (pad + Mc), 0.0f);
    for (int k = 0; k < p; ++k) {
      const std::size_t e = static_cast<std::size_t>(i) * p + static_cast<std::size_t>(k);
      const float w = static_cast<float>(t.th_w[e]);
      const int r = t.th_src[e];
      if (!t.th_flip[e]) add_samples(row, smp(child, r, Mc, 0), w, Mc);
      else {
        add_samples(row, smp(child, r, Mc, half), w, Mc - half);
        add_samples(row + std::ptrdiff_t{4} * (Mc - half), smp(child, r, Mc, 0), w, half);
      }
    }
    std::copy(ext + std::ptrdiff_t{32} * Mc, ext + std::ptrdiff_t{32} * (Mc + pad), ext);                                       // periodic extension
    std::copy(ext + std::ptrdiff_t{32} * pad, ext + std::ptrdiff_t{32} * pp, ext + std::ptrdiff_t{32} * (pad + Mc));
    for (int j = 0; j < Mp; ++j) {
      const v8f* E = smp(ext, 0, 0, t.ph_start[static_cast<std::size_t>(j)]);
      const double* w = t.ph_w.data() + j;
      v8f a0{}, a1{}, a2{}, a3{}, b0{}, b1{}, b2{}, b3{};
      for (int k = 0; k < pp; k += 2) {
        const float w0 = static_cast<float>(w[static_cast<std::size_t>(k) * static_cast<std::size_t>(Mp)]), w1 = static_cast<float>(w[static_cast<std::size_t>(k + 1) * static_cast<std::size_t>(Mp)]);
        const v8f* X = E + std::ptrdiff_t{4} * k;
        a0 += w0 * X[0]; a1 += w0 * X[1]; a2 += w0 * X[2]; a3 += w0 * X[3];
        b0 += w1 * X[4]; b1 += w1 * X[5]; b2 += w1 * X[6]; b3 += w1 * X[7];
      }
      a0 += b0; a1 += b1; a2 += b2; a3 += b3;
      const std::size_t q = static_cast<std::size_t>(i) * static_cast<std::size_t>(Mp) + static_cast<std::size_t>(j);
      const float c = phase[q], s = phase[Sp + q];
      v8f* P = reinterpret_cast<v8f*>(parent + 32 * q);
      P[0] += c * a0 - s * a1;
      P[1] += s * a0 + c * a1;
      P[2] += c * a2 - s * a3;
      P[3] += s * a2 + c * a3;
    }
  }
}

void anterp_accumulate_block(const InterpTables& t, const SphereGrid& cg, const SphereGrid& pg, const float* parent, const float* phase, float* child,
                             solver::AlignedBuf& sc) {
  const int pp = t.pp, Mc = t.mc, Mp = t.mp, half = Mc / 2, pad = pp / 2 - 1;
  const std::size_t next = 32 * static_cast<std::size_t>(Mc + pp + 8), need = next + 32 * static_cast<std::size_t>(t.nthp) * static_cast<std::size_t>(Mc);
  if (sc.size() < need) sc.reset(need);
  float *ext = sc.data(), *tmp = ext + next;
  const std::size_t Sp = static_cast<std::size_t>(t.nthp) * static_cast<std::size_t>(Mp);
  for (int i = 0; i < t.nthp; ++i) {
    const float om = static_cast<float>(pg.ring_omega(i));
    std::fill(ext, ext + std::ptrdiff_t{32} * (Mc + pp), 0.0f);
    for (int j = 0; j < Mp; ++j) {
      const std::size_t q = static_cast<std::size_t>(i) * static_cast<std::size_t>(Mp) + static_cast<std::size_t>(j);
      const float c = om * phase[q], s = om * phase[Sp + q];
      const v8f* P = reinterpret_cast<const v8f*>(parent + 32 * q);
      const v8f z0 = c * P[0] + s * P[1], z1 = c * P[1] - s * P[0], z2 = c * P[2] + s * P[3], z3 = c * P[3] - s * P[2];
      v8f* E = smp(ext, 0, 0, t.ph_start[static_cast<std::size_t>(j)]);
      const double* w = t.ph_w.data() + j;
      for (int k = 0; k < pp; ++k, E += 4) {
        const float wk = static_cast<float>(w[static_cast<std::size_t>(k) * static_cast<std::size_t>(Mp)]);
        E[0] += wk * z0; E[1] += wk * z1; E[2] += wk * z2; E[3] += wk * z3;
      }
    }
    v8f* row = smp(tmp, i, Mc, 0);                       // fold the periodic extension: column (q - pad) mod Mc
    std::copy(ext + std::ptrdiff_t{32} * pad, ext + std::ptrdiff_t{32} * (pad + Mc), reinterpret_cast<float*>(row));
    add_samples(row + std::ptrdiff_t{4} * (Mc - pad), smp(ext, 0, 0, 0), 1.0f, pad);
    add_samples(row, smp(ext, 0, 0, pad + Mc), 1.0f, pp - pad);
  }
  for (int r = 0; r < t.nthc; ++r) {
    const double inv = 1.0 / cg.ring_omega(r);
    v8f* dst = smp(child, r, Mc, 0);
    for (std::int32_t e = t.tr_ptr[static_cast<std::size_t>(r)]; e < t.tr_ptr[static_cast<std::size_t>(r) + 1]; ++e) {
      const float w = static_cast<float>(t.tr_w[static_cast<std::size_t>(e)] * inv);
      const int ring = t.tr_ring[static_cast<std::size_t>(e)];
      if (!t.tr_flip[static_cast<std::size_t>(e)]) add_samples(dst, smp(tmp, ring, Mc, 0), w, Mc);
      else {
        add_samples(dst, smp(tmp, ring, Mc, half), w, Mc - half);
        add_samples(dst + std::ptrdiff_t{4} * (Mc - half), smp(tmp, ring, Mc, 0), w, half);
      }
    }
  }
}

#define RKA_INST(Rc, Rp)                                                                                                                         \
  template void interp_accumulate<Rc, Rp>(const InterpTables&, const SphereGrid&, const SphereGrid&, const Rc*, const Rp*, Rp*, InterpScratch&); \
  template void anterp_accumulate<Rc, Rp>(const InterpTables&, const SphereGrid&, const SphereGrid&, const Rp*, const Rp*, Rc*, InterpScratch&);
RKA_INST(float, float)
RKA_INST(float, double)
RKA_INST(double, float)
RKA_INST(double, double)
#undef RKA_INST

}  // namespace rka::mlfma
