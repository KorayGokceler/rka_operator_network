#include "rka/mom/assembler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace rka::mom {

using geometry::Tri;

std::string to_string(Formulation f) {
  switch (f) {
    case Formulation::Auto: return "AUTO";
    case Formulation::EFIE: return "EFIE";
    case Formulation::MFIE: return "MFIE";
    case Formulation::CFIE: return "CFIE";
  }
  return "?";
}

Formulation parse_formulation(const std::string& s) {
  std::string u;
  for (char c : s) u.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
  if (u == "AUTO") return Formulation::Auto;
  if (u == "EFIE") return Formulation::EFIE;
  if (u == "MFIE") return Formulation::MFIE;
  if (u == "CFIE") return Formulation::CFIE;
  throw std::invalid_argument("unknown formulation '" + s + "' (auto|EFIE|MFIE|CFIE)");
}

Assembler::Assembler(const geometry::TriangleMesh& mesh, const geometry::RwgBasis& rwg, double k, Formulation form,
                     double alpha, const AssemblyOptions& opt)
    : mesh_(mesh), rwg_(rwg), k_(k), alpha_(alpha), opt_(opt) {
  const std::size_t nt = mesh.triangles.size();
  if (mesh.area.size() != nt || mesh.normal.size() != nt || mesh.centroid.size() != nt)
    throw std::invalid_argument("Assembler: call mesh.compute_geometry() first");
  if (rwg.tri_rwg.size() != 3 * nt) throw std::invalid_argument("Assembler: RWG basis does not match mesh");
  if (!(k > 0)) throw std::invalid_argument("Assembler: k must be > 0");
  closed_ = std::all_of(rwg.tri_rwg.begin(), rwg.tri_rwg.end(), [](std::int32_t v) { return v >= 0; });
  if (form == Formulation::Auto) form = closed_ ? Formulation::CFIE : Formulation::EFIE;
  if ((form == Formulation::MFIE || form == Formulation::CFIE) && !closed_)
    throw std::invalid_argument(to_string(form) + " requires a closed (watertight, manifold) surface; use EFIE for open surfaces");
  if ((form == Formulation::MFIE || form == Formulation::CFIE) && mesh.signed_volume() < 0)
    throw std::invalid_argument("MFIE/CFIE need outward normals (negative enclosed volume): run geometry::prepare_mesh() or orient_surface()");
  if (form == Formulation::CFIE && !(alpha >= 0.0 && alpha <= 1.0)) throw std::invalid_argument("CFIE alpha must be in [0,1]");
  form_ = form;
  switch (form_) {
    case Formulation::EFIE: wE_ = 1.0; wH_ = 0.0; break;
    case Formulation::MFIE: wE_ = 0.0; wH_ = 1.0; break;
    default: wE_ = alpha_; wH_ = (1.0 - alpha_) * phys::eta0; break;
  }
  near_outer_ = &quad::triangle_rule_by_count(opt_.near_outer_points);
  sing_outer_ = opt_.singular_outer_m > 0 ? &quad::clustered_triangle_rule(opt_.singular_outer_m) : nullptr;
  vert_outer_ = &quad::triangle_rule_by_count(opt_.vertex_outer_points);
  near_inner_ = &quad::triangle_rule_by_count(opt_.near_inner_points);
  mid_ = &quad::triangle_rule_by_count(opt_.mid_points);
  far_ = &quad::triangle_rule_by_count(opt_.far_points);
  hmax_.resize(nt);
  for (std::size_t t = 0; t < nt; ++t) {
    const Tri& tr = mesh.triangles[t];
    double h = 0;
    for (int i = 0; i < 3; ++i) h = std::max(h, (mesh.vertices[tr[(i + 1) % 3]] - mesh.vertices[tr[(i + 2) % 3]]).norm());
    hmax_[t] = h;
  }
  for (std::size_t t = 0; t < nt; ++t)
    if (rwg.tri_rwg[3 * t] >= 0 || rwg.tri_rwg[3 * t + 1] >= 0 || rwg.tri_rwg[3 * t + 2] >= 0) active_.push_back(static_cast<std::int32_t>(t));
}

namespace {
inline int count_shared(const Tri& a, const Tri& b) {
  int n = 0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      if (a[static_cast<std::size_t>(i)] == b[static_cast<std::size_t>(j)]) ++n;
  return n;
}
inline cplx dotc(const Vec3& a, const cplx* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
}  // namespace

void Assembler::compute_pair(index_t t, index_t s, bool need_e, bool need_h, PairBlock* ze, PairBlock* zh) const {
  using namespace quad;
  const auto ut = static_cast<std::size_t>(t), us = static_cast<std::size_t>(s);
  const Tri& Tt = mesh_.triangles[ut];
  const Tri& Ts = mesh_.triangles[us];
  Vec3 vt[3], vs[3];
  for (int i = 0; i < 3; ++i) {
    vt[i] = mesh_.vertices[static_cast<std::size_t>(Tt[static_cast<std::size_t>(i)])];
    vs[i] = mesh_.vertices[static_cast<std::size_t>(Ts[static_cast<std::size_t>(i)])];
  }
  const double At = mesh_.area[ut], As = mesh_.area[us];
  const Vec3& ct = mesh_.centroid[ut];
  const Vec3& cs = mesh_.centroid[us];
  const Vec3& nt = mesh_.normal[ut];
  const bool same = (t == s);
  const double h = std::max(hmax_[ut], hmax_[us]);
  const double dist = (ct - cs).norm();

  // The magnetic part vanishes identically for coplanar pairs (n_t . (r - r') = 0, n_t . (r - v_j) = 0).
  if (need_h) {
    if (same) need_h = false;
    else if (std::abs(nt.dot(mesh_.normal[us])) > 1.0 - 1e-13 && std::abs(nt.dot(cs - ct)) < 1e-10 * h) need_h = false;
  }

  const int nshared = same ? 3 : count_shared(Tt, Ts);
  const bool analytic = nshared > 0 || dist < opt_.near_ratio * h;
  const TriRule* outer_p = dist < opt_.mid_ratio * h ? mid_ : far_;
  if (nshared >= 2) outer_p = sing_outer_ ? sing_outer_ : near_outer_;
  else if (nshared == 1) outer_p = vert_outer_;
  else if (analytic) outer_p = near_outer_;
  const TriRule& outer = *outer_p;
  const TriRule& inner = analytic ? *near_inner_ : outer;

  const int no = outer.size(), ni = inner.size();
  Vec3 ro[256], ri[256];
  double wo[256], wi[256];
  for (int q = 0; q < no; ++q) {
    ro[q] = quad::map_point(outer, q, vt[0], vt[1], vt[2]);
    wo[q] = outer.w[static_cast<std::size_t>(q)] * At;
  }
  for (int p = 0; p < ni; ++p) {
    ri[p] = quad::map_point(inner, p, vs[0], vs[1], vs[2]);
    wi[p] = inner.w[static_cast<std::size_t>(p)] * As;
  }

  TriangleFrame frame;
  unsigned flags = 0;
  if (analytic) {
    frame = TriangleFrame::make(vs[0], vs[1], vs[2]);
    if (need_e) flags |= kVector | kRTerm;
    if (need_h) flags |= kVector | kGradient;
  }
  const double k = k_, k2 = k_ * k_;
  const double inv4pi = 1.0 / (4.0 * PI);

  // accumulators
  cplx S = 0, M = 0, Vr[3] = {0, 0, 0}, Vs[3] = {0, 0, 0};
  cplx P0 = 0, P2 = 0, T1 = 0, P1[3] = {0, 0, 0}, QW[3] = {0, 0, 0};

  for (int q = 0; q < no; ++q) {
    const Vec3& r = ro[q];
    cplx gs = 0, gv[3] = {0, 0, 0}, W[3] = {0, 0, 0};
    if (analytic) {
      StaticIntegrals si;
      static_integrals(frame, r, flags, si);
      if (need_e) {
        gs = si.I0 * inv4pi - (k2 / (8.0 * PI)) * si.IR;
        const Vec3 iv = (r * si.I0 + si.V1) * inv4pi - (k2 / (8.0 * PI)) * (r * si.IR + si.VR);
        for (int c = 0; c < 3; ++c) gv[c] = iv[c];
      }
      if (need_h) {
        const Vec3 w0 = si.K0 * inv4pi - (k2 / (8.0 * PI)) * si.V1;
        for (int c = 0; c < 3; ++c) W[c] = w0[c];
      }
      for (int p = 0; p < ni; ++p) {
        const Vec3 dr = r - ri[p];
        const double R = dr.norm();
        if (need_e) {
          const cplx g = green_remainder(k, R) * wi[p];
          gs += g;
          for (int c = 0; c < 3; ++c) gv[c] += g * ri[p][c];
        }
        if (need_h) {
          const cplx g = gradient_green_remainder(k, R) * wi[p];
          for (int c = 0; c < 3; ++c) W[c] += g * dr[c];
        }
      }
      if (need_e)
        for (int c = 0; c < 3; ++c) gv[c] -= cs[c] * gs;  // -> int (r' - c_s) G
    } else {
      for (int p = 0; p < ni; ++p) {
        const Vec3 dr = r - ri[p];
        const double R2 = dr.squaredNorm();
        const double R = std::sqrt(R2);
        const double invR = 1.0 / R;
        const double kr = k * R;
        const double cr = std::cos(kr), sr = std::sin(kr);
        const double sc = wi[p] * inv4pi * invR;
        const cplx G(cr * sc, -sr * sc);  // w * exp(-jkR)/(4 pi R)
        if (need_e) {
          gs += G;
          for (int c = 0; c < 3; ++c) gv[c] += G * (ri[p][c] - cs[c]);
        }
        if (need_h) {
          const cplx gg = (G + cplx(0.0, kr) * G) * (invR * invR);
          for (int c = 0; c < 3; ++c) W[c] += gg * dr[c];
        }
      }
    }
    const Vec3 rho = r - ct;
    if (need_e) {
      S += wo[q] * gs;
      for (int c = 0; c < 3; ++c) {
        Vr[c] += wo[q] * rho[c] * gs;
        Vs[c] += wo[q] * gv[c];
      }
      M += wo[q] * dotc(rho, gv);
    }
    if (need_h) {
      const cplx wn = dotc(nt, W);
      P0 += wo[q] * wn;
      P2 += wo[q] * rho.squaredNorm() * wn;
      T1 += wo[q] * dotc(rho, W);
      for (int c = 0; c < 3; ++c) {
        P1[c] += wo[q] * rho[c] * wn;
        QW[c] += wo[q] * W[c];
      }
    }
  }

  double lt[3], ls[3];
  for (int i = 0; i < 3; ++i) {
    lt[i] = (vt[(i + 1) % 3] - vt[(i + 2) % 3]).norm();
    ls[i] = (vs[(i + 1) % 3] - vs[(i + 2) % 3]).norm();
  }
  if (ze) {
    const cplx pref = J * (k * phys::eta0);
    for (int i = 0; i < 3; ++i) {
      const Vec3 a = vt[i] - ct;
      for (int j = 0; j < 3; ++j) {
        const Vec3 b = vs[j] - cs;
        const cplx Iv = M - dotc(b, Vr) - dotc(a, Vs) + a.dot(b) * S;
        ze->z[i][j] = pref * (lt[i] * ls[j] / (At * As)) * (0.25 * Iv - S / k2);
      }
    }
    if (same)  // exact reciprocity of the self block (removes quadrature-order asymmetry)
      for (int i = 0; i < 3; ++i)
        for (int j = i + 1; j < 3; ++j) ze->z[i][j] = ze->z[j][i] = 0.5 * (ze->z[i][j] + ze->z[j][i]);
  }
  if (zh) {
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) zh->z[i][j] = 0;
    if (need_h) {
      for (int i = 0; i < 3; ++i) {
        const Vec3 a = vt[i] - ct;
        for (int j = 0; j < 3; ++j) {
          const Vec3 w = vs[j] - ct;
          const cplx tot = P2 - dotc(a + w, P1) + a.dot(w) * P0 + nt.dot(w) * (T1 - dotc(a, QW));
          zh->z[i][j] = -(lt[i] * ls[j] / (4.0 * At * As)) * tot;
        }
      }
    }
    if (same) {
      // identity term 1/2 <f_i, f_j> over the triangle (exact: degree-2 rule)
      const quad::TriRule& r3 = quad::triangle_rule(3);
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          double acc = 0;
          for (int q = 0; q < 3; ++q) {
            const Vec3 r = quad::map_point(r3, q, vt[0], vt[1], vt[2]);
            acc += r3.w[static_cast<std::size_t>(q)] * (r - vt[i]).dot(r - vt[j]);
          }
          zh->z[i][j] += 0.5 * At * acc * lt[i] * lt[j] / (4.0 * At * At);
        }
    }
  }
}

void Assembler::triangle_pair(index_t t, index_t s, PairBlock& out) const { pair_total(t, s, out); }

void Assembler::pair_total(index_t t, index_t s, PairBlock& out) const {
  if (form_ == Formulation::EFIE) {
    if (t <= s) {
      compute_pair(t, s, true, false, &out, nullptr);
    } else {
      PairBlock tmp;
      compute_pair(s, t, true, false, &tmp, nullptr);
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out.z[i][j] = tmp.z[j][i];
    }
    return;
  }
  const bool e = wE_ != 0.0, hh = wH_ != 0.0;
  PairBlock pe, ph;
  compute_pair(t, s, e, hh, e ? &pe : nullptr, hh ? &ph : nullptr);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) out.z[i][j] = (e ? wE_ * pe.z[i][j] : cplx(0)) + (hh ? wH_ * ph.z[i][j] : cplx(0));
}

namespace {
struct RowEntry {
  std::int32_t tri;
  std::int32_t pos;
  std::int8_t local;
  std::int8_t sign;
};
void gather(const geometry::RwgBasis& rwg, std::span<const index_t> idx, std::vector<RowEntry>& ent) {
  ent.clear();
  ent.reserve(idx.size() * 2);
  for (std::size_t p = 0; p < idx.size(); ++p) {
    const auto n = static_cast<std::size_t>(idx[p]);
    if (idx[p] < 0 || idx[p] >= rwg.size()) throw std::out_of_range("Assembler: basis index out of range");
    ent.push_back({rwg.tri_plus[n], static_cast<std::int32_t>(p), rwg.local_plus[n], +1});
    ent.push_back({rwg.tri_minus[n], static_cast<std::int32_t>(p), rwg.local_minus[n], -1});
  }
  std::sort(ent.begin(), ent.end(), [](const RowEntry& a, const RowEntry& b) { return a.tri < b.tri; });
}
}  // namespace

void Assembler::fill_block(std::span<const index_t> rows, std::span<const index_t> cols, MatrixXc& out) const {
  out.setZero(static_cast<Eigen::Index>(rows.size()), static_cast<Eigen::Index>(cols.size()));
  std::vector<RowEntry> er, ec;
  gather(rwg_, rows, er);
  gather(rwg_, cols, ec);
  PairBlock pb;
  for (std::size_t a = 0; a < er.size();) {
    std::size_t a2 = a;
    while (a2 < er.size() && er[a2].tri == er[a].tri) ++a2;
    for (std::size_t b = 0; b < ec.size();) {
      std::size_t b2 = b;
      while (b2 < ec.size() && ec[b2].tri == ec[b].tri) ++b2;
      pair_total(er[a].tri, ec[b].tri, pb);
      for (std::size_t x = a; x < a2; ++x)
        for (std::size_t y = b; y < b2; ++y)
          out(er[x].pos, ec[y].pos) += static_cast<double>(er[x].sign * ec[y].sign) * pb.z[er[x].local][ec[y].local];
      b = b2;
    }
    a = a2;
  }
}

cplx Assembler::entry(index_t m, index_t n) const {
  MatrixXc o;
  const index_t r[1] = {m}, c[1] = {n};
  fill_block(std::span<const index_t>(r, 1), std::span<const index_t>(c, 1), o);
  return o(0, 0);
}

MatrixXc Assembler::assemble_dense() const {
  MatrixXc Z;
  assemble_dense(Z);
  return Z;
}

void Assembler::assemble_dense(MatrixXc& Z) const {
  const Eigen::Index N = static_cast<Eigen::Index>(rwg_.size());
  Z.resize(N, N);
  const bool sym = (form_ == Formulation::EFIE);
  const int nthreads =
#ifdef _OPENMP
      opt_.num_threads > 0 ? opt_.num_threads : omp_get_max_threads();
#else
      1;
#endif
  const std::ptrdiff_t nact = static_cast<std::ptrdiff_t>(active_.size());

  // Y accumulates Z^T (column m of Y = row m of Z) so that writes are contiguous.
#pragma omp parallel for num_threads(nthreads) schedule(static)
  for (Eigen::Index j = 0; j < N; ++j) Z.col(j).setZero();

#ifdef _OPENMP
  std::vector<omp_lock_t> locks(4096);
  for (auto& l : locks) omp_init_lock(&l);
#endif

#pragma omp parallel num_threads(nthreads)
  {
    std::vector<cplx> buf(3 * static_cast<std::size_t>(N));
    PairBlock pb;
#pragma omp for schedule(dynamic, 4)
    for (std::ptrdiff_t ia = 0; ia < nact; ++ia) {
      const index_t t = active_[static_cast<std::size_t>(ia)];
      bool act[3];
      for (int i = 0; i < 3; ++i) {
        act[i] = rwg_.rwg_of(t, i) >= 0;
        if (act[i]) std::fill(buf.begin() + i * N, buf.begin() + (i + 1) * N, cplx(0));
      }
      const std::ptrdiff_t first = sym ? ia : 0;
      for (std::ptrdiff_t ja = first; ja < nact; ++ja) {
        const index_t s = active_[static_cast<std::size_t>(ja)];
        pair_total(t, s, pb);
        const double fac = (sym && s == t) ? 0.5 : 1.0;
        for (int j = 0; j < 3; ++j) {
          const index_t n = rwg_.rwg_of(s, j);
          if (n < 0) continue;
          const double sn = fac * rwg_.sign_in(n, s);
          for (int i = 0; i < 3; ++i)
            if (act[i]) buf[static_cast<std::size_t>(i * N + n)] += sn * pb.z[i][j];
        }
      }
      for (int i = 0; i < 3; ++i) {
        if (!act[i]) continue;
        const index_t m = rwg_.rwg_of(t, i);
        const double sm = rwg_.sign_in(m, t);
#ifdef _OPENMP
        omp_lock_t& lk = locks[static_cast<std::size_t>(m) % locks.size()];
        omp_set_lock(&lk);
#endif
        cplx* col = Z.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(N);
        const cplx* b = buf.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(N);
        for (Eigen::Index n = 0; n < N; ++n) col[n] += sm * b[n];
#ifdef _OPENMP
        omp_unset_lock(&lk);
#endif
      }
    }
  }
#ifdef _OPENMP
  for (auto& l : locks) omp_destroy_lock(&l);
#endif

  // Z currently holds Y = Z^T (non symmetric) or U^T (EFIE: Z = U + U^T = Y + Y^T).
  const Eigen::Index B = 64;
#pragma omp parallel for num_threads(nthreads) schedule(dynamic)
  for (Eigen::Index jb = 0; jb < N; jb += B) {
    for (Eigen::Index ib = 0; ib <= jb; ib += B) {
      const Eigen::Index je = std::min(jb + B, N), ie = std::min(ib + B, N);
      for (Eigen::Index j = jb; j < je; ++j)
        for (Eigen::Index i = ib; i < std::min(ie, j + 1); ++i) {
          if (i == j) {
            if (sym) Z(i, i) = 2.0 * Z(i, i);
            continue;
          }
          const cplx a = Z(i, j), b = Z(j, i);
          if (sym) {
            Z(i, j) = a + b;
            Z(j, i) = a + b;
          } else {
            Z(i, j) = b;
            Z(j, i) = a;
          }
        }
    }
  }
}

}  // namespace rka::mom
