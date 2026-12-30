#include "rka/mlfma/mlfma.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <type_traits>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "rka/mlfma/leaf.hpp"
#include "rka/mlfma/near_field.hpp"
#include "rka/mlfma/octree.hpp"
#include "rka/mlfma/sampling.hpp"
#include "rka/mlfma/translation.hpp"
#include "rka/solver/block_vec.hpp"

namespace rka::mlfma {

namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}  // namespace

class MlfmaOperator::Impl {
public:
  struct RealBuf {
    bool dbl = false;
    std::vector<float> f;
    std::vector<double> d;
    void assign(std::size_t n, bool dbl_) {
      dbl = dbl_;
      f.clear(); f.shrink_to_fit(); d.clear(); d.shrink_to_fit();
      if (dbl) d.assign(n, 0.0); else f.assign(n, 0.0f);
    }
    template <class R>
    R* get() {
      if constexpr (std::is_same_v<R, float>) return f.data(); else return d.data();
    }
    template <class R>
    const R* get() const {
      if constexpr (std::is_same_v<R, float>) return f.data(); else return d.data();
    }
    std::size_t bytes() const { return f.capacity() * sizeof(float) + d.capacity() * sizeof(double); }
  };
  template <class F>
  static void with_real(bool dbl, F&& fn) {
    if (dbl) fn(double{}); else fn(float{});
  }
  struct Lvl {
    bool active = false;
    bool dbl = false;
    int L = 0;
    int LT = 0;   // terms of the translation function
    double noise = 0;
    SphereGrid g;
    std::size_t S = 0, slab = 0;
    std::size_t nbox = 0;
    RealBuf O, I;                // [nbox * slab]
    RealBuf T;                   // [nslots * 2S]  (re S, im S)
    InterpTables interp;         // child (level+1) -> this level
    RealBuf phase;               // [8 * 2S] shift of child octant -> this level's centre: exp(+jk khat.delta)
  };

  const geometry::PreparedMesh& pm;
  double k;
  MlfmaOptions opt;
  int nt = 1;
  std::unique_ptr<mom::Assembler> asmb;
  Octree tree;
  LeafData leaf;
  int nd = 2;
  int ltop = -1, lleaf = 0;
  double prot = 0;
  mutable std::vector<Lvl> lv;
  Eigen::SparseMatrix<cplxf, Eigen::RowMajor> nearS;
  Eigen::SparseMatrix<cplx, Eigen::RowMajor> nearD;
  bool single = true;
  std::int64_t nnz_near = 0;
  mutable std::vector<cplxf> xf;
  mutable std::vector<cplx> yfar;
  SetupTimings st;
  mutable ApplyTimings at;
  double ce = 0, ch = 0, scale = 0;

  Impl(const geometry::PreparedMesh& pm_, double k_, mom::Formulation form, double alpha, const MlfmaOptions& o, ProgressFn progress)
      : pm(pm_), k(k_), opt(o) {
    const double t0 = now();
#ifdef _OPENMP
    nt = opt.num_threads > 0 ? opt.num_threads : omp_get_max_threads();
#endif
    auto report = [&](const char* stage, double f) {
      if (progress) progress(stage, f);
    };
    mom::AssemblyOptions ao = opt.assembly;
    if (opt.num_threads > 0) ao.num_threads = opt.num_threads;
    asmb = std::make_unique<mom::Assembler>(pm.mesh, pm.rwg, k, form, alpha, ao);
    const index_t N = asmb->size();
    if (N == 0) throw std::invalid_argument("MlfmaOperator: no unknowns");
    if (opt.interp_order == 0) opt.interp_order = opt.digits <= 3 ? 10 : (opt.digits <= 5 ? 12 : 14);
    if (opt.interp_order < 2 || opt.interp_order > 16 || (opt.interp_order & 1)) throw std::invalid_argument("MlfmaOptions::interp_order must be even in [2,16]");
    const double lambda = 2.0 * PI / k;
    // the finest box must not be smaller than ~0.2 lambda: below that the translation operators break down (low frequency)
    const double leaf_edge = std::max(opt.leaf_box_wavelengths, 0.2) * lambda;
    ce = asmb->weight_efie() * phys::eta0;
    ch = asmb->weight_mfie();
    scale = k * k / (16.0 * PI * PI);
    single = opt.near_field_single;

    // ---- tree
    report("tree", 0.0);
    double t1 = now();
    {
      std::vector<Vec3> pos(static_cast<std::size_t>(N));
#pragma omp parallel for num_threads(nt) schedule(static)
      for (std::ptrdiff_t n = 0; n < static_cast<std::ptrdiff_t>(N); ++n) pos[static_cast<std::size_t>(n)] = pm.rwg.edge_midpoint(pm.mesh, n);
      tree = Octree(pos, leaf_edge, 2, nt);
    }
    st.tree = now() - t1;
    report("tree", 0.5);
    t1 = now();
    {
      const int np = opt.pattern_points > 0 ? opt.pattern_points : opt.assembly.far_points;
      build_leaf_data(pm.mesh, pm.rwg, tree, k, np, ch != 0.0, nt, leaf);
    }
    st.leaf_data = now() - t1;
    nd = sincos_halvings(leaf.max_kr);
    lleaf = tree.leaf_level();
    for (int l = 2; l <= lleaf; ++l)
      if (tree.lev[static_cast<std::size_t>(l)].n_il > 0) {
        ltop = l;
        break;
      }
    prot = std::max(0.0, leaf.max_rho - 0.5 * std::sqrt(3.0) * leaf_edge);
    report("tree", 1.0);

    // ---- near field
    t1 = now();
    report("near_field", 0.0);
    nnz_near = rka::mlfma::near_field_nnz(tree);
    auto prog_near = [&](double f) { report("near_field", f); };
    if (single) build_near_field<cplxf>(*asmb, tree, nt, nearS, prog_near);
    else build_near_field<cplx>(*asmb, tree, nt, nearD, prog_near);
    st.near_field = now() - t1;

    // ---- translation operators (levels ltop..leaf)
    t1 = now();
    report("translation", 0.0);
    lv.resize(static_cast<std::size_t>(lleaf) + 1);
    if (ltop >= 0) {
      const double dleaf_extra = 2.0 * opt.truncation_margin * prot;
      std::vector<int> Ls(static_cast<std::size_t>(lleaf) + 1, 0);
      for (int l = lleaf; l >= ltop; --l) {
        const double d = std::sqrt(3.0) * tree.lev[static_cast<std::size_t>(l)].edge + dleaf_extra;
        int L = truncation_number(k, d, opt.digits, std::max(4, opt.interp_order / 2));
        if (l < lleaf) L = std::max(L, Ls[static_cast<std::size_t>(l) + 1] + 2);
        Ls[static_cast<std::size_t>(l)] = L;
      }
      // precision per level
      for (int l = ltop; l <= lleaf; ++l) {
        Lvl& V = lv[static_cast<std::size_t>(l)];
        V.L = Ls[static_cast<std::size_t>(l)];
        const OctreeLevel& TL = tree.lev[static_cast<std::size_t>(l)];
        double kdmin = 1e300;
        for (auto id : TL.slot_vec) {
          int dx = 0, dy = 0, dz = 0;
          vec_from_id(id, dx, dy, dz);
          kdmin = std::min(kdmin, k * TL.edge * std::sqrt(static_cast<double>(dx * dx + dy * dy + dz * dz)));
        }
        if (TL.slot_vec.empty()) kdmin = k * 2.0 * TL.edge;
        V.LT = std::max(2, V.L - opt.translation_trim);
        V.noise = translation_noise_ratio(kdmin, V.LT);
        switch (opt.precision) {
          case MlfmaOptions::Precision::Single: V.dbl = false; break;
          case MlfmaOptions::Precision::Double: V.dbl = true; break;
          default: V.dbl = V.noise > opt.single_noise_threshold; break;
        }
      }
      int done_levels = 0;
      for (int l = ltop; l <= lleaf; ++l) {
        Lvl& V = lv[static_cast<std::size_t>(l)];
        V.active = true;
        V.g = SphereGrid(V.L, !V.dbl, V.dbl);
        V.S = V.g.S;
        V.slab = 4 * V.S;
        const OctreeLevel& TL = tree.lev[static_cast<std::size_t>(l)];
        V.nbox = TL.code.size();
        const std::size_t nslots = TL.slot_vec.size();
        V.T.assign(nslots * 2 * V.S, V.dbl);
        with_real(V.dbl, [&](auto tag) {
          using R = decltype(tag);
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
          for (std::ptrdiff_t s = 0; s < static_cast<std::ptrdiff_t>(nslots); ++s) {
            int dx = 0, dy = 0, dz = 0;
            vec_from_id(TL.slot_vec[static_cast<std::size_t>(s)], dx, dy, dz);
            const Vec3 D(dx * TL.edge, dy * TL.edge, dz * TL.edge);
            R* re = V.T.template get<R>() + static_cast<std::size_t>(s) * 2 * V.S;
            translation_table<R>(V.g, k, D, V.LT, re, re + V.S);
          }
        });
        ++done_levels;
        report("translation", static_cast<double>(done_levels) / (lleaf - ltop + 1));
      }
    }
    st.translation = now() - t1;

    // ---- patterns: interpolation tables, phase shifts, buffers
    t1 = now();
    report("patterns", 0.0);
    if (ltop >= 0) {
      for (int l = ltop; l <= lleaf; ++l) {
        Lvl& V = lv[static_cast<std::size_t>(l)];
        V.O.assign(V.nbox * V.slab, V.dbl);
        V.I.assign(V.nbox * V.slab, V.dbl);
        if (l < lleaf) {
          const Lvl& C = lv[static_cast<std::size_t>(l) + 1];
          V.interp = make_interp_tables(C.g, V.g, opt.interp_order, opt.interp_order);
          V.phase.assign(std::ptrdiff_t{8} * 2 * V.S, V.dbl);
          const double h = 0.5 * tree.lev[static_cast<std::size_t>(l) + 1].edge;
          with_real(V.dbl, [&](auto tag) {
            using R = decltype(tag);
            for (int oct = 0; oct < 8; ++oct) {
              const double dx = (oct & 1 ? h : -h), dy = (oct & 2 ? h : -h), dz = (oct & 4 ? h : -h);
              R* pr = V.phase.template get<R>() + static_cast<std::size_t>(oct) * 2 * V.S;
              R* pi_ = pr + V.S;
              for (int i = 0; i < V.g.nth; ++i)
                for (int j = 0; j < V.g.nph; ++j) {
                  const std::size_t sidx = static_cast<std::size_t>(i) * static_cast<std::size_t>(V.g.nph) + static_cast<std::size_t>(j);
                  const double ph = V.g.phi[static_cast<std::size_t>(j)], sth = V.g.st[static_cast<std::size_t>(i)];
                  const double arg = k * (sth * std::cos(ph) * dx + sth * std::sin(ph) * dy + V.g.ct[static_cast<std::size_t>(i)] * dz);
                  pr[sidx] = static_cast<R>(std::cos(arg));
                  pi_[sidx] = static_cast<R>(std::sin(arg));
                }
            }
          });
        }
      }
    }
    xf.assign(static_cast<std::size_t>(N), cplxf(0));
    yfar.assign(static_cast<std::size_t>(N), cplx(0));
    st.patterns = now() - t1;
    report("patterns", 1.0);
    st.total = now() - t0;
    if (opt.verbose) print_summary(std::cerr);
  }

  // ------------------------------------------------------------------ memory
  MemoryReport memory() const {
    MemoryReport m;
    if (single) m.near_field = static_cast<std::size_t>(nearS.nonZeros()) * (sizeof(cplxf) + 4) + (static_cast<std::size_t>(nearS.rows()) + 1) * 4;
    else m.near_field = static_cast<std::size_t>(nearD.nonZeros()) * (sizeof(cplx) + 4) + (static_cast<std::size_t>(nearD.rows()) + 1) * 4;
    m.leaf_geometry = leaf.bytes();
    for (const auto& V : lv) {
      m.patterns_out += V.O.bytes();
      m.patterns_in += V.I.bytes();
      m.translation += V.T.bytes();
      m.interpolation += V.interp.bytes() + V.phase.bytes() + V.g.bytes();
    }
    m.tree = tree.bytes();
    m.work = xf.capacity() * sizeof(cplxf) + yfar.capacity() * sizeof(cplx);
    return m;
  }

  void print_summary(std::ostream& os) const {
    char buf[512];
    os << "[mlfma] N=" << asmb->size() << " levels=" << tree.n_levels() << " leaf_boxes=" << tree.leaf().code.size() << " near nnz=" << nnz_near << " ("
       << static_cast<double>(nnz_near) / static_cast<double>(asmb->size()) << "/row)  protrusion=" << prot * k / (2 * PI) << " lambda\n";
    for (const auto& li : levels_info()) {
      (void)std::snprintf(buf, sizeof buf, "[mlfma]   level %2d edge %8.3f lambda  L=%3d  samples=%6zu  boxes=%8lld  IL=%10lld  vecs=%3d  %s (noise %.1e)\n", li.level,
                    li.edge * k / (2 * PI), li.L, li.samples, static_cast<long long>(li.boxes), static_cast<long long>(li.interactions), li.translation_vectors,
                    li.double_precision ? "double" : "single", li.noise_ratio);
      os << buf;
    }
    (void)std::snprintf(buf, sizeof buf, "[mlfma] setup: tree %.2fs leaf %.2fs near %.2fs translation %.2fs patterns %.2fs total %.2fs\n", st.tree, st.leaf_data,
                  st.near_field, st.translation, st.patterns, st.total);
    os << buf;
    print_memory(os);
  }
  void print_memory(std::ostream& os) const {
    const MemoryReport m = memory();
    auto mb = [](std::size_t b) { return static_cast<double>(b) / 1048576.0; };
    char buf[1024];
    const double N = static_cast<double>(asmb->size());
    (void)std::snprintf(buf, sizeof buf,
                  "[mlfma] memory [MiB]: near field %.1f | leaf geometry %.1f | patterns out %.1f | patterns in %.1f | translation %.1f | interpolation %.1f | "
                  "tree %.1f | work %.1f | TOTAL %.1f (%.0f bytes/unknown)\n",
                  mb(m.near_field), mb(m.leaf_geometry), mb(m.patterns_out), mb(m.patterns_in), mb(m.translation), mb(m.interpolation), mb(m.tree), mb(m.work),
                  mb(m.total()), static_cast<double>(m.total()) / N);
    os << buf;
  }

  std::vector<LevelInfo> levels_info() const {
    std::vector<LevelInfo> v;
    for (int l = std::max(ltop, 0); ltop >= 0 && l <= lleaf; ++l) {
      LevelInfo li;
      li.level = l;
      li.edge = tree.lev[static_cast<std::size_t>(l)].edge;
      li.L = lv[static_cast<std::size_t>(l)].L;
      li.samples = lv[static_cast<std::size_t>(l)].S;
      li.boxes = static_cast<std::int64_t>(tree.lev[static_cast<std::size_t>(l)].code.size());
      li.interactions = tree.lev[static_cast<std::size_t>(l)].n_il;
      li.translation_vectors = static_cast<int>(tree.lev[static_cast<std::size_t>(l)].slot_vec.size());
      li.double_precision = lv[static_cast<std::size_t>(l)].dbl;
      li.noise_ratio = lv[static_cast<std::size_t>(l)].noise;
      v.push_back(li);
    }
    return v;
  }

  // ------------------------------------------------------------------ apply
  void far_apply(const cplx* x) const {
    const std::size_t N = static_cast<std::size_t>(asmb->size());
    double t0 = now(), t1 = 0.0;
#pragma omp parallel for num_threads(nt) schedule(static)
    for (std::ptrdiff_t u = 0; u < static_cast<std::ptrdiff_t>(N); ++u) {
      const cplx v = x[tree.perm[static_cast<std::size_t>(u)]];
      xf[static_cast<std::size_t>(u)] = cplxf(static_cast<float>(v.real()), static_cast<float>(v.imag()));
    }
    t1 = now();
    at.permute += t1 - t0;
    if (ltop < 0) {
      std::fill(yfar.begin(), yfar.end(), cplx(0));
      return;
    }
    t0 = t1;
    // leaf aggregation
    {
      Lvl& V = lv[static_cast<std::size_t>(lleaf)];
      with_real(V.dbl, [&](auto tag) {
        using R = decltype(tag);
#pragma omp parallel num_threads(nt)
        {
          LeafScratch sc;
#pragma omp for schedule(dynamic, 4)
          for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(V.nbox); ++b)
            leaf_aggregate<R>(leaf, V.g, nd, xf.data(), tree.leaf_start[static_cast<std::size_t>(b)], tree.leaf_start[static_cast<std::size_t>(b) + 1],
                              V.O.template get<R>() + static_cast<std::size_t>(b) * V.slab, sc);
        }
      });
    }
    t1 = now();
    at.leaf_aggregate += t1 - t0;
    t0 = t1;
    // upward pass
    for (int l = lleaf - 1; l >= ltop; --l) {
      Lvl& P = lv[static_cast<std::size_t>(l)];
      const Lvl& C = lv[static_cast<std::size_t>(l) + 1];
      const OctreeLevel& TP = tree.lev[static_cast<std::size_t>(l)];
      const OctreeLevel& TC = tree.lev[static_cast<std::size_t>(l) + 1];
      with_real(C.dbl, [&](auto ctag) {
        with_real(P.dbl, [&](auto ptag) {
          using Rc = decltype(ctag);
          using Rp = decltype(ptag);
#pragma omp parallel num_threads(nt)
          {
            InterpScratch sc;
#pragma omp for schedule(dynamic, 2)
            for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(P.nbox); ++b) {
              Rp* out = P.O.template get<Rp>() + static_cast<std::size_t>(b) * P.slab;
              std::fill(out, out + P.slab, Rp(0));
              for (std::int32_t c = TP.child_ptr[static_cast<std::size_t>(b)]; c < TP.child_ptr[static_cast<std::size_t>(b) + 1]; ++c) {
                const int oct = static_cast<int>(TC.code[static_cast<std::size_t>(c)] & 7);
                interp_accumulate<Rc, Rp>(P.interp, C.g, P.g, C.O.template get<Rc>() + static_cast<std::size_t>(c) * C.slab,
                                          P.phase.template get<Rp>() + static_cast<std::size_t>(oct) * 2 * P.S, out, sc);
              }
            }
          }
        });
      });
    }
    t1 = now();
    at.upward += t1 - t0;
    // translation + downward pass
    for (int l = ltop; l <= lleaf; ++l) {
      t0 = now();
      translate(l);
      t1 = now();
      at.translate += t1 - t0;
      if (l > ltop) {
        // the parent level (l-1) has been finished: push its incoming field to the children (level l)
        Lvl& P = lv[static_cast<std::size_t>(l) - 1];
        Lvl& C = lv[static_cast<std::size_t>(l)];
        const OctreeLevel& TP = tree.lev[static_cast<std::size_t>(l) - 1];
        const OctreeLevel& TC = tree.lev[static_cast<std::size_t>(l)];
        with_real(C.dbl, [&](auto ctag) {
          with_real(P.dbl, [&](auto ptag) {
            using Rc = decltype(ctag);
            using Rp = decltype(ptag);
#pragma omp parallel num_threads(nt)
            {
              InterpScratch sc;
#pragma omp for schedule(dynamic, 2)
              for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(P.nbox); ++b)
                for (std::int32_t c = TP.child_ptr[static_cast<std::size_t>(b)]; c < TP.child_ptr[static_cast<std::size_t>(b) + 1]; ++c) {
                  const int oct = static_cast<int>(TC.code[static_cast<std::size_t>(c)] & 7);
                  anterp_accumulate<Rc, Rp>(P.interp, C.g, P.g, P.I.template get<Rp>() + static_cast<std::size_t>(b) * P.slab,
                                            P.phase.template get<Rp>() + static_cast<std::size_t>(oct) * 2 * P.S,
                                            C.I.template get<Rc>() + static_cast<std::size_t>(c) * C.slab, sc);
                }
            }
          });
        });
      }
      at.downward += now() - t1;
    }
    t0 = now();
    // leaf receive
    {
      Lvl& V = lv[static_cast<std::size_t>(lleaf)];
      with_real(V.dbl, [&](auto tag) {
        using R = decltype(tag);
#pragma omp parallel num_threads(nt)
        {
          LeafScratch sc;
#pragma omp for schedule(dynamic, 4)
          for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(V.nbox); ++b)
            leaf_receive<R>(leaf, V.g, nd, V.I.template get<R>() + static_cast<std::size_t>(b) * V.slab, tree.leaf_start[static_cast<std::size_t>(b)],
                            tree.leaf_start[static_cast<std::size_t>(b) + 1], ce, ch, scale, yfar.data(), sc);
        }
      });
    }
    at.leaf_receive += now() - t0;
  }

  // I_l = translation of O_l (assignment); the parent's contribution is added afterwards by the downward step.
  void translate(int l) const {
    Lvl& V = lv[static_cast<std::size_t>(l)];
    with_real(V.dbl, [&](auto tag) { translate_t<decltype(tag)>(l); });
  }

  template <class R>
  void translate_t(int l) const {
    Lvl& V = lv[static_cast<std::size_t>(l)];
    const OctreeLevel& TL = tree.lev[static_cast<std::size_t>(l)];
    const std::size_t S = V.S, slab = V.slab;
    constexpr std::size_t CH = 1024;
    const std::size_t nchunk = (S + CH - 1) / CH;
    const std::size_t ntask = V.nbox * nchunk;
    const R* Tbase = V.T.template get<R>();
    const R* Obase = V.O.template get<R>();
    R* Ibase = V.I.template get<R>();
#pragma omp parallel num_threads(nt)
    {
      alignas(64) R acc[4][CH];
#pragma omp for schedule(dynamic, 1)
      for (std::ptrdiff_t task = 0; task < static_cast<std::ptrdiff_t>(ntask); ++task) {
        const std::size_t b = static_cast<std::size_t>(task) / nchunk;
        const std::size_t c = static_cast<std::size_t>(task) % nchunk;
        const std::size_t s0 = c * CH;
        const int n = static_cast<int>(std::min(CH, S - s0));
        R* __restrict a0 = acc[0];
        R* __restrict a1 = acc[1];
        R* __restrict a2 = acc[2];
        R* __restrict a3 = acc[3];
        for (int s = 0; s < n; ++s) { a0[s] = 0; a1[s] = 0; a2[s] = 0; a3[s] = 0; }
        for (std::int32_t e = TL.il_ptr[b]; e < TL.il_ptr[b + 1]; ++e) {
          const std::size_t src = static_cast<std::size_t>(TL.il_idx[static_cast<std::size_t>(e)]);
          const int slot = TL.vec_slot[TL.il_vec[static_cast<std::size_t>(e)]];
          const R* __restrict Tr = Tbase + static_cast<std::size_t>(slot) * 2 * S + s0;
          const R* __restrict Ti = Tr + S;
          const R* __restrict O0 = Obase + src * slab + s0;
          const R* __restrict O1 = O0 + S;
          const R* __restrict O2 = O0 + 2 * S;
          const R* __restrict O3 = O0 + 3 * S;
#pragma omp simd
          for (int s = 0; s < n; ++s) {
            const R tr = Tr[s], ti = Ti[s];
            a0[s] += tr * O0[s] - ti * O1[s];
            a1[s] += tr * O1[s] + ti * O0[s];
            a2[s] += tr * O2[s] - ti * O3[s];
            a3[s] += tr * O3[s] + ti * O2[s];
          }
        }
        R* out = Ibase + b * slab + s0;
        for (int s = 0; s < n; ++s) {
          out[s] = a0[s];
          out[S + s] = a1[s];
          out[2 * S + s] = a2[s];
          out[3 * S + s] = a3[s];
        }
      }
    }
  }

  void near_apply(const cplx* x, cplx* y) const {
    if (single) near_field_apply<cplxf>(nearS, x, y, nt);
    else near_field_apply<cplx>(nearD, x, y, nt);
  }

  void apply(const VectorXc& x, VectorXc& y) const {
    const double t0 = now();
    at = ApplyTimings{};
    const std::size_t N = static_cast<std::size_t>(asmb->size());
    if (y.size() != static_cast<Eigen::Index>(N)) y.resize(static_cast<Eigen::Index>(N));
    double t1 = now();
    near_apply(x.data(), y.data());
    at.near = now() - t1;
    far_apply(x.data());
    t1 = now();
#pragma omp parallel for num_threads(nt) schedule(static)
    for (std::ptrdiff_t u = 0; u < static_cast<std::ptrdiff_t>(N); ++u) y[tree.perm[static_cast<std::size_t>(u)]] += yfar[static_cast<std::size_t>(u)];
    at.permute += now() - t1;
    at.total = now() - t0;
  }

  // ------------------------------------------------------------------ apply to a block vector (8 right-hand sides)
  mutable std::vector<solver::AlignedBuf> blkO, blkI;
  mutable solver::AlignedBuf blkX, blkY;

  bool has_block() const {
    if (!single) return false;
    for (const auto& V : lv)
      if (V.active && V.dbl) return false;
    return true;
  }

  void translate_block(int l) const {
    const Lvl& V = lv[static_cast<std::size_t>(l)];
    const OctreeLevel& TL = tree.lev[static_cast<std::size_t>(l)];
    const std::vector<std::int32_t>& grp = tree.lev[static_cast<std::size_t>(l) - 1].child_ptr;   // siblings share most sources
    constexpr std::size_t CH = 32, SUPER = 1024;    // samples per cache block / per task
    const std::size_t S = V.S, ngrp = grp.size() - 1, nsup = (S + SUPER - 1) / SUPER, slab = 32 * S;
    const float* T = V.T.get<float>();
    const float* O = blkO[static_cast<std::size_t>(l)].data();
    float* I = blkI[static_cast<std::size_t>(l)].data();
    using solver::v8f;
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
    for (std::ptrdiff_t task = 0; task < static_cast<std::ptrdiff_t>(ngrp * nsup); ++task) {
      const std::size_t gi = static_cast<std::size_t>(task) / nsup, c0 = static_cast<std::size_t>(task) % nsup * SUPER, c1 = std::min(S, c0 + SUPER);
      for (std::size_t s0 = c0; s0 < c1; s0 += CH) {
        const int n = static_cast<int>(std::min(CH, c1 - s0));
        for (std::int32_t b = grp[gi]; b < grp[gi + 1]; ++b) {
          v8f acc[4 * CH] = {};
          std::int32_t e = TL.il_ptr[static_cast<std::size_t>(b)];
          const std::int32_t e1 = TL.il_ptr[static_cast<std::size_t>(b) + 1];
          auto src = [&](std::int32_t q) { return reinterpret_cast<const v8f*>(O + static_cast<std::size_t>(TL.il_idx[static_cast<std::size_t>(q)]) * slab + 32 * s0); };
          auto tab = [&](std::int32_t q) { return T + static_cast<std::size_t>(TL.vec_slot[TL.il_vec[static_cast<std::size_t>(q)]]) * 2 * S + s0; };
          for (; e + 1 < e1; e += 2) {
            const v8f *x = src(e), *u = src(e + 1);
            const float *t = tab(e), *w = tab(e + 1);
            v8f* a = acc;
            for (int s = 0; s < n; ++s, a += 4, x += 4, u += 4) {
              const float tr = t[s], ti = t[S + static_cast<std::size_t>(s)], wr = w[s], wi = w[S + static_cast<std::size_t>(s)];
              a[0] += tr * x[0] - ti * x[1] + wr * u[0] - wi * u[1];
              a[1] += tr * x[1] + ti * x[0] + wr * u[1] + wi * u[0];
              a[2] += tr * x[2] - ti * x[3] + wr * u[2] - wi * u[3];
              a[3] += tr * x[3] + ti * x[2] + wr * u[3] + wi * u[2];
            }
          }
          if (e < e1) {
            const v8f* x = src(e);
            const float* t = tab(e);
            v8f* a = acc;
            for (int s = 0; s < n; ++s, a += 4, x += 4) {
              const float tr = t[s], ti = t[S + static_cast<std::size_t>(s)];
              a[0] += tr * x[0] - ti * x[1];
              a[1] += tr * x[1] + ti * x[0];
              a[2] += tr * x[2] - ti * x[3];
              a[3] += tr * x[3] + ti * x[2];
            }
          }
          std::copy(acc, acc + std::ptrdiff_t{4} * n, reinterpret_cast<v8f*>(I + static_cast<std::size_t>(b) * slab + 32 * s0));
        }
      }
    }
  }

  void apply_block(const float* x, float* y) const {
    const double t00 = now();
    at = ApplyTimings{};
    const std::size_t N = static_cast<std::size_t>(asmb->size());
    double t0 = now(), t1 = 0.0;
    auto lap = [&](double& acc) { t1 = now(); acc += t1 - t0; t0 = t1; };
    solver::detail::csr_spmm(static_cast<index_t>(N), nearS.outerIndexPtr(), nearS.innerIndexPtr(), nearS.valuePtr(), x, y);
    lap(at.near);
    if (ltop < 0) { at.total = now() - t00; return; }
    if (blkO.empty()) {
      blkO.resize(lv.size());
      blkI.resize(lv.size());
      for (int l = ltop; l <= lleaf; ++l) {
        const Lvl& V = lv[static_cast<std::size_t>(l)];
        blkO[static_cast<std::size_t>(l)].reset(V.nbox * V.S * 32);
        blkI[static_cast<std::size_t>(l)].reset(V.nbox * V.S * 32);
      }
      blkX.reset(16 * N);
      blkY.reset(16 * N);
    }
#pragma omp parallel for num_threads(nt) schedule(static)
    for (std::ptrdiff_t u = 0; u < static_cast<std::ptrdiff_t>(N); ++u)
      std::copy_n(x + 16 * static_cast<std::size_t>(tree.perm[static_cast<std::size_t>(u)]), 16, blkX.data() + 16 * u);
    lap(at.permute);
    {
      const Lvl& V = lv[static_cast<std::size_t>(lleaf)];
#pragma omp parallel num_threads(nt)
      {
        LeafScratch sc;
#pragma omp for schedule(dynamic, 4)
        for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(V.nbox); ++b)
          leaf_aggregate_block(leaf, V.g, nd, blkX.data(), tree.leaf_start[static_cast<std::size_t>(b)], tree.leaf_start[static_cast<std::size_t>(b) + 1],
                               blkO[static_cast<std::size_t>(lleaf)].data() + static_cast<std::size_t>(b) * V.S * 32, sc);
      }
    }
    lap(at.leaf_aggregate);
    for (int l = lleaf - 1; l >= ltop; --l) {
      const Lvl& P = lv[static_cast<std::size_t>(l)];
      const Lvl& C = lv[static_cast<std::size_t>(l) + 1];
      const OctreeLevel& TP = tree.lev[static_cast<std::size_t>(l)];
      const OctreeLevel& TC = tree.lev[static_cast<std::size_t>(l) + 1];
#pragma omp parallel num_threads(nt)
      {
        solver::AlignedBuf sc;
#pragma omp for schedule(dynamic, 1)
        for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(P.nbox); ++b) {
          float* out = blkO[static_cast<std::size_t>(l)].data() + static_cast<std::size_t>(b) * P.S * 32;
          std::fill(out, out + P.S * 32, 0.0f);
          for (std::int32_t c = TP.child_ptr[static_cast<std::size_t>(b)]; c < TP.child_ptr[static_cast<std::size_t>(b) + 1]; ++c)
            interp_accumulate_block(P.interp, C.g, P.g, blkO[static_cast<std::size_t>(l) + 1].data() + static_cast<std::size_t>(c) * C.S * 32,
                                    P.phase.get<float>() + static_cast<std::size_t>(TC.code[static_cast<std::size_t>(c)] & 7) * 2 * P.S, out, sc);
        }
      }
    }
    lap(at.upward);
    for (int l = ltop; l <= lleaf; ++l) {
      translate_block(l);
      lap(at.translate);
      if (l > ltop) {
        const Lvl& P = lv[static_cast<std::size_t>(l) - 1];
        const Lvl& C = lv[static_cast<std::size_t>(l)];
        const OctreeLevel& TP = tree.lev[static_cast<std::size_t>(l) - 1];
        const OctreeLevel& TC = tree.lev[static_cast<std::size_t>(l)];
#pragma omp parallel num_threads(nt)
        {
          solver::AlignedBuf sc;
#pragma omp for schedule(dynamic, 1)
          for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(P.nbox); ++b)
            for (std::int32_t c = TP.child_ptr[static_cast<std::size_t>(b)]; c < TP.child_ptr[static_cast<std::size_t>(b) + 1]; ++c)
              anterp_accumulate_block(P.interp, C.g, P.g, blkI[static_cast<std::size_t>(l) - 1].data() + static_cast<std::size_t>(b) * P.S * 32,
                                      P.phase.get<float>() + static_cast<std::size_t>(TC.code[static_cast<std::size_t>(c)] & 7) * 2 * P.S,
                                      blkI[static_cast<std::size_t>(l)].data() + static_cast<std::size_t>(c) * C.S * 32, sc);
        }
        lap(at.downward);
      }
    }
    {
      const Lvl& V = lv[static_cast<std::size_t>(lleaf)];
#pragma omp parallel num_threads(nt)
      {
        LeafScratch sc;
#pragma omp for schedule(dynamic, 4)
        for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(V.nbox); ++b)
          leaf_receive_block(leaf, V.g, nd, blkI[static_cast<std::size_t>(lleaf)].data() + static_cast<std::size_t>(b) * V.S * 32,
                             tree.leaf_start[static_cast<std::size_t>(b)], tree.leaf_start[static_cast<std::size_t>(b) + 1], ce, ch, scale, blkY.data(), sc);
      }
    }
    lap(at.leaf_receive);
#pragma omp parallel for num_threads(nt) schedule(static)
    for (std::ptrdiff_t u = 0; u < static_cast<std::ptrdiff_t>(N); ++u) {
      float* d = y + 16 * static_cast<std::size_t>(tree.perm[static_cast<std::size_t>(u)]);
      const float* s = blkY.data() + 16 * u;
#pragma omp simd
      for (int r = 0; r < 16; ++r) d[r] += s[r];
    }
    lap(at.permute);
    at.total = now() - t00;
  }

  void apply_far(const VectorXc& x, VectorXc& y) const {
    const std::size_t N = static_cast<std::size_t>(asmb->size());
    at = ApplyTimings{};
    far_apply(x.data());
    y.resize(static_cast<Eigen::Index>(N));
    for (std::size_t u = 0; u < N; ++u) y[tree.perm[u]] = yfar[u];
  }
  void apply_near(const VectorXc& x, VectorXc& y) const {
    y.resize(asmb->size());
    near_apply(x.data(), y.data());
  }
};

// ---------------------------------------------------------------------------------------------------------------------
MlfmaOperator::MlfmaOperator(const geometry::PreparedMesh& pm, double k, mom::Formulation form, double alpha, const MlfmaOptions& opt, ProgressFn progress)
    : impl_(std::make_unique<Impl>(pm, k, form, alpha, opt, std::move(progress))) {}
MlfmaOperator::~MlfmaOperator() = default;
index_t MlfmaOperator::size() const { return impl_->asmb->size(); }
void MlfmaOperator::apply(const VectorXc& x, VectorXc& y) const { impl_->apply(x, y); }
bool MlfmaOperator::has_block() const { return impl_->has_block(); }
void MlfmaOperator::apply_block(const float* x, float* y) const {
  if (!impl_->has_block()) throw std::logic_error("MlfmaOperator::apply_block: needs a single precision operator");
  impl_->apply_block(x, y);
}
const mom::Assembler& MlfmaOperator::assembler() const { return *impl_->asmb; }
mom::Formulation MlfmaOperator::formulation() const { return impl_->asmb->formulation(); }
const Eigen::SparseMatrix<cplxf, Eigen::RowMajor>* MlfmaOperator::near_field_single() const { return impl_->single ? &impl_->nearS : nullptr; }
const Eigen::SparseMatrix<cplx, Eigen::RowMajor>* MlfmaOperator::near_field_double() const { return impl_->single ? nullptr : &impl_->nearD; }
const std::vector<int>& MlfmaOperator::leaf_box_of_unknown() const { return impl_->tree.leaf_of; }
int MlfmaOperator::levels() const { return impl_->tree.n_levels(); }
std::size_t MlfmaOperator::memory_bytes() const { return impl_->memory().total(); }
double MlfmaOperator::setup_seconds() const { return impl_->st.total; }
MemoryReport MlfmaOperator::memory_report() const { return impl_->memory(); }
void MlfmaOperator::print_memory_report(std::ostream& os) const { impl_->print_memory(os); }
const SetupTimings& MlfmaOperator::setup_timings() const { return impl_->st; }
const ApplyTimings& MlfmaOperator::last_apply_timings() const { return impl_->at; }
std::vector<LevelInfo> MlfmaOperator::level_info() const { return impl_->levels_info(); }
int MlfmaOperator::leaf_level() const { return impl_->lleaf; }
std::int64_t MlfmaOperator::num_leaf_boxes() const { return static_cast<std::int64_t>(impl_->tree.leaf().code.size()); }
std::int64_t MlfmaOperator::near_field_nnz() const { return impl_->nnz_near; }
void MlfmaOperator::apply_far(const VectorXc& x, VectorXc& y) const { impl_->apply_far(x, y); }
void MlfmaOperator::apply_near(const VectorXc& x, VectorXc& y) const { impl_->apply_near(x, y); }

}  // namespace rka::mlfma
