#include "rka/mlfma/octree.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace rka::mlfma {

namespace {
inline std::uint64_t spread3(std::uint64_t x) {
  x &= 0x1fffffULL;
  x = (x | x << 32) & 0x1f00000000ffffULL;
  x = (x | x << 16) & 0x1f0000ff0000ffULL;
  x = (x | x << 8) & 0x100f00f00f00f00fULL;
  x = (x | x << 4) & 0x10c30c30c30c30c3ULL;
  x = (x | x << 2) & 0x1249249249249249ULL;
  return x;
}
inline std::uint64_t compact3(std::uint64_t x) {
  x &= 0x1249249249249249ULL;
  x = (x ^ (x >> 2)) & 0x10c30c30c30c30c3ULL;
  x = (x ^ (x >> 4)) & 0x100f00f00f00f00fULL;
  x = (x ^ (x >> 8)) & 0x1f0000ff0000ffULL;
  x = (x ^ (x >> 16)) & 0x1f00000000ffffULL;
  x = (x ^ (x >> 32)) & 0x1fffffULL;
  return x;
}
inline std::uint64_t morton(std::uint64_t x, std::uint64_t y, std::uint64_t z) { return spread3(x) | (spread3(y) << 1) | (spread3(z) << 2); }
}  // namespace

std::size_t OctreeLevel::bytes() const {
  return code.capacity() * 8 + ijk.capacity() * 12 + parent.capacity() * 4 + child_ptr.capacity() * 4 + near_ptr.capacity() * 4 +
         near_idx.capacity() * 4 + il_ptr.capacity() * 4 + il_idx.capacity() * 4 + il_vec.capacity() * 2 + slot_vec.capacity() * 2;
}

std::size_t Octree::bytes() const {
  std::size_t b = perm.capacity() * 4 + leaf_start.capacity() * 4 + leaf_of.capacity() * 4;
  for (const auto& l : lev) b += l.bytes();
  return b;
}

Octree::Octree(const std::vector<Vec3>& pts, double leaf_edge_, int min_leaf_level, int num_threads) {
  const std::size_t N = pts.size();
  if (N == 0) throw std::invalid_argument("Octree: no points");
  leaf_edge = leaf_edge_;
#ifdef _OPENMP
  const int nt = num_threads > 0 ? num_threads : omp_get_max_threads();
#else
  const int nt = 1;
  (void)num_threads;
#endif
  Vec3 lo = pts[0], hi = pts[0];
  for (const auto& p : pts) {
    lo = lo.cwiseMin(p);
    hi = hi.cwiseMax(p);
  }
  const double extent = (hi - lo).maxCoeff();
  int m = std::max(1, min_leaf_level);
  while (leaf_edge * std::ldexp(1.0, m) < extent * (1.0 + 1e-9) && m < 21) ++m;
  root_edge = leaf_edge * std::ldexp(1.0, m);
  const Vec3 c = 0.5 * (lo + hi);
  for (int a = 0; a < 3; ++a) origin[static_cast<std::size_t>(a)] = c[a] - 0.5 * root_edge;

  // --- leaf codes and sorting
  const std::int64_t nmax = (std::int64_t(1) << m) - 1;
  std::vector<std::pair<std::uint64_t, std::int32_t>> keys(N);
#pragma omp parallel for num_threads(nt) schedule(static)
  for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(N); ++i) {
    std::int64_t ix[3];
    for (int a = 0; a < 3; ++a) {
      ix[a] = static_cast<std::int64_t>(std::floor((pts[static_cast<std::size_t>(i)][a] - origin[static_cast<std::size_t>(a)]) / leaf_edge));
      ix[a] = std::max<std::int64_t>(0, std::min(nmax, ix[a]));
    }
    keys[static_cast<std::size_t>(i)] = {morton(static_cast<std::uint64_t>(ix[0]), static_cast<std::uint64_t>(ix[1]), static_cast<std::uint64_t>(ix[2])),
                                         static_cast<std::int32_t>(i)};
  }
  std::sort(keys.begin(), keys.end());
  perm.resize(N);
  leaf_of.resize(N);
  lev.resize(static_cast<std::size_t>(m) + 1);
  for (int l = 0; l <= m; ++l) {
    lev[static_cast<std::size_t>(l)].level = l;
    lev[static_cast<std::size_t>(l)].edge = root_edge / std::ldexp(1.0, l);
  }
  {
    OctreeLevel& Lf = lev[static_cast<std::size_t>(m)];
    leaf_start.clear();
    for (std::size_t i = 0; i < N; ++i) {
      perm[i] = keys[i].second;
      if (i == 0 || keys[i].first != keys[i - 1].first) {
        Lf.code.push_back(keys[i].first);
        leaf_start.push_back(static_cast<std::int32_t>(i));
      }
      leaf_of[static_cast<std::size_t>(perm[i])] = static_cast<std::int32_t>(Lf.code.size()) - 1;
    }
    leaf_start.push_back(static_cast<std::int32_t>(N));
  }
  // --- coarser levels
  for (int l = m - 1; l >= 0; --l) {
    OctreeLevel& Lc = lev[static_cast<std::size_t>(l)];
    OctreeLevel& Lh = lev[static_cast<std::size_t>(l) + 1];
    Lh.parent.resize(Lh.code.size());
    Lc.child_ptr.clear();
    for (std::size_t b = 0; b < Lh.code.size(); ++b) {
      const std::uint64_t pc = Lh.code[b] >> 3;
      if (Lc.code.empty() || Lc.code.back() != pc) {
        Lc.code.push_back(pc);
        Lc.child_ptr.push_back(static_cast<std::int32_t>(b));
      }
      Lh.parent[b] = static_cast<std::int32_t>(Lc.code.size()) - 1;
    }
    Lc.child_ptr.push_back(static_cast<std::int32_t>(Lh.code.size()));
  }
  for (auto& L : lev) {
    L.ijk.resize(L.code.size());
    for (std::size_t b = 0; b < L.code.size(); ++b)
      L.ijk[b] = {static_cast<std::int32_t>(compact3(L.code[b])), static_cast<std::int32_t>(compact3(L.code[b] >> 1)),
                  static_cast<std::int32_t>(compact3(L.code[b] >> 2))};
  }
  // --- neighbours (touching boxes incl. self)
  for (auto& L : lev) {
    const std::size_t nb = L.code.size();
    const std::int64_t dim = std::int64_t(1) << L.level;
    std::vector<std::int32_t> tmp(27 * nb, -1);
    std::vector<std::int32_t> cnt(nb, 0);
#pragma omp parallel for num_threads(nt) schedule(dynamic, 256)
    for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(nb); ++b) {
      const auto& c3 = L.ijk[static_cast<std::size_t>(b)];
      int n = 0;
      for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            const std::int64_t x = c3[0] + dx, y = c3[1] + dy, z = c3[2] + dz;
            if (x < 0 || y < 0 || z < 0 || x >= dim || y >= dim || z >= dim) continue;
            const std::uint64_t code = morton(static_cast<std::uint64_t>(x), static_cast<std::uint64_t>(y), static_cast<std::uint64_t>(z));
            const auto it = std::lower_bound(L.code.begin(), L.code.end(), code);
            if (it != L.code.end() && *it == code) tmp[27 * static_cast<std::size_t>(b) + static_cast<std::size_t>(n++)] = static_cast<std::int32_t>(it - L.code.begin());
          }
      std::sort(tmp.begin() + 27 * b, tmp.begin() + 27 * b + n);
      cnt[static_cast<std::size_t>(b)] = n;
    }
    L.near_ptr.assign(nb + 1, 0);
    for (std::size_t b = 0; b < nb; ++b) L.near_ptr[b + 1] = L.near_ptr[b] + cnt[b];
    L.near_idx.resize(static_cast<std::size_t>(L.near_ptr[nb]));
    for (std::size_t b = 0; b < nb; ++b)
      std::copy(tmp.begin() + 27 * static_cast<std::ptrdiff_t>(b), tmp.begin() + 27 * static_cast<std::ptrdiff_t>(b) + cnt[b], L.near_idx.begin() + L.near_ptr[b]);
  }
  // --- interaction lists (level >= 2)
  for (int l = 2; l <= m; ++l) {
    OctreeLevel& L = lev[static_cast<std::size_t>(l)];
    const OctreeLevel& Pl = lev[static_cast<std::size_t>(l) - 1];
    const std::size_t nb = L.code.size();
    L.il_ptr.assign(nb + 1, 0);
    L.vec_slot.fill(-1);
    auto visit = [&](std::size_t b, auto&& fn) {
      const auto& cb = L.ijk[b];
      const std::int32_t P = L.parent[b];
      for (std::int32_t q = Pl.near_ptr[static_cast<std::size_t>(P)]; q < Pl.near_ptr[static_cast<std::size_t>(P) + 1]; ++q) {
        const std::int32_t Q = Pl.near_idx[static_cast<std::size_t>(q)];
        for (std::int32_t child = Pl.child_ptr[static_cast<std::size_t>(Q)]; child < Pl.child_ptr[static_cast<std::size_t>(Q) + 1]; ++child) {
          const auto& cc = L.ijk[static_cast<std::size_t>(child)];
          const int dx = cb[0] - cc[0], dy = cb[1] - cc[1], dz = cb[2] - cc[2];
          if (std::abs(dx) <= 1 && std::abs(dy) <= 1 && std::abs(dz) <= 1) continue;
          fn(child, dx, dy, dz);
        }
      }
    };
#pragma omp parallel for num_threads(nt) schedule(dynamic, 256)
    for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(nb); ++b) {
      std::int32_t n = 0;
      visit(static_cast<std::size_t>(b), [&](std::int32_t, int, int, int) { ++n; });
      L.il_ptr[static_cast<std::size_t>(b) + 1] = n;
    }
    for (std::size_t b = 0; b < nb; ++b) L.il_ptr[b + 1] += L.il_ptr[b];
    L.n_il = L.il_ptr[nb];
    L.il_idx.resize(static_cast<std::size_t>(L.n_il));
    L.il_vec.resize(static_cast<std::size_t>(L.n_il));
#pragma omp parallel for num_threads(nt) schedule(dynamic, 256)
    for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(nb); ++b) {
      std::int32_t pos = L.il_ptr[static_cast<std::size_t>(b)];
      visit(static_cast<std::size_t>(b), [&](std::int32_t child, int dx, int dy, int dz) {
        L.il_idx[static_cast<std::size_t>(pos)] = child;
        L.il_vec[static_cast<std::size_t>(pos)] = static_cast<std::uint16_t>(vec_id(dx, dy, dz));
        ++pos;
      });
    }
    std::vector<char> used(343, 0);
    for (auto v : L.il_vec) used[v] = 1;
    for (int id = 0; id < 343; ++id)
      if (used[static_cast<std::size_t>(id)]) {
        L.vec_slot[static_cast<std::size_t>(id)] = static_cast<std::int16_t>(L.slot_vec.size());
        L.slot_vec.push_back(static_cast<std::uint16_t>(id));
      }
  }
}

}  // namespace rka::mlfma
