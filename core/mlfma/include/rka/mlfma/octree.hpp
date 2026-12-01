#pragma once
// Octree over the unknown positions: only non-empty boxes are stored, boxes of a level are sorted by Morton code so
// children of a box are contiguous and the unknowns of a leaf box are contiguous after the internal permutation.
#include <array>
#include <cstdint>
#include <vector>

#include "rka/types.hpp"

namespace rka::mlfma {

struct OctreeLevel {
  int level = 0;
  double edge = 0;
  std::vector<std::uint64_t> code;                 // sorted Morton codes (bit 0 = x, 1 = y, 2 = z of each octant digit)
  std::vector<std::array<std::int32_t, 3>> ijk;    // integer coordinates
  std::vector<std::int32_t> parent;                // index in level-1 (empty at level 0)
  std::vector<std::int32_t> child_ptr;             // [nbox + 1] children = boxes [child_ptr[b], child_ptr[b+1]) of level+1 (empty at leaf)
  std::vector<std::int32_t> near_ptr, near_idx;    // touching boxes of the same level incl. the box itself (sorted)
  std::vector<std::int32_t> il_ptr, il_idx;        // interaction list (level >= 2)
  std::vector<std::uint16_t> il_vec;               // translation vector id of each IL entry (see vec_id)
  std::array<std::int16_t, 343> vec_slot{};        // vec id -> compact slot (-1 = unused)
  std::vector<std::uint16_t> slot_vec;             // slot -> vec id
  std::int64_t n_il = 0;
  std::int32_t size() const { return static_cast<std::int32_t>(code.size()); }
  std::size_t bytes() const;
};

// id of the box offset (obs - src) in units of the box edge, components in [-3, 3]
inline int vec_id(int dx, int dy, int dz) { return (dx + 3) * 49 + (dy + 3) * 7 + (dz + 3); }
inline void vec_from_id(int id, int& dx, int& dy, int& dz) { dx = id / 49 - 3; dy = (id / 7) % 7 - 3; dz = id % 7 - 3; }

class Octree {
public:
  Octree() = default;
  // pts: one position per unknown (original order). leaf_edge: finest box edge [m]. min_leaf_level >= 2 recommended.
  Octree(const std::vector<Vec3>& pts, double leaf_edge, int min_leaf_level, int num_threads = 0);

  int n_levels() const { return static_cast<int>(lev.size()); }
  int leaf_level() const { return static_cast<int>(lev.size()) - 1; }
  const OctreeLevel& leaf() const { return lev.back(); }
  Vec3 center(int level, std::int32_t b) const {
    const auto& L = lev[static_cast<std::size_t>(level)];
    const auto& c = L.ijk[static_cast<std::size_t>(b)];
    return {origin[0] + (c[0] + 0.5) * L.edge, origin[1] + (c[1] + 0.5) * L.edge, origin[2] + (c[2] + 0.5) * L.edge};
  }
  std::size_t bytes() const;

  std::array<double, 3> origin{};
  double root_edge = 0, leaf_edge = 0;
  std::vector<OctreeLevel> lev;
  std::vector<std::int32_t> perm;         // internal index -> original index
  std::vector<std::int32_t> leaf_start;   // [n_leaf + 1] internal index ranges per leaf box
  std::vector<std::int32_t> leaf_of;      // original index -> leaf box
};

}  // namespace rka::mlfma
