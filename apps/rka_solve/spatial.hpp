#pragma once
// Spatial grouping of RWG unknowns (used for the block-Jacobi / sparse preconditioners of dense MoM).
#include <array>
#include <vector>

#include "rka/geometry/prepare.hpp"

namespace rka_solve {

struct Boxes {
  std::vector<int> label;                  // per unknown: compact box id (0..n_boxes-1)
  std::vector<std::array<int, 3>> cell;    // per unknown: integer grid cell
  int n_boxes = 0;
  double edge = 0;                         // grid cell edge (m)
};

// Uniform grid over the edge midpoints, cell edge chosen so that a box holds roughly
// `target_per_box` unknowns on average (surface problem: L = sqrt(target * area / N)).
Boxes make_boxes(const rka::geometry::PreparedMesh& pm, double target_per_box);

}  // namespace rka_solve
