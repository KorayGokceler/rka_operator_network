#pragma once
#include <string>

#include "rka/types.hpp"

namespace rka::mom {

// Integral-equation formulation for a PEC body. Conventions: docs/CONVENTIONS.md, details README.md.
enum class Formulation {
  Auto,  // CFIE(alpha) for closed surfaces, EFIE for open surfaces
  EFIE,
  MFIE,  // closed surfaces only
  CFIE   // closed surfaces only: alpha*EFIE + (1-alpha)*eta0*MFIE
};

std::string to_string(Formulation f);
// Case-insensitive: "auto", "efie", "mfie", "cfie". Throws std::invalid_argument otherwise.
Formulation parse_formulation(const std::string& s);

// Quadrature / near-field control for the triangle-pair integrals.
//
// For a pair (test triangle T, source triangle S) with centroid distance d and h = max longest edge:
//   singular : T == S or T and S share an edge   -> analytic extraction on S, clustered m x m rule on T
//   vertex   : T and S share only a vertex       -> analytic extraction on S, `vertex_outer_points` on T
//   near     : d < near_ratio * h                 -> analytic extraction on S, `near_outer_points` on T
//   mid      : d < mid_ratio  * h                 -> `mid_points` x `mid_points` direct rule
//   far      : otherwise                          -> `far_points` x `far_points` direct rule
// Point counts: tabulated rule sizes 1, 3, 6, 7, 12, 13, 16, 19 or perfect squares 4..256
// (collapsed Gauss-Legendre rules).
struct AssemblyOptions {
  int singular_outer_m = 8;    // same triangle / edge-sharing pairs: edge-clustered m x m outer rule
                               // (quad::clustered_triangle_rule; the analytic inner integral of 1/R has
                               // p ln p edge behaviour that slows down ordinary Gauss rules). 0 = use near_outer_points.
  int vertex_outer_points = 16;  // vertex-only sharing pairs: outer rule
  int near_outer_points = 7;   // rule on the test triangle for near (non-touching) pairs
  int near_inner_points = 7;   // rule for the smooth remainder on the source triangle (singular/near)
  int mid_points = 6;
  int far_points = 3;
  double near_ratio = 2.5;
  double mid_ratio = 6.0;
  int rhs_points = 7;          // rule for the plane-wave right-hand side
  int num_threads = 0;         // 0 = OpenMP default
};

}  // namespace rka::mom
