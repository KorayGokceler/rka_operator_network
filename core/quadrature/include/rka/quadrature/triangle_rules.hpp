#pragma once
// Symmetric Gaussian quadrature rules on triangles.
//
// A rule is given in barycentric coordinates; weights sum to 1 (area-normalised), so
//   integral_T f dS  ~=  Area * sum_q w_q f( l0_q v0 + l1_q v1 + l2_q v2 ).
//
// Tabulated (Dunavant-type, polished to ~1e-14) rules, by number of points / polynomial degree:
//    1 pt  deg 1,   3 pt deg 2,   6 pt deg 4,   7 pt deg 5,   12 pt deg 6,
//   13 pt deg 7 (has one negative weight),  16 pt deg 8,  19 pt deg 9.
// All rules except the 13-point rule have positive weights and interior points.
// Higher degrees are available through collapsed (Duffy) Gauss-Legendre rules with m*m points.
#include <array>
#include <vector>

#include "rka/types.hpp"

namespace rka::quad {

struct TriRule {
  int degree = 0;
  std::vector<std::array<double, 3>> bary;  // barycentric coordinates (l0, l1, l2)
  std::vector<double> w;                    // weights, sum = 1
  int size() const { return static_cast<int>(w.size()); }
};

// Tabulated rule with exactly `npoints` points (1,3,6,7,12,13,16,19). Throws std::invalid_argument otherwise.
const TriRule& triangle_rule(int npoints);

// Smallest tabulated rule with degree >= `degree` (positive weights preferred: the 13-point rule is
// skipped); for degree > 9 returns a collapsed Gauss-Legendre rule.
const TriRule& triangle_rule_for_degree(int degree);

// Collapsed Gauss-Legendre rule with m x m points and smooth-step clustering of the nodes towards all
// three edges and the vertices (x -> x^3 (10 - 15 x + 6 x^2) in both collapsed coordinates). Intended
// for outer integrals whose integrand has edge/vertex singularities of type p ln p (analytic inner
// integrals of 1/R); NOT polynomially exact beyond low degree. Cached per m (m <= 64).
const TriRule& clustered_triangle_rule(int m);

// Rule with `npoints` points: tabulated if available, otherwise a collapsed Gauss-Legendre rule when
// npoints is a perfect square (4, 9, 25, 36, ... 256); throws std::invalid_argument otherwise.
const TriRule& triangle_rule_by_count(int npoints);

// Tabulated point counts that triangle_rule() accepts.
const std::vector<int>& available_point_counts();

// Collapsed Gauss-Legendre rule with m x m points, exact for polynomials of degree 2m-2.
// Cached per m (m <= 64); thread-safe.
const TriRule& gauss_legendre_triangle(int m);

// Gauss-Legendre nodes / weights on [-1, 1] (Newton on Legendre polynomials).
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w);

// Physical point of rule point q on a triangle.
inline Vec3 map_point(const TriRule& rule, int q, const Vec3& a, const Vec3& b, const Vec3& c) {
  const auto& l = rule.bary[static_cast<std::size_t>(q)];
  return l[0] * a + l[1] * b + l[2] * c;
}

}  // namespace rka::quad
