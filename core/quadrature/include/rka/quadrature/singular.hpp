#pragma once
// Analytic integrals over a flat triangle for the static kernels 1/R and (r - r')/R^3, and the
// singularity-extraction integrals built on them.
//
// Notation: S' is a flat triangle with vertices v0,v1,v2 (counter-clockwise about its unit normal n),
// r is an arbitrary observation point (anywhere in space, including on / in the plane of S'),
// R = |r - r'|.  d = n.(r - v0) is the signed height of r above the plane of S'.
//
// Closed forms (Wilton et al. 1984, Graglia 1993), with, for every edge i (v[i+1] -> v[i+2]):
//   t_i : unit tangent,  u_i = t_i x n : unit in-plane outward normal,
//   p_i = (v[i+1]-r).u_i  (signed in-plane distance of the foot point from the edge line, > 0 inside),
//   l_i^- = (v[i+1]-r).t_i,  l_i^+ = (v[i+2]-r).t_i,
//   R0_i^2 = p_i^2 + d^2,  R_i^pm = sqrt((l_i^pm)^2 + R0_i^2),
//   L_i = ln[(R_i^+ + l_i^+)/(R_i^- + l_i^-)],
//   beta_i = atan(p_i l_i^+/(R0_i^2 + |d| R_i^+)) - atan(p_i l_i^-/(R0_i^2 + |d| R_i^-)).
//
//   I0  = int 1/R dS'                 = sum_i p_i L_i - |d| sum_i beta_i
//   V1  = int (r'-r)/R dS'            = sum_i u_i [ l^+R^+ - l^-R^- + R0^2 L ]/2  - d n I0
//   K0  = int (r-r')/R^3 dS'          = sum_i u_i L_i + n * Omega
//   Omega = int d/R^3 dS' (signed solid angle) = sign(d) sum_i beta_i   (taken 0 for |d| ~ 0: principal value)
//
// K0 is -grad_r I0. For r in the plane of S' and inside it, K0 is the Cauchy principal value
// (normal component zero); K0 diverges logarithmically if r lies exactly on an edge of S' (a large
// finite value is returned).
#include <Eigen/Geometry>  // Vector3::cross
#include "rka/quadrature/triangle_rules.hpp"
#include "rka/types.hpp"

namespace rka::quad {

struct TriangleFrame {
  Vec3 v[3];     // vertices, CCW about n
  Vec3 n;        // unit normal
  Vec3 t[3];     // unit edge tangents, edge i runs v[i+1] -> v[i+2]
  Vec3 u[3];     // outward in-plane unit normals
  double len[3]; // edge lengths
  double area;
  double size;   // longest edge
  Vec3 centroid;

  static TriangleFrame make(const Vec3& a, const Vec3& b, const Vec3& c);
};

struct StaticIntegrals {
  double I0 = 0;      // int 1/R dS'
  Vec3 V1 = Vec3::Zero();  // int (r'-r)/R dS'   (only if requested)
  Vec3 K0 = Vec3::Zero();  // int (r-r')/R^3 dS' (only if requested)
  double omega = 0;   // signed solid angle (only if requested)
};

// Analytic static integrals. `want_vector` selects V1, `want_gradient` selects K0 and omega.
void static_integrals(const TriangleFrame& f, const Vec3& r, bool want_vector, bool want_gradient, StaticIntegrals& out);

// Remainder kernel of the scalar Green's function: Gr(R) = (exp(-jkR) - 1)/(4 pi R)
// (smooth, finite at R = 0 where it equals -jk/(4 pi)).
cplx green_remainder(double k, double R);

// Remainder of the gradient kernel: gr(R) = [(1 + jkR) exp(-jkR) - 1] / (4 pi R^3)
// such that grad' G = (r - r') [ 1/(4 pi R^3) + gr(R) ];  gr is O(k^2/R) -> (r-r') gr(R) is bounded.
cplx gradient_green_remainder(double k, double R);

// Singularity-extraction inner integrals for the EFIE (outer point r, source triangle S'):
//   Is = int_{S'} G(r,r') dS',   Iv = int_{S'} r' G(r,r') dS'
// 1/(4 pi R) is integrated analytically, the remainder with `rule` (barycentric rule on S').
void green_integrals_extracted(const TriangleFrame& f, double k, const Vec3& r, const TriRule& rule, cplx& Is, CVec3& Iv);

// Same quantities by plain quadrature (valid only for r well separated from S').
void green_integrals_direct(const TriangleFrame& f, double k, const Vec3& r, const TriRule& rule, cplx& Is, CVec3& Iv);

// MFIE inner integral:  W = int_{S'} (r - r') g(R) dS'  with g(R) = (1 + jkR) exp(-jkR)/(4 pi R^3),
// i.e. W = int grad' G dS' ... precisely grad'G(r,r') = (r - r') g(R).  Singularity extraction of the
// static part (K0/4pi, principal value) + numerical remainder.
CVec3 gradient_green_extracted(const TriangleFrame& f, double k, const Vec3& r, const TriRule& rule);
CVec3 gradient_green_direct(const TriangleFrame& f, double k, const Vec3& r, const TriRule& rule);

}  // namespace rka::quad
