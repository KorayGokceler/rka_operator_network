# core/quadrature  (`rka_quadrature`, alias `rka::quadrature`, namespace `rka::quad`)

Triangle Gauss rules and analytic / singularity-extraction integrals of the free-space kernels.
Depends only on `rka::common`.

## Rules (`triangle_rules.hpp`)
Barycentric rules with weights summing to 1: `int_T f dS ~ Area * sum_q w_q f(l0 v0 + l1 v1 + l2 v2)`.

| points | degree | note |
|---|---|---|
| 1, 3, 6, 7, 12, 16, 19 | 1, 2, 4, 5, 6, 8, 9 | Dunavant-type, all weights positive, all points interior |
| 13 | 7 | Dunavant, one negative weight |

* `triangle_rule(n)` tabulated rule with exactly n points; `triangle_rule_for_degree(d)`;
  `triangle_rule_by_count(n)` (tabulated, else collapsed Gauss-Legendre if n = m*m, m <= 16);
  `gauss_legendre_triangle(m)` (m x m Duffy rule, exact to degree 2m-2); `clustered_triangle_rule(m)` (m x m
  Gauss-Legendre with smooth-step clustering towards edges and vertices, for outer integrals of analytic
  inner integrals, which have `p ln p` edge behaviour).
* Values were obtained by solving the moment equations (Newton / least squares, start values = Dunavant), accurate
  to ~1e-14; unit tests check exactness on ALL monomials up to the stated degree and non-exactness one degree higher.

## Analytic integrals (`singular.hpp`)
`TriangleFrame::make(a,b,c)` precomputes normal, edge tangents/outward normals. `static_integrals(frame, r, flags, out)`
gives for an arbitrary observation point r (above, in-plane, on an edge, at a vertex), R = |r - r'|:

* `I0  = int 1/R dS'`                       (Wilton/Graglia closed form)
* `V1  = int (r'-r)/R dS'`                  (flag `kVector`)
* `K0  = int (r-r')/R^3 dS'`, `omega = int d/R^3 dS'` signed solid angle (flag `kGradient`); `K0 = -grad_r I0`;
  principal value for r in the plane of the triangle (omega := 0 when |d| < 1e-12 h), logarithmically divergent
  (large finite value returned) if r lies exactly on an edge
* `IR = int R dS'`, `VR = int (r'-r) R dS'`  (flag `kRTerm`; closed forms derived from `div(rho R)` / `grad(R^3/3)`)

Formulas are written in the header. Verified against high-order Duffy integration with the apex at the foot point
(relative error <= 1e-9 off-plane, <= 1e-11 in-plane incl. vertex / edge points), K0 against finite differences of
I0, solid angle limits, and the closed form at the centroid of an equilateral triangle.

Singularity extraction (outer point r, source triangle S'):

* EFIE: `green_integrals_extracted(frame, k, r, rule, Is, Iv)`:
  `Is = int G`, `Iv = int r' G` with `G = exp(-jkR)/(4 pi R)` split as `1/(4 pi R) - k^2 R/(8 pi) + remainder`;
  the first two terms are integrated analytically (I0, IR / V1, VR), the remainder
  `(exp(-jkR) - 1 + (kR)^2/2)/(4 pi R)` (O(k^3 R^2), no cancellation: series for small kR) numerically with `rule`.
  Relative error for k h = 0.6: <= 5e-5 with the 7-point remainder rule (the first non-smooth term is removed).
* MFIE: `gradient_green_extracted(frame, k, r, rule)`: `W = int (r - r') g(R) dS'`, `g = (1 + jkR) G / R^2`
  (`grad' G = (r - r') g`), static part `K0/(4 pi)` and the `k^2/(8 pi R)` term (via V1) analytic, rest numerical.
* `green_integrals_direct`, `gradient_green_direct`: plain quadrature (far points).

## Tests (`tests/test_quadrature.cpp`)
Exactness on monomials, positivity, analytic vs numeric (off-plane, in-plane, edge/vertex/outside), K0 vs gradient of I0,
solid angle, extraction accuracy, remainder-kernel series vs direct formulas.
