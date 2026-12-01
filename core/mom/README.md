# core/mom  (`rka_mom`, alias `rka::mom`, namespace `rka::mom`)

Galerkin RWG discretisation of EFIE / MFIE / CFIE for PEC bodies (time convention exp(+jwt), docs/CONVENTIONS.md),
plane-wave excitation, far field / RCS / surface current, dense LU solver, and the per-basis quadrature data the
MLFMA module needs. Depends on `rka::geometry`, `rka::quadrature`, OpenMP.

## Formulation and exact scaling
Unknowns: `J = sum_n I_n f_n` (A/m), `I_n` dimensionless-per-metre coefficients of the RWG functions of
`rka::geometry` (T+ -> T- current direction). With `G = exp(-jkR)/(4 pi R)`, `eta0 = mu0 c0`:

* **EFIE**   `Z^E_mn = j k eta0 int int [ f_m . f_n - (1/k^2) (div f_m)(div f_n) ] G dS dS'`,
  `V^E_m = int f_m . E_inc dS`                                   (units V*m)
* **MFIE**   `Z^H_mn = 1/2 int f_m . f_n dS  -  int_S (f_m x n_m) . [ int_S' f_n x grad'G dS' ] dS`  (PV integral),
  `V^H_m = int f_m . (n x H_inc) dS`                              (units A*m);  equation `1/2 J - n x K[J] = n x H_inc`,
  `n` = outward normal of the TEST triangle (flat facets), `H_inc = (1/eta0) k_i x E_inc`.
* **CFIE**   `Z = alpha Z^E + (1-alpha) eta0 Z^H`,  `V = alpha V^E + (1-alpha) eta0 V^H`  (both rows in V*m, so
  the two parts have comparable size); default `alpha = 0.5`. The same weights `(wE, wH)` are applied to matrix and RHS:
  EFIE `(1, 0)`, MFIE `(0, 1)` (un-scaled Z^H, V^H), CFIE `(alpha, (1-alpha) eta0)`; see `Assembler::weight_efie()/weight_mfie()`.
* `Formulation::Auto` = CFIE(alpha) if the surface is closed (every triangle edge carries an RWG), else EFIE.
  MFIE/CFIE on open surfaces, or with inward normals (negative enclosed volume), throw `std::invalid_argument`.

Triangle-pair evaluation (the efficient fill): for a test triangle T and source triangle S, with the three unsigned local
functions `f_i = l_i/(2A)(r - v_i)` (`l_i` edge opposite vertex i), only a few moments are accumulated
(`rho = r - c_T`, `rho' = r' - c_S`, centroid-relative for numerical stability):
`S = int int G`, `int int rho G`, `int int rho' G`, `int int rho.rho' G` give all nine EFIE entries; for the MFIE the
inner vector `W(r) = int_S (r - r') g(R) dS'` (`grad'G = (r-r') g`, `g = (1+jkR)G/R^2`) gives, using
`f_n x grad'G = c_n (r - v_j) x (r - r')`,
`(f_m x n) . (...) = c_m c_n [ ((r-v_i).(r-v_j)) (n.W) - ((r-v_i).W)(n.(r-v_j)) ]` -> nine entries from
`int Wn, int rho Wn, int rho^2 Wn, int rho.W, int W`. The magnetic part vanishes identically for T = S and
for coplanar pairs (skipped). `Assembler::triangle_pair(t, s, PairBlock&)` returns the 3x3 local block (multiply by the
RWG orientation signs +1 for T+, -1 for T-); `fill_block` / `assemble_dense` scatter these.

Quadrature tiers per triangle pair (`AssemblyOptions`), d = centroid distance, h = max longest edge of the two:

| class | criterion | integration |
|---|---|---|
| self / edge-sharing | T = S or 2 shared vertices | inner: analytic `1/R`, `R` (and gradient) terms + remainder rule (`near_inner_points`=7); outer: edge-clustered `singular_outer_m`^2 = 64 points |
| vertex-sharing | 1 shared vertex | same, outer `vertex_outer_points` = 16 |
| near | `d < near_ratio h` (2.5) | same, outer `near_outer_points` = 7 |
| mid | `d < mid_ratio h` (6) | direct `mid_points`^2 (6x6) |
| far | otherwise | direct `far_points`^2 (3x3) |

For well separated basis functions the matrix element is exactly the `far_points` rule double sum
(`Z_mn = j k eta0 sum_pq [wf_m(p).wf_n(q) - wdiv_m(p) wdiv_n(q)/k^2] G(r_p, r_q)`, tested to 1e-12), i.e. an MLFMA
far interaction with the same rule reproduces the dense far entries.

## API (headers in `include/rka/mom/`)
```cpp
Assembler(const TriangleMesh&, const RwgBasis&, double k, Formulation = Auto, double alpha = 0.5, AssemblyOptions = {});
index_t size();  Formulation formulation();  bool closed_surface();  double weight_efie(), weight_mfie();
cplx entry(index_t m, index_t n) const;
void fill_block(std::span<const index_t> rows, std::span<const index_t> cols, MatrixXc& out) const;  // per triangle pair, thread safe
MatrixXc assemble_dense() const;  void assemble_dense(MatrixXc&) const;                              // OpenMP over test triangles
void triangle_pair(index_t t, index_t s, PairBlock&) const;
// excitation.hpp
struct PlaneWave { double theta, phi; Polarization pol; };                // wave arrives FROM (theta,phi)
VectorXc plane_wave_rhs(const Assembler&, const PlaneWave&, int points = 0);
MatrixXc plane_wave_rhs(const Assembler&, std::span<const PlaneWave>, int points = 0);   // N x n_inc
// farfield.hpp
FarFieldEvaluator ff(mesh, rwg, k, points = 6);  ff.set_currents(coeffs);  FarField F = ff.evaluate(theta, phi);
std::vector<FarField> ff.evaluate(span theta, span phi);                  // F.F_theta, F.F_phi, sigma_theta(), sigma_phi() [m^2]
Eigen::Matrix<cplx,-1,3> currents_at_centroids(mesh, rwg, coeffs);        // J (A/m) per triangle
// basis_quadrature.hpp (for MLFMA)
void basis_quadrature(mesh, rwg, n, points_per_triangle, std::vector<RwgQuadPoint>& out);   // r, wf = w*A*f(r), wdiv = w*A*div f ; T+ first then T-
RwgQuadTable build_rwg_quad_table(mesh, rwg, points_per_triangle);        // SoA x,y,z,fx,fy,fz,div ; entry (n,i) at n*2*np+i
// solver.hpp
DenseMomSolver s(mesh, rwg, k, form, alpha, opts);  s.factorize();  s.solve(b);
auto rcs = s.monostatic(waves);  auto bi = s.bistatic(wave, theta_obs, phi_obs);        // vector<RcsSample>
```
`F(rhat) = -(j k eta0/4 pi)(I - rhat rhat) . int J exp(+jk rhat.r') dS'`, `sigma_p = 4 pi |F_p|^2` (E0 = 1 V/m);
monostatic = observation direction equals incidence direction. `Assembler` keeps references to mesh/rwg (must outlive it;
`mesh.compute_geometry()` required). All const methods are thread safe: the assembler has no mutable state.
`assemble_dense` for EFIE is exactly symmetric (only the upper triangle of triangle pairs is integrated; same-triangle blocks
are symmetrised so `fill_block` agrees bit-for-bit with the dense matrix up to summation order).

Notes: Eigen's `cross()` conjugates complex operands - do not use it for phasor vectors (this module computes
n x H from real vectors). Memory of `assemble_dense`: N^2 * 16 B plus 3N complex per thread.

## Validation (build `-DCMAKE_BUILD_TYPE=Release`, `tests/test_mom.cpp`)
Mie series (test-only helper `tests/mie.hpp`, Riccati-Bessel by stable recurrences, n_max = x + 4 x^(1/3) + 2). Sphere radius a,
k = 1, icosphere-like geodesic mesh, dB errors vs Mie for the plane wave from +z, E along x. "bistatic RMS" =
RMS of dB(sigma_MoM) - dB(sigma_Mie) over theta in 0..180 deg (2.5 deg steps) where sigma > max - 30 dB.

| case | N | mono error | E-plane RMS | H-plane RMS |
|---|---|---|---|---|
| ka=1, lambda/10 (80 tri, edge 0.55) EFIE / CFIE / MFIE | 120 | 0.51 / 0.51 / 0.47 dB | 0.97 / 0.99 / 1.05 | 0.71 / 0.71 / 0.73 |
| ka=1, lambda/15 EFIE / CFIE / MFIE | 270 | 0.22 / 0.22 / 0.20 dB | 0.43 / 0.44 / 0.47 | 0.31 / 0.31 / 0.32 |
| ka=1, lambda/30 CFIE | 1080 | 0.054 dB | 0.11 | 0.08 |
| ka=3, lambda/10 EFIE / CFIE / MFIE | 1080 | 0.086 / 0.044 / 0.091 dB | 0.12 / 0.16 / 0.19 | 0.06 / 0.10 / 0.16 |
| ka=3, lambda/20 CFIE | 3630 | 0.008 dB | 0.05 | 0.03 |
| ka=7.77, lambda/10 EFIE (bench) | 5070 | 0.02 dB | - | - |
| ka=10.76, lambda/10 EFIE (bench) | 9720 | < 0.01 dB | - | - |

(The ka = 1 lambda/10 mesh has only 80 facets: the 0.5 dB is faceting error of the inscribed polyhedron and converges as h^2.)
Flat 3x3 lambda plate (30x30 cells, N=2640, EFIE) broadside: 29.87 dBsm for both polarisations vs PO
`4 pi A^2/lambda^2` = 30.08 dBsm (-0.21 dB); cross-pol < -40 dB below PO. PO check of the current at the illuminated pole
of a ka = 3 sphere: `J eta0/2 = 1.03` (phase removed). Reciprocity of the EFIE far field to 3e-3, EFIE matrix exactly symmetric,
MFIE/CFIE asymmetric, `fill_block` = dense matrix, thread safety, RHS vs brute force, default quadrature tiers vs very-high-order
reference: relative Frobenius error 4e-5 (EFIE), 3e-4 (MFIE) on the lambda/10 sphere.

## Timing (`rka_mom_bench`, 2 threads, sphere with mean edge lambda/10, other agents were using the machine)
| N | formulation | fill | LU (Eigen PartialPivLU) | 20 extra monostatic angles |
|---|---|---|---|---|
| 5,070 | EFIE | 1.4 s | 4.0 s | 0.2 s |
| 5,070 | CFIE | 3.3 s | 3.9 s | |
| 9,720 | EFIE | 4.5 s | 22.8 s | 0.7 s |
| 9,720 | CFIE | 11.1 s | 23.7 s | |
Usage: `rka_mom_bench --freq 13|18 --form efie|mfie|cfie --threads 2` (N = 30 freq^2).
EFIE fill uses symmetry (half of the triangle pairs); CFIE/MFIE integrate all ordered pairs.

## Known limitations
* Dense solver only (O(N^2) memory); MLFMA is a separate module.
* MFIE/CFIE use flat-facet normals at the test triangle; the plain RWG-MFIE is less accurate than EFIE on coarse meshes.
* EFIE interior resonances are not removed (use CFIE for closed bodies); CFIE needs outward, consistent normals.
* Junctions (non-manifold edges) and dielectric / impedance surfaces are not supported.
* Self/edge terms use a 64-point clustered outer rule: relative accuracy ~1e-5..1e-4 per entry; reduce
  `singular_outer_m` (e.g. 6) for speed at ~1e-3.
