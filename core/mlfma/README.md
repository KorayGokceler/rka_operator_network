# core/mlfma  (`rka_mlfma`, alias `rka::mlfma`, namespace `rka::mlfma`)

Multilevel Fast Multipole Algorithm for the RWG-Galerkin MoM matrix of `core/mom` (PEC, EFIE / MFIE / CFIE, `exp(+jwt)`,
`G = exp(-jkR)/(4 pi R)`, docs/CONVENTIONS.md). Implements `docs/contracts/mlfma_api.md` (`mlfma::MlfmaOperator`, a
`rka::LinearOperator`) and adds a few diagnostics / options. Links `rka::mom`, `rka::geometry`, `rka::solver`, OpenMP.

Phase-1 result (details at the end): **N = 1,004,670 unknowns (PEC sphere, 17.4 lambda radius, mesh edge ~ lambda/10, CFIE)
on 4 cores: setup 91 s, matvec 2.0 s, GMRES(50) to 1e-3 in 23 iterations (50 s) with a float SAI preconditioner, total 141 s,
peak RSS 7.2 GB (whole process, including the transient copy made by the SAI setup); operator memory 3.8 GB (3961 bytes per
unknown); monostatic RCS vs Mie -0.19 dB at tol 1e-3, -0.026 dB at tol 1e-4.**

## Usage

```cpp
#include "rka/mlfma/mlfma.hpp"
auto pm = geometry::load_prepared_mesh("body.msh");                 // must outlive the operator
mlfma::MlfmaOptions opt;  opt.digits = 3;                           // defaults: 0.25 lambda leaf boxes, float near field
mlfma::MlfmaOperator op(pm, k, mom::Formulation::Auto, 0.5, opt, progress);   // progress("tree"|"near_field"|"translation"|"patterns", f)
VectorXc b = mom::plane_wave_rhs(op.assembler(), wave);             // same scaling as the matrix
VectorXc x = ...; solver::gmres(op, b, x, so, M);                   // M built from op.near_field_single()/double(),
                                                                    // BlockPartition::from_labels(op.leaf_box_of_unknown())
op.print_memory_report(std::cerr);  op.memory_report();  op.level_info();  op.setup_timings();  op.last_apply_timings();
```

API = contract (`size, apply, assembler, formulation, near_field_single/double, leaf_box_of_unknown, levels, memory_bytes,
setup_seconds`). `levels()` is the number of octree levels (root = level 0, leaves = `levels()-1`). Extras: `memory_report()`,
`print_memory_report()`, `level_info()`, `setup_timings()`, `last_apply_timings()`, `apply_far()`, `apply_near()`, `leaf_level()`,
`near_field_nnz()`, `num_leaf_boxes()`. `MlfmaOptions` keeps the contract fields first; appended extensions (all with defaults):
`interp_order` (0 = auto: 10 / 12 / 14 for digits <= 3 / 4-5 / >= 6), `pattern_points` (0 = `assembly.far_points`),
`truncation_trim` (1), `truncation_margin` (1), `precision` (`Auto|Single|Double`), `single_noise_threshold`, `verbose`.
`apply()` is parallel inside but must not be called concurrently on the same object (shared pattern buffers). The operator keeps a
reference to `pm` (through the `Assembler`). The finest box edge is clamped to >= 0.2 lambda.

## Algorithm

**Octree** (`octree.hpp`). Cube of edge `leaf_box_wavelengths*lambda * 2^m` (m >= 2) centred on the bounding box, so the leaf edge is
exactly the requested one. Unknown -> leaf by the edge midpoint of the RWG. Only non-empty boxes are stored, Morton sorted per level
(children contiguous, `perm` gives the internal order in which every leaf's unknowns are contiguous; all public data stay in the
original order). Per level: touching neighbours (<= 27), interaction list = children of the parent's neighbours that do not
touch the box (<= 189), with the box offset (in box edges, each component in [-3,3], <= 316 unique vectors) used to share translation
tables.

**Near field** (`near_field.hpp`). For every leaf box one `Assembler::fill_block(rows = box, cols = unknowns of the touching boxes)`
(triangle-pair integrals shared inside), OpenMP dynamic over boxes, written straight into a pre-sized row-major
`Eigen::SparseMatrix<cplxf|cplx>` (columns sorted, original order, exact nnz computed first: no reallocation, no triplets).
nnz/row = 176 for the lambda/10 sphere with 0.25 lambda boxes (12 B per entry in single precision). Limit: 2^31 non-zeros
(Eigen `int` storage index; ~12M unknowns).

**Far field kernel.** With `D = c_obs - c_src`, `d = rho_p - rho_q` (points relative to their box centres),
`G(D + d) = (-jk / 16 pi^2) int e^{-jk khat.d} T_L(khat.Dhat) d^2khat`, `T_L = sum_{l<=L} (-j)^l (2l+1) h_l^(2)(kD) P_l`, quadrature
(L+1) Gauss-Legendre in theta x 2(L+1) uniform in phi. For the far pairs the dense entries are (README of core/mom)
`jk eta0 sum_pq [wf_p.wf_q - wdiv_p wdiv_q/k^2] G` (EFIE) and `-sum_pq (wf_p x n_p).(wf_q x grad'G)`, `grad'G = (r-r') (1+jkR) G/R^2` (MFIE,
`n_p` = normal of the TEST triangle containing point p). Using `grad' -> +jk khat` and the continuity relation (the longitudinal part
cancels, so patterns carry only theta/phi components):

    Z_far,mn = (k^2 / 16 pi^2) int T_L(khat.Dhat) [ wE eta0 F_m(khat) - wH khat x (F_m x n) ] . S_n(khat) d^2khat
    F_m = sum_p wf_p e^{-jk khat.rho_p}  (receive),   S_n = sum_q wf_q e^{+jk khat.rho_q}  (radiation)
    => y_m = (k^2/16pi^2) sum_s w_s sum_p wf_p . Y_tri(p)(khat_s) e^{-jk khat_s.rho_p},
       Y_tri = wE eta0 I - wH [ I (n.khat) - khat (n.I) ]          (I = incoming field of the box, Cartesian)

(`wE, wH` = `Assembler::weight_efie()/weight_mfie()`, so EFIE, MFIE and CFIE use one code path.) The quadrature points are
`mom::basis_quadrature` with `pattern_points` (default = `assembly.far_points` = 3, i.e. exactly the points of the dense far rule).

**Leaf patterns are recomputed on the fly, not stored**: storing float radiation + receive patterns costs 2 x 2.6 KB per unknown
(5.2 GB at N = 1M), recomputing needs only the per-unknown quadrature points (168 B/unknown: 6 points x (k rho, wf) + 2 normals) and
costs ~1/3 of a matvec (`leaf_agg + leaf_rcv`: 0.7 s of 2.0 s at 1M). The leaf kernels are vectorised (polynomial sin/cos with angle
doubling, `omp simd`, no atomics: each thread owns whole boxes).

**Levels**. `L = ceil(kd + 1.8 d0^(2/3) (kd)^(1/3))`, `d = sqrt(3) edge + 2 * margin * protrusion` (`protrusion` = how far the support of
the basis functions sticks out of the circumscribed sphere of a leaf box, measured), `d0 = digits`; the translation function itself
uses `L - trim` terms. Aggregation (children -> parent): separable local Lagrange interpolation in theta (nonuniform GL nodes, pole
continuation `f(-theta,phi) = -f(theta,phi+pi)` for the theta/phi components) and phi (periodic, uniform), p = `interp_order` points
per direction, then the phase shift `e^{+jk khat.delta}` (8 octant tables per level). Disaggregation = exact adjoint (anterpolation
weighted with the quadrature weights, conj phase) - unit tested for adjointness. Translation: one table per unique displacement,
box- and sample-chunk-parallel hybrid (`(box, 1024-sample chunk)` tasks, each owns its output: low levels have many boxes, the top
levels many samples). Top level = first level with a non-empty interaction list.

**Precision per level.** The truncated Legendre sum has pointwise values `|c_L| >> 1/(kD)` when `L > kD` (small boxes, high digits).
Rounding noise (float patterns x huge T, only averaged down by the quadrature) is estimated by
`translation_noise_ratio = 6e-8 max_l|c_l| kD`; levels above `single_noise_threshold` (2.5e-3) are computed and stored in double
(patterns, tables, leaf kernels, interpolation), the others in float. digits = 3 on the 0.25 lambda tree runs entirely in float
(noise ratio <= 1.8e-3); digits >= 4 puts the small-box levels in double (matvec ~2.4x slower at digits = 5, 500k).

## Memory model (CFIE, lambda/10 sphere, 0.25 lambda leaves, digits 3, single precision near field)

| item | bytes per unknown | N = 1,004,670 (MiB) |
|---|---|---|
| near field (176 nnz/row x 12 B) | 2013 | 2029 |
| leaf geometry (6 points x 6 floats + 2 normals) | 168 | 161 |
| outgoing patterns, all levels (float, 4 planes) | 700 | 672 |
| incoming patterns, all levels | 700 | 672 |
| translation tables | 173 | 166 |
| interpolation tables / phases / grids | 11 | 11 |
| octree, lists, permutations | 48 | 46 |
| work vectors (x float, y_far double) | 40 | 38 |
| **operator total** | **3961** | **3795** |
| GMRES(50) basis (51 x 16 B) | 816 | 820 |
| SAI preconditioner (pattern 30, float) | 351 | 353 (+ ~3 GB transient copy of the near field during setup) |

Pattern memory per level is nearly constant (the number of samples per unit area is constant), so it grows only with the number of
levels (~ log N). The near field dominates; `leaf_box_wavelengths` 0.3 / 0.35 / 0.4 multiplies it by 1.4 / 1.9 / 2.5.
`MlfmaOperator::print_memory_report()` prints the breakdown (also with `MlfmaOptions::verbose`).

## Accuracy (`tests/test_mlfma.cpp`, relative error `||y - Zx|| / ||Zx||` against `Assembler::assemble_dense()`, k = 2 pi)

"physical" = plane-wave excitation vector (smooth, coherent), "random" = uniform random complex vector. Sphere edge ~ lambda/10.

| case | digits | random | physical |
|---|---|---|---|
| sphere N=3630 (ka 6.6) EFIE | 3 / 4 / 5 | 6.3e-4 / 3.9e-4 / 2.6e-4 | 6.0e-4 / 4.0e-4 / 3.5e-4 |
| sphere N=3630 CFIE | 3 / 5 | 5.9e-4 / 2.5e-4 | 5.4e-4 / 3.5e-4 |
| sphere N=3630 MFIE | 3 / 5 | 2.3e-4 / 1.8e-4 | 2.5e-4 / 4.1e-4 |
| sphere N=6750 (ka 9.0) CFIE | 3 | 5.4e-4 | 5.5e-4 |
| sphere N=8670 (ka 10.2) CFIE | 3 | 5.9e-4 | 5.6e-4 |
| open plate 4 x 3 lambda N=3530 EFIE | 3 | 2.6e-4 | 8.8e-4 |

Leaf-box edge (digits 3, plate EFIE N=3530 / sphere CFIE N=6750; physical vector; near-field nnz per row):

| leaf box [lambda] | plate | sphere | nnz/row (plate / sphere) |
|---|---|---|---|
| 0.20 | 7.5e-3 | 1.2e-3 | 99 / 112 |
| **0.25 (default)** | 8.8e-4 | 5.5e-4 | 151 / 173 |
| 0.30 | 9.9e-4 | 2.8e-4 | 212 / 247 |
| 0.35 | 6.8e-4 | 2.0e-4 | 278 / 340 |
| 0.40 | 4.0e-4 | 1.6e-4 | 358 / 438 |

Kernel check (`FarKernel.LeafPatternsVsDenseEntries`): leaf aggregation -> exact translation (L = 24) -> leaf receive vs
`Assembler::entry` for 92 pairs more than 1.2 lambda apart, `far_points = 7`: EFIE 3.0e-5, MFIE 9.3e-6, CFIE 8.0e-5 (constants,
signs, MFIE normals verified; the rest is the quadrature error of the dropped longitudinal part). Translation theorem
(`Translation.AdditionTheorem`): <= 3e-9 relative error of `G(D+d)` in double for L from the formula (digits 3, 5, 8). Interpolation of a band limited pattern
(Lc = 20 -> Lp = 33): 2.1e-3 / 2.9e-4 / 5.5e-5 for p = 4 / 6 / 8; adjointness of anterpolation to 5e-5.

Error budget / what limits the accuracy (so that "digits" is not read as the matvec error):
* digits 4 and 5 improve the matvec only from ~6e-4 to ~3e-4. The floor comes from the *near/far split*: unknowns are assigned to boxes
  by their edge midpoint, so the support of a basis function protrudes 0.03-0.06 lambda out of its 0.25 lambda box and corner-to-corner
  pairs of boxes two apart have |d| >~ |D| (the addition theorem does not converge for them), plus the dense matrix itself uses a 3 x 3 /
  6 x 6 / analytic rule depending on the distance while the patterns use one rule. Larger leaf boxes remove it (table above).
* the truncation / interpolation trade-off: the incoming field contains the huge high-degree part of `T_L`; the transposed local
  interpolation leaks it into the child grid, so more terms (`trim = 0`, larger `margin`) make the matvec *worse* unless `interp_order`
  grows. Defaults (`trim = 1`, p = 10 / 12 / 14) were chosen on sphere + plate sweeps (the flat plate with a coherent current is the
  worst case: p = 8 gave 6.5e-3).
* digits = 3 / 4 / 5 target relative far-field accuracy of 1e-3 / 1e-4 / 1e-5 in the formula for `L`, not in the matvec.

## Validation on spheres (`bench/bench_rcs.cpp`, CFIE/EFIE, GMRES(100) tol 1e-3, 4 threads)

RCS against Mie (incidence from +z, E along x; bistatic cuts over 0..180 deg, error statistics over the angles within 30 dB of
the peak; `bench_rcs --freq 42|50`):

| case | solver | monostatic error | E-plane RMS / max | H-plane RMS / max |
|---|---|---|---|---|
| ka = 25.1, N = 52,920, CFIE | ILU0 | -0.011 dB | 0.079 / 0.30 dB | 0.057 / 0.155 dB |
| ka = 25.1, N = 52,920, EFIE | SAI | +0.010 dB | 0.015 / 0.060 dB | 0.010 / 0.024 dB |
| ka = 29.9, N = 75,000, CFIE | ILU0 | -0.003 dB | 0.080 / 0.39 dB | 0.057 / 0.17 dB |

Preconditioner study (iterations to 1e-3; setup time, memory; time per iteration includes one matvec; `bench_rcs --freq 42`):

| N = 52,920, ka = 25.1 | CFIE its | CFIE ms/it | EFIE its | setup [s] | memory [MB] |
|---|---|---|---|---|---|
| none | 22 | 86 | no conv. (600) | - | - |
| Jacobi | 21 | 92 | no conv. | 0 | 0.8 |
| block-Jacobi (leaf boxes) | 22 | 87 | no conv. | 0.01 | 7.1 |
| ILU(0), float | **11** | 128 | no conv. (diverges) | 0.62 | 107 |
| ILU(0) domain-decomposed (4 parts), float | 13 | 95 | no conv. | 0.25 | 94 |
| SAI, float near field, pattern 30 | 15 | 93 | **197** | 2.1 | 18.6 |

N = 75,000 (ka 29.9) CFIE: none 23, Jacobi 21, block-Jacobi 22, ILU0 11, ILU0-DD 14, SAI 15 iterations. EFIE with SAI: pattern 15 does
not converge, 30 / 60 / 120 give 197 / 196 / 195 iterations (setup 2 / 10 / 27 s), ILU(0) with a diagonal shift of 0.2j converges in 216.

**Recommendation ("auto")**: *EFIE (open bodies)*: SAI on the float near field, `pattern_max_nnz = 30`, `matrix_max_nnz = 40` at lambda/10 and
more on finer meshes ("Open surfaces" below); use GMRES restart >= 100. *CFIE (closed bodies)*: SAI (pattern 30) as default: 30 % fewer iterations
than unpreconditioned, 350 B/unknown, no serial triangular solves, robust on non-convex targets (the sphere is the best case for
CFIE); ILU(0) halves the iterations but needs a full copy of the near field (2 KB/unknown) and a serial apply (use `num_parts = 0`),
block-Jacobi on 0.25 lambda boxes does not help at all. For smooth convex CFIE bodies `none` is as fast overall (the SAI setup of
39 s at 1M equals ~20 matvecs). SAI setup builds a CSR copy of the near field (peak +3 GB at N = 1M).

### Open surfaces (EFIE, 2027-01-01)

`bench/bench_open.cpp`, GMRES(100), tol 1e-3, digits 3, one plane wave, 2 threads of a shared Xeon 2.1 GHz. Meshes from Gmsh; "3 GHz, lambda/20"
= 0.5 m plate at 3 GHz with that edge length. SAI p:q = pattern : matrix entries per row; "adaptive" = p is 1/12 of the near-field entries of
the row, 30..90, and q = 2p (`SAIOptions::adaptive_fill`, what `rka_solve` uses on open surfaces). Iterations:

| mesh | N | near nnz/row | SAI 30:40 (before) | SAI 60:80 | SAI 60:120 | SAI adaptive | ILU(0), shift 0.1j |
|---|---|---|---|---|---|---|---|
| plate 1.5 GHz, lambda/10 (theta 0) | 2,312 | 183 | 17 | 16 | - | as 30:40 | 17 |
| plate 1.5 GHz, lambda/20 (theta 0) | 8,982 | 708 | 171 | 25 | - | 31 (theta 40) | 23 |
| plate 1.5 GHz, lambda/30 (theta 40) | 19,512 | 1,523 | - | 76 | 79 | 42 | - |
| plate 0.75 GHz, lambda/40 (theta 40) | 8,633 | 2,148 | - | - | 83 | 38 | 37 |
| plate 3 GHz, lambda/10 (theta 0) | 8,982 | 189 | 22 | 21 | - | as 30:40 | 22 |
| plate 3 GHz, lambda/14 (theta 40) | 16,936 | 356 | 34 | - | 24 | 32 | - |
| plate 3 GHz, lambda/20 (theta 0) | 45,772 | 960 | **400, 1.6e-3** | 36 | - | 39 (theta 40) | 31 |
| plate 6 GHz, lambda/10 (theta 0) | 45,772 | 249 | 28 | - | - | as 30:40 | - |
| plate 3 GHz, lambda/10, one edge lambda/60 (theta 40) | 16,021 | 698 | **500, 5.2e-3** | 194 | 65 | 69 | 53 |
| plate 3 GHz with 2 mm slots and 8 mm holes (theta 40) | 10,364 | 576 | - | - | - | 89 | 41 |
| tube, open ends, 2 x 3 lambda (theta 30) | 6,606 | 205 | 39 | 37 | - | as 30:40 | 40 |
| dihedral 4 x 4 lambda (theta 45) | 11,004 | 194 | 28 | 28 | - | as 30:40 | 26 |
| cup, 3 lambda wide and deep, lambda/10 (theta 30) | 12,599 | 229 | 63 | 62 | - | as 30:40 | 61 |
| cup, lambda/20 (theta 30) | 49,479 | 897 | - | 81 | 79 | 81 | 69 |
| two 3 lambda plates, gap lambda/50 (theta 40) | 6,243 | 349 | - | - | **500, 1.3e-2** | **500, 7.7e-2** | 152 |
| two 3 lambda plates, gap lambda/200 (theta 40) | 6,243 | 349 | - | - | - | - | **300, 2.2e-3** |

* A pattern of 30 is enough at lambda/10; on finer meshes it covers too little of the near field and the iteration stalls. Restart 200
  instead of 100 made no difference with a longer pattern (refined edge, cup) and did not rescue the short one (171 -> 147 iterations).
* ILU(0) without a shift does not converge (0.75 after 300 iterations on the smallest plate); cut into one part per thread it needs 143
  iterations instead of 17. With the shift and one part it is the most robust one, but its solves are serial, its memory is that of the near field
  (528 MB against 33 MB for SAI at N = 45,772) and its setup took 30 s there. `rka_solve` therefore uses it only when SAI stalls.
* FGMRES with 10-20 inner GMRES steps on the near field (SAI 30:40 inside) needs fewer outer iterations (lambda/20, 3 GHz: 24-50) but more time than
  the longer SAI pattern, and stalls on the plate with the refined edge (500 iterations, 1.9e-3).
* The longer pattern costs setup time: 45 s instead of 3 s at N = 45,772, lambda/20 (2 threads), against 0.13 s per iteration.
* **Accuracy of close sheets.** Two plates lambda/50 apart form a cavity that amplifies the error of the product: with the default 0.25 lambda leaf
  boxes the RCS differs from LU by up to 1.3 dB although the residual is below 1e-3 (1 x 1 lambda plates, N = 850; dense GMRES: 0.05 dB; digits 5 with
  0.4 lambda leaf boxes: 0.01 dB). `rka_solve` marks results that needed the ILU(0), the application warns.

## Scaling (`bench_scaling`, CFIE, digits 3, 4 threads, GMRES(50) tol 1e-3, SAI(30) float, monostatic RCS vs Mie)

Sphere with mean edge ~ lambda/10 (`geodesic_sphere`, N = 30 F^2), 0.25 lambda leaf boxes, incidence from +z.

| N | ka | levels | near nnz/row | setup [s] | SAI [s] | matvec [s] | GMRES its | solve [s] | total [s] | peak RSS [GB] | operator [MiB] | RCS error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9,720 | 10.8 | 5 | 174 | 0.87 | 0.39 | 0.017 | 11 | 0.2 | 1.1 | 0.07 | 34 | -0.051 dB |
| 50,430 | 24.5 | 6 | 176 | 4.4 | 1.9 | 0.076 | 14 | 1.2 | 5.6 | 0.35 | 172 | +0.082 dB |
| 201,720 | 49.0 | 7 | 176 | 17.1 | 7.8 | 0.32 | 18 | 6.2 | 23 | 1.4 | 698 | +0.018 dB |
| 499,230 | 77.1 | 8 | 176 | 43.2 | 18.9 | 1.02 | 20 | 22 | 65 | 3.6 | 1,875 | -0.115 dB (-0.021 at tol 1e-4) |
| **1,004,670** | 109.4 | 9 | 176 | 90.7 | 39.2 | 1.995 | 23 | 50 | **141** | **7.22** | 3,795 | -0.193 dB (-0.026 at tol 1e-4, 32 its, 168 s) |

The RCS error at tol 1e-3 is the solver tolerance (it shrinks to 0.02-0.03 dB at tol 1e-4 with digits 3 or 5), not the MLFMA.
Matvec time grows ~ N log N (x4.5, x4.3, x3.1, x2.0 for N x5.2, x4, x2.5, x2). N = 1,004,670 details:

| level | edge [lambda] | L | samples/box | boxes | interaction-list entries |
|---|---|---|---|---|---|
| 2 | 16 | 196 | 77,618 | 32 | 576 |
| 3 | 8 | 105 | 22,472 | 80 | 3,512 |
| 4 | 4 | 58 | 6,962 | 344 | 15,816 |
| 5 | 2 | 33 | 2,312 | 1,424 | 68,496 |
| 6 | 1 | 21 | 968 | 5,624 | 263,232 |
| 7 | 0.5 | 13 | 392 | 21,728 | 985,680 |
| 8 (leaf) | 0.25 | 10 | 242 | 83,000 | 3,593,472 |

Setup stages (s): tree 0.14, leaf points 0.09, **near field 85.9**, translation tables 3.8, patterns 0.75. Matvec (s): near field SpMV
0.15, leaf aggregation 0.34, upward 0.34, translation 0.35, downward 0.45, leaf receive 0.36. The near-field assembly is the
setup bottleneck (4 threads, 177 M entries, ~1.9 us per entry and thread); everything else is < 6 s. The 1M run needs
no optimisation beyond the design choices above (float near field and patterns, patterns recomputed at the leaves, exact-size CSR).

## Build, tests, benchmarks

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --target rka_mlfma rka_mlfma_tests rka_mlfma_bench_scaling rka_mlfma_bench_rcs
    build/core/mlfma/rka_mlfma_tests                                  # 11 tests, ~15 s on 4 cores
    build/core/mlfma/rka_mlfma_bench_scaling --freq 183 --form cfie --precond sai   # N = 30 F^2 ; --freq 183 -> 1,004,670
    build/core/mlfma/rka_mlfma_bench_rcs --freq 42 --form cfie|efie                  # RCS vs Mie + preconditioner table
    build/core/mlfma/rka_mlfma_bench_open plate.msh 3 --runs sai:30:40/100,sai:30:40:0.0833:90/100,ilu0:0.1/100   # open surfaces

`bench_scaling` options: `--digits --tol --restart --maxit --threads --precond auto|none|jacobi|bj|ilu0|ilu0dd|sai --no-solve
--double-near --order --lbw --matvecs`. Both benchmarks include `core/mom/tests/mie.hpp`.

## Known limitations

* Accuracy floor ~3-6e-4 (digits 3-5) at 0.25 lambda boxes, 1e-3 for the flat-plate worst case; <= 0.2 lambda boxes are not
  recommended (clamped to 0.2; 7e-3 on the plate). See the error budget above.
* The octree is uniform in the leaf size (no adaptivity): strongly non-uniform meshes (very fine features) give a few very full leaf
  boxes (near-field blocks grow quadratically) - refine the leaf size or the mesh.
* Dense-mesh / low-frequency breakdown is not handled (leaf boxes smaller than ~0.2 lambda); the near field uses `fill_block`
  per leaf box (triangle pairs shared within a box row, but not across neighbouring boxes: ~1.5-2x redundant integrals).
* One right-hand side per `apply`; `apply` is not re-entrant. 32-bit storage indices in the near-field matrix (< 2.1e9 non-zeros).
* Junctions / dielectrics are not supported (same as core/mom).
