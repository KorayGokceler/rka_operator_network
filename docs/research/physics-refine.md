> **Araştırma notu, bağlayıcı değil.** 2026-12-14 tarihli çalışma kaydıdır; ürünün bugünkü davranışı için
> [KULLANIM_KILAVUZU.md](../KULLANIM_KILAVUZU.md) ve [muhendislik/](../muhendislik/README.md) belgelerine bakın.

# Physics refinement dial: model guess + a fixed, small number of MLFMA/GMRES iterations

Question: between "model only" (free, ~35 % current error) and "full MLFMA" (tol 1e-3, ~0.3 % current error), how
accurate is the surface current (primary metric: per-excitation relative L2 error of the RWG coefficients,
||I - I_true|| / ||I_true||) and sigma (secondary: RMS dB, co-polar, > -80 dBsm) after spending only m solver
iterations from the model prediction? How many iterations reach the owner's target of <= 10 % (and 5 %) current
error, and what does that cost relative to a full solve?

## Method

Tool: `python -m rka_surrogate.tools.refine_bench` (surrogate/rka_surrogate/tools/refine_bench.py, test
surrogate/tests/test_refine_bench.py). For each design (shard mesh written as OBJ; the solver's RWG ordering is
checked to equal the shard's):

* reference: dense MoM + LU on the same excitations (reproduces the shard sigma labels to 0.0000 dB);
* starts x0: `model` (anchor_T256_long/s0, `predict_coefficients` = what export_guess writes), `cold` (zero),
  `po` (Galerkin projection of the physical-optics current);
* for every m: one `rka_solve` run with `solver.initial_guess` = x0, `max_iter` = m, `tol` = 1e-14 (unreachable),
  restart >= m, i.e. exactly the m-th GMRES iterate; method `mlfma` (digits 3, SAI preconditioner = the large-profile
  setting; formulation auto = CFIE for these closed bodies); m = 0 is the start itself (far field from the exact
  RWG far-field integral, verified against the solver's in the test);
* also the full solve to tol 1e-3 from each start (iterations = cost of "full MLFMA").

No C++ change was needed: `max_iter` + an unreachable `tol` gives the fixed budget, and a non-converged excitation
is still written (with a warning). Matvecs of a refinement = m (+1 for the initial residual of a non-zero start).

Data: mini benchmark (N = 2922, stand-in aircraft), 3 GHz (kL = 14.6, the hardest of the 3 frequencies), every 6th
phi (16 angles x 2 polarizations = 32 excitations per design), test designs d000180, d000183 and OOD designs
d000200, d000203. Load on the shared machine was 20-30 on 4 cores, so the timings below are not used; the cost is
counted in iterations (= matvecs), which is what dominates MLFMA time (see "Cost").

RESULTS_PLACEHOLDER
