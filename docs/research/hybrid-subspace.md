> **Araştırma notu, bağlayıcı değil.** 2026-12-14 tarihli çalışma kaydıdır; ürünün bugünkü davranışı için
> [KULLANIM_KILAVUZU.md](../KULLANIM_KILAVUZU.md) ve [muhendislik/](../muhendislik/README.md) belgelerine bakın.

# Hybrid "solve k of M excitations, reconstruct the rest": the non-learned baseline the surrogate must beat

Branch `surrogate/hybrid-subspace`. Code: `surrogate/rka_surrogate/tools/subspace_hybrid.py` (study + production
`select` / `reconstruct`), `surrogate/tests/test_subspace_hybrid.py`; solver side: rka_solve operator outputs
(`outputs.save_rhs`, `outputs.apply_operator`, `solver.type: "none"`, docs/contracts/solver_cli.md,
result_hdf5.md; test `tests/integration/test_rka_solve.py::test_operator_outputs`).

## Question

At one frequency the M monostatic excitations of a phi sweep share one operator Z. If only k of them are solved
exactly (MLFMA), how well can the other M - k be reconstructed (a) without any learning, (b) with the surrogate,
(c) with both? Which curve "fraction solved exactly vs. error" must the surrogate beat, and what does it mean for
the large profile (362 excitations / frequency, phi step 1 deg, 10-15 GHz)?

## Key fact

X = V Z^-T: the solutions of all excitations are the image of the right-hand sides under one fixed linear map. So the
solution matrix has exactly the numerical rank of the RHS matrix V (M x N), and if the RHS of the exactly solved
subset S spans v_e (v_e ~ V_S^T c), then x_e = X_S^T c with error <= cond(Z)-amplified residual. V needs NO solve
(plane-wave testing integrals; rka_solve `save_rhs`), its rank depends only on the body in wavelengths and the angle
range, and it is band-limited in phi (rank does not grow when the phi step is refined from 2 to 1 deg).
Reconstruction "proj-exact" = least squares in span{v_j, j in S}, zero extra operator applications.

## Setup (measured, CPU, mini benchmark)

- Designs d000180, d000181 (test split) x 2 / 2.5 / 3 GHz = 6 items, N = 2922, M = 182 (91 phi x 2 pol), CFIE.
  Reference: all 182 excitations re-solved with rka_solve (dense MoM + LU; the shard stores only 46), plus the RHS
  and the dense Z (`apply_operator` on the identity). Checks: max ||Z x - v|| / ||v|| = 2e-15; sigma from
  farfield.py vs. the solver's = 1e-6 dB RMS; RWG ordering identical to the shard.
- Exact set: k phi angles per polarisation, uniform incl. both ends, both polarisations at each angle (2k solves;
  "exact fraction" = 2k / 182). `QR` variants pick the same count by pivoted QR of V (no solve needed).
- Metrics (both pooled over the 6 items): PRIMARY surface-current error = per-excitation ||I - I_ref|| / ||I_ref|| on
  the RWG coefficients, mean (median) in % over the reconstructed excitations; SECONDARY sigma RMS dB (co-polar,
  > -80 dBsm, as evaluate.py) over all 182 excitations (exact ones error-free).
- Model: anchor_T256_long/s0 (`predict_coefficients`), PO: Galerkin PO (physics.py).
- "Z-applies / exc" = operator applications (one MLFMA matvec each) per excitation on top of the exact solves; an
  MLFMA GMRES solve of the large profile costs ~50-60 matvecs (budget.py: ~15 sphere iterations x 3.5, x1.25).

Methods: `interp-*` = interpolation in phi of the phase-extracted envelope (linear / cubic not-a-knot / trig =
least-squares Fourier series, period 360 deg; `linear-raw` without phase extraction); `proj-exact` (+ `QR`);
`proj-exact+X` = minimal residual ||Z x - v_e|| over span{exact solutions, X_e}, X = interp result, phase-shifted
envelopes of the nearest exact angles (`shifted`, 4 vectors), model prediction (`model`), model + PO,
`modelall` / `poall` = the predictions of all targets as one shared basis; `model+exact-correction` = x = y_model +
X_S c (model kept with weight 1, exact solutions correct it); `gmresN-from-X` = N unpreconditioned GMRES steps from
the warm start X (N+1 applies).

RESULTS_PLACEHOLDER
