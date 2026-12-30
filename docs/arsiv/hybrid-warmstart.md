> **Araştırma notu, bağlayıcı değil.** 2026-12-14 tarihli çalışma kaydıdır; ürünün bugünkü davranışı için
> [KULLANIM_KILAVUZU.md](../KULLANIM_KILAVUZU.md) ve [muhendislik/](../muhendislik/README.md) belgelerine bakın.

# Hybrid "model + MLFMA to tolerance": how much Krylov work does a surrogate warm start save?

Branch `surrogate/hybrid-warmstart`. Tool: `surrogate/rka_surrogate/tools/warmstart_bench.py` (+ `surrogate/rka_surrogate/tools/zdump.cpp`,
test `surrogate/tests/test_warmstart_bench.py`).

## Summary

- The `solver.initial_guess` path works with the mini meshes. Rewriting the shard mesh (stored vertices and shared
  triangles) as OBJ gives a solve with the same triangles and RWG ordering (checked on every case). The LU reference
  reproduces the shard labels to 1e-6 dB and the stored coefficients to 6e-7. A model guess written with
  `export_guess` goes straight into `rka_solve`.
- The best model is `anchor_T256_long/s0`. Its surface-current error is 31.7 % mean and 30.2 % median over the bench
  excitations (32.0 / 32.8 % on the shard's stored-coefficient excitations). Used as the MLFMA initial guess, it saves
  **11 % of the matvecs at tol 1e-3 and 7 % at tol 1e-4** compared with a cold start. The previous-excitation warm start
  that the solver already has saves 8.5 % / 5.7 %, so the model adds only **+3 % / +1.6 %** on top of it. The sigma of
  every run agrees with the labels within 0.005-0.03 dB, so the warm start costs no accuracy.
- The shape of the error matters as much as its size. At the same 10 % current error, white noise saves 51 % of the
  iterations, but an error along the model's own error direction saves only 31 % (an error along the PO error
  direction saves 26 %). The model's error is the hard, smooth, standing-wave kind that Krylov removes slowly.
  Curves from synthetic noise therefore overstate the saving by a factor of about 2.
- The model-like (structured) error curve, pooled over 3 designs and 2 frequencies, is
  **iterations / cold iterations ≈ 1 + 0.33 log10(err)** at tol 1e-3, and 1 + 0.21 log10(err) at tol 1e-4 (rms 0.02).
  A 2x reduction of MLFMA iterations therefore needs a current error of about **3 % at tol 1e-3** and about **0.5 % at
  tol 1e-4**. The current model is at 30 %, so it is about 10x too inaccurate for that.
- The cheapest improvement is a residual least-squares combination of the model and the previous solution. It costs
  1 extra matvec and halves the guess error (31.7 % to 18.5 %), which gives 19.6 % / 13.5 % saved. However, it only
  helps where the previous excitation is close, which is not the case on the large profile (next point). PO is useless
  as a guess (80 % error, -6 to -8 %), and so is PO rescaled by its residual-optimal scalar. Rescaling the model by its
  residual-optimal scalar makes it worse (+4.8 % instead of +12.9 %).
- On the large profile, the built-in warm start is worth almost nothing. When the angle step is scaled to the large
  profile's k·L·Δφ (Δφ 6° on the mini at 3 GHz), the solver's previous-solution start gives +1 % / +0 %, against
  +12-22 % at Δφ = 2°. The model guess does not depend on the angle step and still gives +15 % / +9 % there.
  On the large profile, warm-start savings will therefore come only from model accuracy.

## Method

For each case (design, frequency, contiguous window of the shard's φ grid; θ = 90°, both polarisations), the tool does
the following:

1. It writes the mesh as stored in the shard and solves a reference with dense LU (`method mom`, `solver direct`,
   `save_coefficients: true`, `save_rwg: true`). It then checks the RWG ordering and the triangles against the shard,
   sigma against the labels, and the coefficients against the stored ones.
2. It builds a set of guesses, each an (Nexc, N) complex array written as a `solver.initial_guess` file:
   - `cold`: zeros. GMRES skips the x0 matvec and the built-in warm start is suppressed.
   - `builtin`: no guess file, so the solver uses its previous solution of the same polarisation when
     ||b - b_prev|| < 0.7 ||b||.
   - `po`: Galerkin PO projection.
   - `model`: the anchor_T256_long/s0 prediction, computed with the same code path as export_guess.
   - `model_first`: the model guess only for the first excitation of each polarisation, built-in warm start after that.
   - `model_rs` / `po_rs`: the guess scaled by the residual-optimal complex scalar (+1 matvec).
   - `ls_mp` / `ls_mpp`: residual least squares over {model, previous solution} and over {model, PO, previous
     solution} (+1 / +2 matvecs; Z·x_prev = b_prev is free).
   - `noise_XX`: truth plus XX % complex white noise.
   - `mdir_XX` / `podir_XX`: truth plus XX % along the model's or PO's own error direction, so the error has the
     model's structure at a controlled size.

   The residual quantities (r0 = ||b - Z g|| / ||b||, and the LS and rescaled variants) use the dense impedance
   matrix. `zdump.cpp` builds exactly the solver's operator from the same libraries and is compiled on the fly against
   the existing build tree.
3. It runs `rka_solve` with `method mlfma`: digits 3, 0.25 λ leaves, single-precision near field, GMRES(50), SAI
   preconditioner (`auto`), the same setup as the large profile, 1 thread. Dense GMRES (`method mom`, block-Jacobi)
   is run as a check. It records iterations, matvecs (iterations + x0 residual + restart and final true-residual
   checks + extra LS matvecs), seconds, final residual and sigma against the labels.

   Explicit guesses are deterministic, so they are solved once at tol 1e-4 and the tol 1e-3 count is read from the
   residual history. This was verified to be identical to a real tol 1e-3 run (model, 30 excitations, 0 difference).
   `builtin` and `model_first` depend on tol through x_prev and are run at both tolerances.

The current error is ||I_guess - I_true|| / ||I_true|| per excitation. Mean and median are reported over all
excitations of the window, and in brackets over the shard's stored-coefficient excitations only. Sigma RMS dB against
the labels is the secondary metric; here it only shows that every warm-started solve still converges to the right
answer.

Cases (N = 2922, 30 excitations each):

- A: test d000180 at 3 GHz, φ 60-88° (window step 2°), all variants, MLFMA and dense GMRES.
- B: ood d000200 at 3 GHz, same window.
- C: d000180 at 3 GHz, φ 30-114° with step 6° (stride 3: emulates the large profile's 1° step at 5x higher k·L).
- D: test d000181 at 2 GHz, φ 60-88°.

The total cost was about 75 min of single-thread CPU.

## Results

Pooled MLFMA results. "Cases" is the number of cases with that variant. Savings are matvec savings on the same cases.

| tol | variant | cases | current err mean / median % (stored) | r0 | its/exc | saving vs cold | vs builtin | sigma rms dB |
|---|---|---|---|---|---|---|---|---|
| 1e-3 | cold | 4 | 100 / 100 | 1.00 | 28.5 | 0 | -9.3 % | 0.005 |
| 1e-3 | builtin | 4 | 49.9 / 33.8 (51.6 / 34.2) | 0.48 | 25.1 | +8.5 % | 0 | 0.020 |
| 1e-3 | po | 1 | 80.6 / 81.1 | 0.81 | 29.6 | -8.0 % | -18 % | 0.003 |
| 1e-3 | **model** | 4 | **31.7 / 30.2 (32.0 / 32.8)** | 0.53 | 24.2 | **+11.1 %** | +2.9 % | 0.012 |
| 1e-3 | model_first | 4 | 45.4 / 33.4 | 0.45 | 24.8 | +9.4 % | +1.0 % | 0.021 |
| 1e-3 | model_rs | 1 | 37.1 / 36.4 | 0.44 | 24.8 | +4.8 % | -4.1 % | 0.005 |
| 1e-3 | ls_mp (+1 mv) | 4 | 18.5 / 14.4 (20.2 / 14.3) | 0.15 | 20.7 | +19.6 % | +12.2 % | 0.006 |
| 1e-3 | ls_mpp (+2 mv) | 1 | 15.5 / 15.0 | 0.12 | 20.1 | +17.7 % | +10.0 % | 0.008 |
| 1e-3 | noise 10 / 30 / 50 | 2/3/1 | 10 / 30 / 50 | 0.27 / 0.93 / 1.36 | 12.6 / 17.0 / 19.2 | +51 / +36 / +28 % | | |
| 1e-3 | mdir 10 / 30 / 50 | 2/3/1 | 10 / 30 / 50 | 0.15 / 0.52 / 0.77 | 18.7 / 24.0 / 25.6 | +31 / +12 / +6 % | | |
| 1e-3 | podir 10 / 30 / 50 | 1 | 10 / 30 / 50 | 0.10 / 0.30 / 0.51 | 19.7 / 25.0 / 27.3 | +26 / +8 / -0 % | | |
| 1e-4 | cold | 4 | 100 | 1.00 | 38.4 | 0 | -6.0 % | 0.005 |
| 1e-4 | builtin | 4 | 49.9 / 33.8 | 0.48 | 35.2 | +5.7 % | 0 | 0.006 |
| 1e-4 | **model** | 4 | **31.7 / 30.2** | 0.53 | 34.6 | **+7.2 %** | +1.6 % | 0.005 |
| 1e-4 | ls_mp | 4 | 18.5 / 14.4 | 0.15 | 31.1 | +13.5 % | +8.3 % | 0.006 |
| 1e-4 | noise 10 / 30 / 50 | | 10 / 30 / 50 | | 23.4 / 28.5 / 31.5 | +37 / +23 / +15 % | | |
| 1e-4 | mdir 10 / 30 / 50 | | 10 / 30 / 50 | | 30.3 / 34.5 / 36.1 | +19 / +7 / +3 % | | |

Iteration savings for each case (MLFMA, % of cold iterations):

| case | cold its (1e-3 / 1e-4) | builtin | model | model_first | ls_mp | mdir_30 | noise_30 |
|---|---|---|---|---|---|---|---|
| A d000180 3 GHz Δφ 2° | 28.2 / 38.2 | 12 / 9 | 17 / 11 | 14 / 9 | 29 / 20 | 18 / 11 | 40 / 26 |
| B d000200 (ood) 3 GHz Δφ 2° | 29.4 / 39.8 | 13 / 9 | 12 / 8 | 15 / 9 | 29 / 20 | 13 / 8 | 40 / 25 |
| C d000180 3 GHz Δφ 6° | 28.6 / 38.1 | 1 / 0 | 15 / 9 | 2 / 1 | 16 / 11 | | |
| D d000181 2 GHz Δφ 2° | 27.9 / 37.3 | 22 / 15 | 16 / 11 | 23 / 16 | 35 / 25 | 17 / 12 | 40 / 27 |

Dense GMRES check (case A; block-Jacobi preconditioner, so more iterations), savings vs cold at tol 1e-3 / 1e-4:
model +13.1 % / +8.6 %, builtin +8.2 % / +5.1 %, PO -3.6 % / -2.4 %. These match the MLFMA numbers, so the result
does not depend on the operator.

Observations:

- **Convergence is close to linear.** The cold MLFMA residual drops 0.34 decades in the first iteration and then about
  0.09 decades per iteration (about 11 iterations per decade) down to 1e-4. A guess therefore saves roughly
  (decades of error it removes) x (iterations per decade). For structured errors this count is lower than r0 suggests,
  because the error that remains is concentrated in the slow modes.
- **r0 is a poor predictor; the current error with the model's structure is a good one.** White noise at 10 % has a
  larger r0 (0.27) than mdir_10 (0.15) but saves twice as much: the SAI preconditioner removes local, high-frequency
  error in a few iterations. The model's own result (31.7 % error) sits exactly on the mdir curve (mdir_30: 12-18 %,
  model: 12-17 % for each case), so the mdir curve is the right yardstick for "what will a better model buy".
- Rescaling by the residual-optimal scalar lowers r0 but raises the current error and the iterations. A residual-only
  criterion is the wrong objective for picking a guess.
- Model inference costs 0.4 s for 30 excitations on 1 CPU thread at N = 2.9k, which is less than the time of one MLFMA
  iteration per excitation. On a GPU at N = 66k it is negligible compared with MLFMA solve time.

## Extrapolation to the large profile (N ≈ 66k, 10-15 GHz, Δφ = 1°)

- **Electrical size.** The large mesh (N = 66.5k at 2 mm) has about the same surface area as the mini mesh
  (2922 at 10 mm; ratio 0.9), so k·L is 3.3-5x larger (10-15 GHz against 3 GHz). A 1° step on the large profile
  therefore corresponds to a 3.3-5° step on the mini at 3 GHz. Case C (6°) and case A (2°) bracket it. Expect the
  built-in warm start to give **0-5 %** at large instead of 8-12 %; the 0.7 ||b|| switch already turns it off for most
  steps there. `ls_mp` falls back to roughly the `model` result, because the previous solution adds nothing.
- **Iterations.** budget.py assumes about 3.5 x the sphere count, roughly 50 iterations per excitation at tol 1e-3
  (the pilot run measures it). Setup is amortised over 362 excitations per frequency and is about 0.3 % of the
  frequency's cost. Iteration savings therefore turn almost 1:1 into wall-time savings, which is not true on the mini,
  where setup is 4-12 s against 30-80 s of solves.
- **Required accuracy.** Suppose convergence stays roughly linear, with more iterations but proportionally more per
  decade. Then the fraction saved depends only on the guess error, not on N:
  `its / its_cold ≈ 1 + b·log10(err)`, with b ≈ 0.33 at tol 1e-3 and b ≈ 0.21 at tol 1e-4 (measured; structured
  error).

  | current error of the model (structured) | 30 % (today) | 10 % | 5 % | 3 % | 1 % |
  |---|---|---|---|---|---|
  | MLFMA iterations saved, tol 1e-3 | 12-17 % | 31-37 % | ~43 % | ~50 % (2x) | ~66 % |
  | MLFMA iterations saved, tol 1e-4 | 7-11 % | 19-24 % | ~27 % | ~32 % | ~42 % |

  A 2x reduction needs a current error of about 3 % at tol 1e-3 and about 0.5 % at tol 1e-4. Values beyond the
  measured 10 % point are log-linear extrapolations. The large problem's slow modes (resonances of the aircraft at
  ka ≈ 50-100) are exactly the error the model misses, so the large profile will more likely do worse than this than
  better.
- **Is warm start alone worth it?** As a cost saver, at today's 30 % error: no. It cuts about 12 % of tol 1e-3 work
  and about 7 % of tol 1e-4 work. It costs nothing and never hurts, though (no variant with model information was
  slower than cold), so it should stay on in the hybrid by default. The large savings in the hybrid come from
  replacing whole solves: predicted excitations, frequencies and designs routed by the error estimate. They do not
  come from warm starts.

## Next steps (GPU / TRUBA)

The current error must drop from 30 % to under 10 % before warm starts matter. That is the training-length and
standing-wave problem, owned by the other topics. Re-measure as soon as a better model exists:

```bash
# CPU (mini, about 25 min single-thread per full case; the reduced variant set takes about 10 min)
OMP_NUM_THREADS=1 PYTHONPATH=surrogate:python python -m rka_surrogate.tools.warmstart_bench \
  --shard mini.h5 --designs d000180 d000200 --freq-index 2 --phi 30:45 \
  --run <new_run>/s0 --out bench_ws --methods mlfma --levels 0.1 0.3 \
  --variants cold model model_first ls_mp mdir_10 mdir_30
python -m rka_surrogate.tools.warmstart_bench --out bench_ws --summarize --shard mini.h5

# TRUBA, large profile (after the pilot; LU and Z are impossible at 66k -> MLFMA reference, no dense matrix)
python -m rka_surrogate.tools.warmstart_bench --shard large_pilot.h5 --designs <id> --freq-index 4 --phi 30:40 \
  --run <large_model_run> --out ws_large --methods mlfma --tols 1e-3 --threads 20 \
  --no-dense-matrix --reference mlfma --reference-tol 1e-4 --levels 0.1 0.3 \
  --variants cold model mdir_10 mdir_30 noise_30
```

The large-profile run measures b directly: cold iterations against `model` / `mdir_*` at the real k·L. The reference
accuracy is limited by MLFMA digits 3 (about 1e-3 relative in the coefficients). That is fine for errors of 10 % or
more.

A cheap solver-side improvement for the hybrid would be for `rka_solve` to take several guess vectors per excitation
(model, previous solution, neighbours in frequency) and form the residual-LS combination itself, at k matvecs. On the
mini this was worth +8 points (`ls_mp` against `model`) at Δφ 2°. At the large profile's step it is worth little, unless
frequency neighbours are used: solved neighbours at 0.625 GHz spacing have not been measured.

## Reproduction

```bash
cd surrogate
OMP_NUM_THREADS=1 RKA_SOLVER_PATH=<build>/apps/rka_solve/rka_solve python -m rka_surrogate.tools.warmstart_bench \
  --shard mini.h5 --designs d000180 --freq-index 2 --phi 30:45 --run anchor_T256_long/s0 --out main --all-tol-variants model
# B: --designs d000200 --methods mlfma --levels 0.1 0.3 --variants cold model model_first ls_mp mdir_10 mdir_30 noise_10 noise_30
# C: --designs d000180 --phi 15:60:3 --methods mlfma --levels --variants cold model model_first ls_mp
# D: --designs d000181 --freq-index 0 --methods mlfma --levels 0.3 --variants cold model model_first ls_mp mdir_30 noise_30
```

Records (one JSON line per run, per-excitation arrays including residual histories) and summary tables:
`<out>/records.jsonl`, `<out>/summary.md`.
