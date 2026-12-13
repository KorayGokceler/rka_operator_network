# Frequency axis of the hybrid (MLFMA at some frequencies + model for the rest)

Branch `surrogate/freq-hybrid`. Code: `surrogate/rka_surrogate/freqhybrid.py` (tests `surrogate/tests/test_freqhybrid.py`),
held-out-frequency sweep `surrogate/configs/sweeps/freqgen.yaml`.

**Primary metric: surface-current error** = `||I_pred - I_true||_2 / ||I_true||_2` of the RWG coefficients per
excitation, mean / median over the stored-coefficient excitations, in %. (The phase factor `exp(-jk khat.c_n)` has unit
modulus, so this equals the relative error of the phase-extracted envelope.) Secondary: sigma RMS dB (co-polar,
> -80 dBsm), on the 46 stored-coefficient excitations (`sigma46`) and, where the method gives sigma directly, on all
182 excitations (`sigma182`).

## 1. How frequency enters the model

* Geometry features are scale free (lengths / L, L = half bounding-box diagonal); frequency enters only through
  `kL` and `k`:
  * `FrequencyEmbedding(kL)` = MLP of [log kL, kL/100, sin/cos(om_j log kL)], om_j = 0.5 * 2^j, j = 0..5 -> FiLM on every
    trunk block and in the excitation conditioning;
  * wavelength-scaled RFF of the token positions (x / lambda at scales 0.5 and 2), derived features
    log1p(d_sharp L/lambda), log1p(len L/lambda), log1p(sqrt support L/lambda), log kL;
  * exact physics in k: incident phase `exp(-jk khat.c)` (phase extraction), PO residual (frequency-free amplitude),
    exact far-field integral.
* So the model is a continuous function of kL and can be queried at any frequency. Caveat: the highest Fourier term of
  the kL embedding has om = 16 in log kL. On mini (3 training frequencies, log kL spacing 0.22) that term is
  aliased (3.6 rad per training step); between training frequencies it can wiggle. On the large profile (9 frequencies,
  log-spacing 0.05) it is well sampled (0.8 rad per step).
* Electrical size: mini and the PRIME large profile are the SAME physical size (scale 0.0155, L = 0.165 m).
  Mini kL = 6.9 / 8.6 / 10.4 (2 / 2.5 / 3 GHz); large kL = 34.7 ... 52.0 (10 ... 15 GHz). The residual phases of the
  envelope change with k * path length, i.e. with Delta f in GHz for the same body: the mini 1 GHz gap (Delta kL = 3.5)
  lies between one large-profile step (0.625 GHz, Delta kL = 2.2) and "every other frequency" (1.25 GHz, Delta kL = 4.4).

## 2. Frequency-hybrid baselines with exact solutions (mini, 20 test designs)

`python -m rka_surrogate.freqhybrid study --shard mini.h5 --splits test --setups 1:0,2 2:0,1 ... --runs long=<anchor_T256_long/s0> T256s0=<anchor_T256/s0> T256s1=<anchor_T256/s1>`

Models: `long` = anchor_T256_long (12k steps, best), `T256` = anchor_T256 (4k steps, 2 seeds); all trained on the
3 frequencies of the 160 training designs (the test designs are unseen). "modelcorr" = residual base:
`I~(f) = I~_model(f) + interp_f'(I~_true - I~_model)` over the solved frequencies f' (envelope or sigma dB).

### Interpolation: 2.5 GHz from exact solutions at 2 and 3 GHz

| variant | current mean / median % | sigma46 dB | sigma182 dB |
|---|---|---|---|
| model `long` alone | 32.0 / 32.7 | 1.28 | **1.13** |
| model `long` + linearly interpolated residual (envelope) | **25.3 / 24.8** | 2.19 | – |
| model `long` + interpolated residual (sigma dB) | – | – | 1.33 |
| envelope interpolation, magnitude/phase | 30.7 / 30.5 | 5.13 | – |
| envelope interpolation, linear complex | 32.6 / 32.1 | 5.82 | – |
| nearest solved frequency (envelope copy) | 45.6 / 41.3 | 6.32 | – |
| raw coefficients interpolated (no phase extraction) | 73.3 / 77.6 | 8.03 | – |
| sigma dB interpolated / F interpolated | – | – | 5.62 / 7.92 |
| model `T256` alone (s0 / s1) | 42.7 / 43.7 (mean) | 1.74 / 1.69 | 1.57 / 1.72 |
| model `T256` + interpolated residual (envelope) | 30.9 / 31.1 (mean) | 2.8 / 3.3 | – |

### Extrapolation up: 3 GHz from exact solutions at 2 and 2.5 GHz

| variant | current mean / median % | sigma46 dB | sigma182 dB |
|---|---|---|---|
| model `long` alone | 34.8 / 35.5 | **1.12** | **1.19** |
| model `long` + residual of the nearest solved frequency | **33.0 / 32.4** | 2.73 | – |
| model `long` + residual (sigma dB, nearest) | – | – | 1.62 |
| model `long` + linearly EXTRAPOLATED residual | 51.4 / 49.9 | 4.11 | – |
| nearest solved frequency (envelope copy) | 45.7 / 46.6 | 4.18 | – |
| envelope extrapolation, linear | 66.1 / 64.0 | 6.14 | – |
| raw coefficients extrapolated | 149 / 162 | 8.82 | – |
| model `T256` alone (s0 / s1) | 44.4 / 45.6 (mean) | 1.33 / 1.52 | 1.46 / 1.65 |
| model `T256` + nearest residual | 40.2 / 40.7 (mean) | 3.7 | – |

### Smoothness of the envelope in frequency

| | envelope corr. to target | raw-coefficient corr. | corr. of model errors (long / T256) |
|---|---|---|---|
| mini, 2 & 3 GHz -> 2.5 GHz | 0.91 | 0.79 | 0.64 / 0.70 |
| mini, 2 & 2.5 GHz -> 3 GHz | 0.87 | 0.63 | 0.50 / 0.57 |
| PRIME large mesh, 10 <-> 15 GHz (10 exc., MLFMA) | 0.90 | 0.23 | – |

(corr = |<a, b>| / (|a| |b|) per excitation, averaged.) Phase extraction makes the envelope far more stable than the raw
coefficients, but the remaining ~30-45 % is exactly the part that radiates: copying the 10 GHz PRIME solution to
15 GHz gives 43-47 % current error and 5-7 dB sigma error.

**Findings.**
1. Pure frequency interpolation of solved envelopes is NOT a substitute for the model at these spacings: its current
   error equals the model's (~31-33 %) but its sigma error is 4-5x worse (5-6 dB vs 1.1-1.3 dB). Linear extrapolation
   is worse than copying the nearest frequency.
2. The residual base (model + interpolated residual of the solved neighbours) is the best current predictor:
   -21 % relative for the best model (32.0 -> 25.3 %), -28 % for the weaker models (43 -> 31 %) when interpolating;
   when extrapolating only the nearest residual helps a little (34.8 -> 33.0 %), an extrapolated residual hurts.
   In sigma it is always worse than the model alone (the transferred residual is only 0.5-0.7 correlated with the
   true residual, and the uncorrelated part radiates).
3. The better the model, the less the neighbours add (residual correlation 0.64 for `long` vs 0.70 for `T256`).

## 3. MLFMA cost per frequency (measured)

rka_solve MLFMA on the large-profile mesh (PRIME, ONE mesh, 2 mm = lambda/10 at 15 GHz, N = 66,474, CFIE, digits 3,
leaf 0.25 lambda, GMRES(50) tol 1e-3, SAI, 4 threads, 10 excitations theta = 90 deg):

| | 10 GHz | 15 GHz |
|---|---|---|
| s / excitation | 8.82 | 6.67 |
| GMRES iterations (mean) | 59.6 | 53.9 |
| setup s | 23.6 | 19.0 |
| octree levels | 6 | 7 |
| operator memory / peak GB | 1.56 / 3.22 | 0.81 / 1.67 |

On a FIXED mesh the LOW frequency is the expensive one (0.25 lambda leaf boxes are larger in metres -> more near-field
pairs; the mesh is over-resolved at 10 GHz -> more iterations). The premise "MLFMA cost grows strongly with frequency"
holds for a mesh refined with frequency, not for the large profile. Per design (362 exc., linear in f between the two
measurements, `python -m rka_surrogate.freqhybrid cost`): 0.89, 0.87, 0.84, 0.81, 0.78, 0.76, 0.73, 0.70, 0.68 h at
10.0 ... 15.0 GHz (7.1 h in total, 4 threads).

| plan (MLFMA frequencies, of 9) | MLFMA cost | saved |
|---|---|---|
| all | 1.00 | 0 |
| every other (0, 2, 4, 6, 8) | 0.56 | 44 % |
| 0, 4, 8 | 0.33 | 67 % |
| highest three (6, 7, 8) | 0.30 | 70 % |
| lowest three (0, 1, 2) | 0.37 | 63 % |
| one (8) / one (0) | 0.10 / 0.13 | 90 / 87 % |

The saving is essentially proportional to the number of frequencies skipped (the spread between frequencies is only
1.3x); which frequencies to solve should be decided by accuracy, not cost.

## 4. Recommendation for the large profile (preliminary, see open items)

* Do not interpolate MLFMA solutions in frequency on their own; even one large-profile step (Delta kL = 2.2) is
  comparable to the mini gap where interpolation already fails in sigma.
* Model at all 9 frequencies; if MLFMA is spent on some frequencies of a design, use them as a residual base for the
  neighbours in between (interpolated residual, never extrapolated; nearest residual at the band edges). Mini
  analogue: every other frequency solved -> 44 % MLFMA saved, current error of the model-predicted frequencies -21 %
  relative to the model alone. For sigma-only use, the model alone is better than any correction.
* Choose the solved frequencies by where the model is worst / the routing error predictor says so; cost is nearly
  flat across the band.

## 5. Held-out-frequency training and unseen frequencies inside the band (in progress)

* `freqgen.yaml` variants `hold_f1` (train on 2 + 3 GHz, 2.5 GHz unseen) and `hold_f2` (train on 2 + 2.5 GHz) at the
  anchor_T256 budget (4000 steps, CPU, 1 thread); compare with anchor_T256 s0 / s1 trained on all three frequencies
  (current 42.7 / 43.7 % at 2.5 GHz on test; sigma test RMS per frequency 1.59/1.57/1.46 and 1.62/1.72/1.65 dB).
  `hold_f0` (2 GHz held out) was stopped to save CPU (machine overloaded).
* Fine frequency grid: test designs d000180-d000182 solved by dense MoM at 17 frequencies 2.0 ... 3.0 GHz step
  0.0625 GHz (14 frequencies the model never saw in training), `python -m rka_surrogate.freqhybrid gaps`.

Results: see the update below (to be filled in when the runs finish).

## GPU / TRUBA commands

```
# held-out frequencies on the large profile (train on 5 of 9, evaluate on all 9)
python -m rka_surrogate.sweep --sweep surrogate/configs/sweeps/freqgen.yaml --shards "<large>/*.h5" \
    --out sweeps/freqgen_large --skip-eval --only hold_f1 \
    --override data.freq_indices=[0,2,4,6,8] train.max_steps=20000
python -m rka_surrogate.freqhybrid model-eval --runs sweeps/freqgen_large/hold_f1/s0 <all-freq run> \
    --shard <large shard> --splits val test --out freqgen_large_eval.json
# residual base / interpolation on the large profile (19 stored-coefficient excitations per frequency)
python -m rka_surrogate.freqhybrid study --shard <large shard> --splits test \
    --setups 1:0,2 3:2,4 5:4,6 7:6,8 4:3 8:7 --runs best=<run> --out freq_study_large.json
```
