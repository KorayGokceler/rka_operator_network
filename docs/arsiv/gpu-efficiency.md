> **Araştırma notu, bağlayıcı değil.** 2026-12-14 tarihli çalışma kaydıdır; ürünün bugünkü davranışı için
> [KULLANIM_KILAVUZU.md](../KULLANIM_KILAVUZU.md) ve [muhendislik/](../muhendislik/README.md) belgelerine bakın.

# GPU efficiency: training and inference at the large profile (N ≈ 66k) and at N ≈ 1M on a 16–24 GB GPU

Branch `surrogate/gpu-efficiency`. Goal: since **more training steps win** (minibench: 12k steps beat every architecture
change at 6k), make a training step at the large profile (N ≈ 66.5k RWGs, 9 frequencies 10–15 GHz, 362 excitations per
frequency) as cheap as possible on a T4 16 GB (no bf16) / L4, A10, RTX 4090 24 GB (bf16), keep it numerically safe, and
extend the cost model to N ≈ 1M.

No GPU was available: all numbers below come from (a) CPU runs of the real code and (b) a **trace-based roofline model**
(`rka_surrogate/gpu_cost.py`). Treat the predicted GPU times as ±2x until `surrogate/rka_surrogate/tools/gpu_profile.py` has been run on the real
GPU (commands in §7).

## 1. Result in one paragraph

Memory is not the constraint (66k: peak ≈ 0.3–0.6 GB per design; 1M, T = 124k, training with checkpointing + bf16:
≤ 6.3 GB analytic bound). At the large profile a step is **memory-bandwidth and kernel-launch bound**, not FLOP bound.
Three exact rewrites plus a data-pipeline cache cut the predicted step from ~114 ms (fp32, launch bound) to
~48–50 ms (T4 fp16 / L4 bf16) and 26 ms (A10) at E = 8 (2.3–4.4x). The big wins were (1) precomputing the farthest-point
anchors once per design (8.7k of 10.9k kernel launches per step were the FPS loop), (2) a fused local message passing
(−35 % FLOPs, −16 % bytes), (3) bf16/fp16 autocast (which **crashed before this branch** and had a phase-precision bug in
the RFF input encoding). Predicted for the configs: **gpu16 (T4, fp16): ~0.19 s/step (B = 2 × E = 32) → ~18k steps/h;
gpu24: ~0.20 s (L4) / 0.10 s (A10) / 0.065 s (4090) → 18k / 35k / 55k steps/h.** The 12k-step mini result would take
< 1 h on any of them; 60k steps ≈ 1.7 h on an A10. Inference of a full 362-excitation sweep: ≈ 0.4–0.9 ms per excitation
at N = 66k (≈ 2000–4000x faster than one MLFMA solve at 1.7 s wall / 20 threads) and ≈ 6–14 ms per excitation at N = 1M
(MLFMA ≈ 50 s/exc → ≈ 4000x).

## 2. Audit of the hot paths

| path | finding | action |
|---|---|---|
| `train.precision = bf16-mixed / 16-mixed` | **crashed**: `index_add_` in `LocalMessagePassing` got a bf16 source into an fp32 buffer | fixed (sum in fp32) |
| `RandomFourierFeatures` (`x @ B`) | under autocast the projection ran in bf16; it is a phase (wavelength bank: \|Bx\| ~ 10²–10³ rad at kL 150–300) → bf16 error ~1 rad | pinned to fp32 (no-op in fp32 runs) |
| `LinearAttention` (galerkin) | key factor φ(k)·w with w ~ 1/T = 1.5e-5 at T = 66k: fp16 subnormal | reductions in fp32 under autocast |
| far field (`farfield._chunk_nvec`), phase extraction | already fp32 inside `autocast(enabled=False)` in `forward`; **not** in `predict_coefficients` (export_guess / inference) | coefficient function always runs in fp32 |
| xattn per-RWG MLP | ran in fp32 even under autocast (inside the fp32 far-field section) | MLP re-enters the outer autocast; geometry/output fp32 |
| `anchor_context` → `batched_fps` | 256–2048 sequential iterations × ~8 kernels **every step**, deterministic per design | `data.anchors`: computed once per design in the data pipeline (`backbones.precompute_anchors`) |
| `LocalMessagePassing` | Linear over the (E = 8T, 2D+5) edge concat + Linear(D,D) on every edge; the largest FLOP and byte item of the trunk | `model.fused_mp`: per-node projections gathered on edges; 2nd Linear after the mean (exact) |
| excitation head | FiLM output (B,E,T,D) + concat (B,E,T,D+11) materialised (and saved for backward) per excitation chunk | `model.fused_head`: one (T,D)×(D,E·H) bmm with (1+g)-scaled weights (exact) |
| anchor attention | `F.scaled_dot_product_attention` with a float log-mass bias → memory-efficient kernel on GPU (flash takes no mask); cost O(T·A·D) is < 15 % of a step | kept |
| far-field chunk | ~8 elementwise passes over B·E·chunk·Q elements (arg, cos, sin, 4 products, reductions) | `model.compile`: torch.compile fuses it (CPU inductor: **3.3x** fwd+bwd on a 16×4096×12 chunk) |
| `rwg_quadrature` | rebuilt in fp64 every forward (static per design); ~1.2 kB/RWG transient | kept (< 2 % of a step; 1.15 GB transient at 1M is noted in the memory model) |
| dataloader | `pin_memory` off, `num_workers` 0; ~6 MB/item at 66k (~90 MB at 1M) | `data.pin_memory`, `data.prefetch_factor`; configs use 2 workers |
| matmul precision | fp32 matmuls without TF32 on Ampere/Ada | `train.matmul_precision: high` |

All new options are off by default (`base.yaml` runs are bit-for-bit as before, except that bf16/fp16 runs no longer
crash). Equivalence tests: `surrogate/tests/test_gpu_efficiency.py`.

## 3. Mixed precision: is bf16 / fp16 safe?

**Far-field phase** (`surrogate/rka_surrogate/tools/precision_check.py --phase-check`, synthetic sphere N = 66k, 8 excitations, positions rounded
to the dtype, relative error of F vs fp64):

| kL | max phase [rad] | fp32 F rel. err | bf16 | fp16 |
|---|---|---|---|---|
| 150 | 87 | 1.8e-6 (3e-5 dB) | 4.3e-2 (0.38 dB max) | 1.1e-2 (0.19 dB) |
| 300 | 173 | 3.9e-6 (4e-5 dB) | **0.24 (2.1 dB max)** | 1.8e-2 (0.19 dB) |

→ fp32 is exact enough everywhere; anything that is a phase (far field, phase extraction, RFF, RoPE angles) must never run
in half precision. The model now guarantees this (tests: `test_untrained_model_far_field_is_fp32_under_autocast`,
`test_rff_projection_is_fp32_under_autocast`).

**Network under autocast** (`compare_precisions`: same weights and batch, fp32 vs autocast forward + backward):

| case | precision | σ dB diff mean / max | coefficient rel. L2 change mean / max | grad cosine / rel. L2 | loss fp32 → amp |
|---|---|---|---|---|---|
| mini, trained `anchor_T256_long` (kL 10–15), before the RFF fix | bf16 | 0.033 / 0.32 | – | 0.9995 / 3.8 % | 0.13847 → 0.13746 |
| mini, trained, after | bf16 | 0.022 / 0.11 | 0.32 % / 0.42 % | 0.9998 / 2.1 % | 0.13847 → 0.13841 |
| mini, trained, after | fp16 | 0.003 / 0.020 | 0.04 % / 0.05 % | 1.0000 / 0.45 % | 0.13847 → 0.13844 |
| synthetic N = 66k, T = 8k, kL 163, random head, old RFF | bf16 | 0.026 / 0.36 | 0.11 % / 0.13 % | 0.9959 / 24 % | 0.05388 → 0.05364 |
| same, RFF fix | bf16 | 0.016 / 0.22 | 0.09 % / 0.11 % | 0.9987 / 15 % | 0.05388 → 0.05374 |
| same, RFF fix | fp16 | 0.001 / 0.008 | 0.01 % / 0.02 % | 0.9999 / 1.6 % | 0.05388 → 0.05389 |
| synthetic N = 66k, kL 300, RFF fix | bf16 | 0.008 / 0.03 | 0.10 % / 0.12 % | 0.9990 / 6 % | 0.05791 → 0.05790 |
| same | fp16 | 0.001 / 0.004 | 0.01 % / 0.02 % | 0.9985 / 5.6 % | 0.05791 → 0.05791 |

The change of the predicted RWG coefficients (the primary metric) is ≤ 0.4 % relative L2 in bf16 and ≤ 0.05 % in fp16,
i.e. 100x below the model's current coefficient error (32–44 % on the mini test design); σ changes by ≤ 0.02 dB on
average. bf16 gradients are noisier (cosine ≥ 0.996 to fp32), as usual for bf16 training. **Use bf16 where the hardware
has it (no loss scaling, no overflow risk); fp16 + GradScaler on the T4** (more mantissa, the values here are far from
the fp16 range limits once the linear-attention reduction runs in fp32).

## 4. The trace-based cost model (`gpu_cost.py`)

One training step (forward + loss + backward with checkpoint recomputation; AdamW added analytically) is run on the CPU
under a `TorchDispatchMode` that records every aten op: matmul/SDPA FLOPs (torch's flop-counter formulas), bytes moved
(inputs + outputs), kernel count, and the peak of live tensor storage. Running the trace under CPU autocast gives the
GPU dtypes. Per op: `t = max(FLOPs / (peak·0.45 tensor-core | 0.6 SIMT), bytes / (BW·0.7), 3 µs)`; step =
`max(Σ t, n_kernels · 10 µs)` (eager dispatch bound). GPU table: T4 (65 fp16 TF / 8.1 fp32 / 320 GB/s), L4 (121 / 30 /
300), A10 (125 / 31 / 600), RTX 4090 (165 / 83 / 1008), A100-40 (312 / 19.5 (156 TF32) / 1555).

**N = 66k, T = 8192 (≈ 8.1k after voxel selection), A = 1024 anchors, B = 1, gradient checkpointing** (predicted ms per
step; GFLOP / GB moved / kernels):

| variant | E | GFLOP | GB | kernels | T4 | L4 | A10 | 4090 | A100 |
|---|---|---|---|---|---|---|---|---|---|
| fp32, as before (FPS in model) | 8 | 195 | 15.2 | 10,868 | 114* | 114* | 114* | 114* | 114* |
| bf16 + fused_head | 8 | 195 | 13.4 | 11,272 | 118* | 118* | 118* | 118* | 118* |
| + precomputed anchors | 8 | 195 | 12.4 | 2,022 | 57 | 60 | 31 | 23 | 23 |
| + fused_mp (= configs) | 8 | 128 | 10.4 | 2,127 | 48.5 | 50.6 | 26.1 | 23.7* | 23.7* |
| same, fp32 | 8 | 128 | 13.3 | 1,705 | 74.3 | 66.3 | 34.9 | 20.5 | 21.5 |
| configs | 16 | 146 | 14.0 | 2,217 | 64.4 | 67.6 | 34.5 | 24.9 | 24.9 |
| configs | 32 | 182 | 21.2 | 2,743 | 96.6 | 102 | 51.8 | 31.4 | 30.9 |

\* bound by eager kernel dispatch (CPU side) — this is where `model.compile` (fewer, fused kernels) helps most.
Measured peak live memory of these traces: 0.27–0.39 GB (+ 0.03 GB parameters/batch).

**Linear fit** (L4, bf16, configs; from traces at N = 33k–250k, T = 4k–33k, E = 8–64; all other GPUs scale with the
ratio of the 66k/E = 32 row: T4 0.95, A10 0.51, 4090 0.31, A100 0.30):

    train step  [ms] ≈ 3.7e-3·T + 4e-5·N + E·(2.24e-5·N + 8.0e-5·T)          (per design in the batch)
    inference   [ms] ≈ 1.5e-3·T + E·(1.0e-5·N + 2.0e-5·T)                     (one design-frequency, E excitations)

(check: N = 66k, T = 15.5k, E = 8 → fit 81.8 ms, trace 82.9 ms; N = 250k, T = 32.7k, E = 32 inference → fit 150 ms,
trace 149.7 ms). The T-proportional part is the trunk (local message passing on 8T edges, FFN, anchor attention) and the
head; the N part is the token → RWG interpolation, phase extraction and the far-field quadrature (N·Q, Q = 12 points).

## 5. Configs for the large profile

| config | GPU | precision | T / anchors | B × E | ckpt | predicted step | steps/h | memory |
|---|---|---|---|---|---|---|---|---|
| `configs/gpu16.yaml` | T4 16 GB | fp16 + GradScaler (`16-mixed`) | 8192 / 1024 | 2 × 32 | yes | ~0.19 s | ~18k | ~0.6 GB (bound 1.3) |
| `configs/gpu24.yaml` | L4 / A10 / 4090 | bf16 (`bf16-mixed`), TF32 | 8192 / 1024 | 2 × 32 | yes | 0.20 / 0.10 / 0.065 s | 18k / 35k / 55k | ~0.6 GB (bound 1.3) |
| `configs/gpu24_1m.yaml` | 24 GB bf16 | bf16 | 65536 / 2048 | 1 × 16 | yes | 0.72 / 0.37 / 0.23 s | 5k / 10k / 16k | ≤ 4.5 GB |

T = 8192: token-oracle floor 0.31 dB at 15 GHz (2048: 1.78 dB, 4096: 0.69 dB; docs/arsiv/SURROGATE_RESEARCH.md §4c) for
+50 % step time over T = 4096. All configs: anchor backbone, `fused_head`, `fused_mp`, `data.anchors: auto`,
`num_workers: 2`, `pin_memory`, validation every 4 epochs (one pass = 180 items × 362 excitations ≈ 1 min on an L4).
Because memory is far below the limit, the free memory is best spent on steps (or on E per step), not on a bigger batch:
the mini finding says step count dominates.

**Inference vs MLFMA** (full sweep of 362 excitations of one design-frequency, bf16, exc_chunk 32):

| N | T | L4 ms/exc | A10 | T4 | MLFMA s/exc (wall, 20 threads) | speed-up (L4) |
|---|---|---|---|---|---|---|
| 66.5k | 8192 | 0.86 | 0.44 | 0.81 | 1.7 (budget model, GMRES its ×3.5 of the sphere) | ≈ 2000x (≈ 34 core-s vs < 1 ms) |
| 1M | 65,536 | 11.6 | 5.9 | 11 | ≈ 50 (sphere 23 its × 2.0 s matvec at 4 threads, ×3.5 its, 20 threads at 75 % eff.) | ≈ 4300x |
| 1M | 124,000 | 13.5 | 6.9 | 13 | ≈ 50 | ≈ 3700x |

At 1M the far field (N·Q per excitation) dominates inference; `model.rule_points: 3` halves it if the 3-point rule is
accurate enough (to be checked against the 6-point labels).

## 6. N ≈ 1,000,000 (owner's scope addition)

* **Token count.** The oracle floor scales with tokens per λ² (≈ T/N at fixed λ/10 meshing): the 66k floors 1.78 / 0.69 /
  0.31 dB (T = 2048 / 4096 / 8192) map to **T ≈ 31k / 62k / 124k** at N = 1M.
* **Memory** (`scaling.estimate_gpu_bytes`, conservative 1.3–2x vs. the traces): training B = 1, E = 16, bf16,
  checkpointing: T = 65k → 4.5 GB, T = 124k → 6.3 GB (E = 32: 8.1 GB); inference of 362 excitations at T = 124k: 3.8 GB.
  The largest terms are the saved interpolation gathers (≈ 112 B per RWG per excitation in training), the trunk
  (local message passing on 8T edges) and the fp64 quadrature build transient (1.15 GB). Without checkpointing and in fp32
  the T = 124k step would need ≈ 21 GB: **checkpointing + bf16 is required on 24 GB, and sufficient on 16 GB.**
  So the anchor trunk with T ≈ 50k–120k fits both for inference and for training.
* **Time** (fit of §4, L4): training step 0.72 s (T = 65k) / 1.0 s (T = 124k) at B = 1 × E = 16; inference 11.6 /
  13.5 ms per excitation.
* **Preprocessing** (per design, once, cached in npz; measured, 1 CPU thread, `prep_cost`-style timing of the data
  pipeline):

  | N | T | selection | select [s] | interpolation [s] | kNN graph [s] | anchors (A) [s] | total incl. features [s] |
  |---|---|---|---|---|---|---|---|
  | 66k | 4096 | FPS | 19.0 | 0.21 | 0.03 | 0.37 (1024) | ≈ 20 |
  | 66k | 8192 | voxel (N·T > 3e8) | 0.41 | 0.23 | 0.06 | 0.66 (1024) | ≈ 1.5 |
  | 250k | 32,768 | voxel | 1.7 | 0.56 | 0.13 | 1.9 (1024) | ≈ 4.5 |
  | 1M | 65,536 | voxel | 8.0 | 3.1 | 0.34 | 8.8 (2048) | ≈ 23 |
  | 1M | 131,072 → 118,632 | voxel | 9.9 | 3.5 | 0.79 | 13.8 (2048) | ≈ 30 |

  FPS would cost ≈ 220 s at 250k/8k (extrapolated) and hours at 1M; the automatic switch to voxel sampling keeps the
  pipeline at ≈ 30 s/design at 1M (voxel returns ≈ 90–100 % of the requested T).
* **xattn decoder at 1M**: its per-RWG MLP is O(N·E·dec_head_dim²) per step (≈ 0.3 TFLOP fwd at E = 16), now in bf16
  under autocast; expect +0.3–0.5 s per training step on an L4. The interp decoder is the cheaper default.

## 7. Commands for the owner (Colab / TRUBA, one GPU)

```bash
cd surrogate
# 1) smoke + profile at the large profile (synthetic sphere; ~2-4 min incl. setup). Prints ms/step, steps/h, peak GB,
#    inference ms/exc + speed-up vs MLFMA, a torch.profiler top-25 kernel table and a chrome trace (prof66k_*.trace.json)
python -m rka_surrogate.tools.gpu_profile --N 66000 --T 8192 --E 32 --B 2 --precision auto --mode both --profile prof66k --out gpu_rows.jsonl
#    same with torch.compile of the hot parts (first step compiles ~1-3 min):
python -m rka_surrogate.tools.gpu_profile --N 66000 --T 8192 --E 32 --B 2 --precision auto --mode train --compile --out gpu_rows.jsonl
#    the pre-branch path for comparison (no fusion, fp32):
python -m rka_surrogate.tools.gpu_profile --N 66000 --T 8192 --E 32 --B 2 --precision fp32 --no-fused --mode train --out gpu_rows.jsonl
# 2) N scaling (66k, 250k, 1M; T = 0.124 N = the 0.31 dB-floor ratio; 1M train needs ~6 GB)
python -m rka_surrogate.scaling --device cuda --precision bf16 --sizes 66000 250000 1000000 --token-ratio 0.124 \
    --anchors 1024 --fused --exc 32 --backward-max 1000000          # T4: --precision fp16
python -m rka_surrogate.tools.gpu_profile --N 1000000 --T 65536 --anchors 2048 --E 16 --precision auto --mode both
# 3) mixed-precision check on the GPU with the trained model and real data
python -m rka_surrogate.tools.precision_check --ckpt <run dir> --shards "<large>/*.h5" --device cuda
python -m rka_surrogate.tools.precision_check --synthetic 66000 --tokens 8192 --device cuda --phase-check 66000 --kL 300
# 4) training
python -m rka_surrogate.train --config configs/gpu24.yaml --override data.shards="/content/drive/MyDrive/large/*.h5"   # L4/A10/4090
python -m rka_surrogate.train --config configs/gpu16.yaml --override data.shards="/content/drive/MyDrive/large/*.h5"   # T4
# trace-based prediction for any setting (CPU only, ~10-60 s; E <= 16 recommended on a small machine):
python -m rka_surrogate.gpu_cost --N 66000 --T 8192 --E 16 --anchors 1024 --precision bf16 --train --fused-head \
    --precompute-anchors --grad-checkpoint --top 12
```

## 8. Files, tests, limitations

* Code: `model.py` (`fused_head`, `fused_mp`, `compile`, precomputed anchors, fp32 coefficient section, AMP-aware xattn
  MLP, `film_linear`), `layers.py` (fp32 RFF, fp32 linear-attention reductions, AMP-safe + fused message passing),
  `backbones.py` (`precompute_anchors`, `anchor_context(pre=...)`), `farfield.py` (`kernel=` hook), `data.py`
  (`anchors`, `pin_memory`), `config.py` (`data.anchors: auto`), `train.py` (`pin_memory`, `prefetch_factor`,
  `train.matmul_precision`), `scaling.py` (GPU mode, new `estimate_gpu_bytes`), new `gpu_cost.py`,
  `surrogate/rka_surrogate/tools/gpu_profile.py`, `surrogate/rka_surrogate/tools/precision_check.py`; configs `gpu16.yaml`, `gpu24.yaml`, `gpu24_1m.yaml`.
* Tests: `tests/test_gpu_efficiency.py` (exactness of the fused head / fused MP / precomputed anchors, bf16 + fp16
  training step on both backbones, fp32 far field under autocast, RFF and linear-attention precision, op trace FLOPs and
  peak memory; the torch.compile equivalence test runs with `RKA_SLOW=1`).
* Not measured on a GPU (none here); efficiencies of the roofline are assumptions. The 1M time/memory numbers are
  linear extrapolations from CPU traces at N ≤ 250k (no 1M trace: RAM limit of the shared machine).
* `torch.compile` was verified on the CPU (far-field kernel 3.3x; model-level equivalence test); its GPU gain is not
  in the predictions above (they are eager).
* Data loading at 1M (≈ 90 MB per item incl. `interp_idx`, RWG arrays and 2 coefficient rows) has not been profiled;
  2 workers + pinned memory should keep up with ≥ 0.2 s steps.
