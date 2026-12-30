# Arşiv dalı

Bu dal geliştirme için değildir. 30 Aralık 2026 sadeleştirmesinden önceki deponun tamamını ve o güne kadarki bütün dalların
geçmişini tutar. Güncel kod `main` dalındadır; oradan çıkarılanların listesi `main` içindeki `docs/arsiv/README.md` dosyasındadır.

| Eski dal | Son commit | Tarih | Son değişiklik |
|---|---|---|---|
| `app/crest-studio` | `f9139f3` | 2026-12-30 | Tests: named casts, so the build with warnings as errors passes |
| `claude/optimistic-allen-f3dj2s` | `4feae13` | 2026-12-28 | Confidence: method document, and a status race fixed |
| `claude/relaxed-dirac-jdbuzu` | `03638f9` | 2026-12-15 | Merge pull request #3 from KorayGokceler/demo/sunum |
| `codex-prime-l4` | `e135197` | 2026-12-14 | Replace embedded archive with pinned GitHub checkout and split workflow cells |
| `codex/anchored-rwg` | `d73f4dd` | 2026-12-17 | Train an anchored RWG decoder with sampled current steps from the web UI |
| `datagen/truncated-shard` | `dbe73a8` | 2026-12-13 | datagen: restart a shard that was truncated while being created |
| `demo/sunum` | `c35183e` | 2026-12-17 | train: last.ckpt every train.ckpt_every_min minutes (default 15), independent of validation |
| `feature/step-cad-import` | `fa55a21` | 2026-12-01 | Import STEP CAD surfaces through the geometry upload workflow |
| `platform/run-anywhere` | `025a015` | 2026-12-29 | CI: Python 3.9 on a runner that has it |
| `surrogate/abupt` | `eef1218` | 2026-12-29 | send_hf: run as a debug job (the login node stops long computations), no second hash of parts already sent |
| `surrogate/backbones` | `3d7d3e2` | 2026-12-13 | surrogate: Transolver++ / AB-UPT backbones, excitation-mixing head, architecture sweep |
| `surrogate/conditioned-context` | `b761391` | 2026-12-14 | surrogate/conditioned-context: work in progress saved before the session restart |
| `surrogate/current-metrics` | `e09c3db` | 2026-12-13 | minibench: surface-current target variants (T >= 1024, coefficient-heavy loss, long training) |
| `surrogate/eval-report` | `a3241ab` | 2026-12-13 | surrogate: diagnostic report CLI (metrics, error breakdown, sigma-vs-phi plots) |
| `surrogate/freq-hybrid` | `2493dbf` | 2026-12-13 | freq-hybrid: per-frequency model error at unseen in-band frequencies, extrapolation-down results |
| `surrogate/gpu-10pct` | `c6a7d93` | 2026-12-14 | PRIME L4 notebook: surface-current error as the primary metric, held-out in-band frequencies |
| `surrogate/gpu-efficiency` | `22e96bd` | 2026-12-14 | surrogate: GPU efficiency (AMP fixes, fused head/MP, cached anchors, cost model, GPU configs) |
| `surrogate/hybrid-subspace` | `0fad155` | 2026-12-14 | surrogate/hybrid-subspace: work in progress saved before the session restart |
| `surrogate/hybrid-warmstart` | `fecc53e` | 2026-12-14 | warmstart: current-error metric, MLFMA reference for large N, results write-up |
| `surrogate/minibench` | `ca169e3` | 2026-12-13 | surrogate: review fixes, frequency-grouped batches, token-budget sweep variants |
| `surrogate/physics-refine` | `eba6f9c` | 2026-12-14 | surrogate/physics-refine: work in progress saved before the session restart |
| `surrogate/train-efficiency` | `ceb291e` | 2026-12-13 | train: lr schedules (wsd/onecycle), EMA weights, val coefficient error, grad-norm log |
| `surrogate/uq-routing` | `04df493` | 2026-12-14 | surrogate/uq-routing: work in progress saved before the session restart |
| `surrogate/xattn-decoder` | `5961eb1` | 2026-12-13 | minibench: 24000-step variant (training length is the bottleneck) |
| `ui/dataset-import` | `7d19b87` | 2026-12-13 | UI: Veri seti page imports dataset shards from a folder (e.g. Google Drive) without restarting |
| `ui/demo` | `c924381` | 2026-12-15 | demo: live design demo tab (shape sliders -> morphed geometry, surrogate current and RCS cut) |
| `ui/train` | `d8da010` | 2026-12-15 | Training tab: run detail takes its status from the polled run list |
| `validation/drive-shards` | `c6a4802` | 2026-12-15 | Validation report for the large-profile Drive shard (RCS and surface currents) |

Eski bir dalı geri açmak: `git branch <ad> <commit>`.
