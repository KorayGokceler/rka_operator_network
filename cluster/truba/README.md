# TRUBA: surrogate data generation

Everything needed to build the image and run `python -m rka_py.datagen` as SLURM array jobs. Full guide (Turkish):
[`docs/DATA_GENERATION.md`](../../docs/DATA_GENERATION.md).

| file | purpose |
|---|---|
| `rka.def` | Apptainer recipe: `rka_solve` (Release, MLFMA, no `-march=native`) + `rka_py` + gmsh |
| `config.sh` | ACCOUNT, PARTITION, CPUS / MEM / TIME per profile, MAX_PARALLEL (<= 160 cores), DATA_ROOT on `/arf/scratch`, `container_prefix` |
| `setup_env.sh` | build + check the `.sif` on a `debug` node |
| `submit_datagen.sh` | `prepare` / `run` / `pilot` / `select`: array job over the missing tasks (resumable) |
| `gen_shard.sbatch` | one array task: `python -m rka_py.datagen run --start .. --count ..` (OMP threads = CPUS) |
| `status.sh`, `collect.sh` | progress / copy shards off scratch (30-day purge) and make the slim Drive export |
| `dry_sbatch.sh` | prints the sbatch commands without submitting (`bash cluster/truba/dry_sbatch.sh`) |
| `manifests/` | committed design manifests (`large_v1.json`, `large2_v1.json`, `pilot_v1.json`) |
| `train.def`, `setup_train_env.sh` | GPU training image (PyTorch + Lightning; repo code via PYTHONPATH, no rebuild after `git pull`) |
| `submit_pack.sh`, `pack.sbatch` | one packed dataset file (all shards + precomputed features) for the UI, see below |
| `submit_sweep.sh`, `sweep.sbatch` | surrogate architecture sweep: one variant per GPU array task, resumable (`docs/SURROGATE_RESEARCH.md` §5) |

## Second round: `large2` (rotated current angles, jittered frequencies)

`large2` is the `large` solver setup (same mesh, MLFMA, 362 excitations, 19 stored currents per frequency, same cost
per design) with two sampling changes, written per design into `manifests/large2_v1.json` (200 new train designs,
`d000240`-`d000439`; test / ood stay those of large_v1):

* **current angles**: each design stores its currents at its own rotation (`coeff_offset` 0-19, 10 designs each) of
  the 19-excitation set; together the designs cover all 181 angles x 2 polarizations instead of the same 19.
* **frequencies**: each design is solved at its own 9 frequencies, one per 0.625 GHz band of the 10-15 GHz grid (Latin
  hypercube over the designs), so the frequency axis is covered continuously. The frequency index keeps its meaning
  (j-th band); the shard root keeps the nominal grid, the design group has `frequencies_hz` (and `coeff_offset`).

```bash
cd ~/rka_operator_network && git fetch origin demo/sunum && git checkout demo/sunum && git pull
PROFILE=large2 bash cluster/truba/submit_datagen.sh prepare
PROFILE=large2 bash cluster/truba/submit_datagen.sh run
PROFILE=large2 bash cluster/truba/status.sh
```

The shards go to `/arf/scratch/$USER/rka_surrogate/large2_v1/shards` (own TAG). The code change is backward
compatible: large_v1 runs keep their run keys and stored-current set. The surrogate loader reads both kinds; put the
large_v1 and large2_v1 shards (or one packed file, below) in the same dataset.

## One dataset file for the UI (`submit_pack.sh`)

`rka_surrogate.tools.pack_dataset` copies every design of the given shards into ONE `rka-surrogate` file and adds the
static per-design features (tokens, token features, kNN graph, RWG interpolation) for the token budgets in
`PACK_TOKENS` (default `4096,8192`, the GPU presets). Training with the same token settings reads them instead of
computing them (~5 s per design at T=4096 otherwise); other settings compute as before. Broken / non-shard files
are skipped and listed; per-design frequencies and current offsets (large2) are kept. Size: shards + ~2 %.

```bash
bash cluster/truba/submit_pack.sh                                        # large_v1 -> $DATA_ROOT/packs/large_v1.h5
SHARDS="/arf/scratch/$USER/rka_surrogate/large_v1/shards/*.h5 /arf/scratch/$USER/rka_surrogate/large2_v1/shards/*.h5" \
  PACK_NAME=large_all bash cluster/truba/submit_pack.sh                  # both rounds in one file
tail -f /arf/scratch/$USER/rka_surrogate/packs/logs/rka_pack_*.out
```

Needs the training image (`setup_train_env.sh`, `$TRAIN_CONTAINER`). Download the `.h5` and upload it to
`MyDrive/rka/` (one file; the UI lists it with a "paket · hazır: T4096 · T8192" badge in the training data picker).

## Sunum modeli (presentation model from the ~200 large shards)

```bash
cd ~/rka_operator_network && git pull
SWEEP=surrogate/configs/sweeps/prime_akim.yaml bash cluster/truba/submit_sweep.sh      # 2 variants, 1 A100 each
tail -f /arf/scratch/$USER/rka_surrogate/sweeps/prime_akim/logs/*.out
```

`SHARDS` defaults to `$SHARD_DIR/*.h5` (the large_v1 shards); set `SHARDS="/path/*.h5"` if they are elsewhere. On a
partition without bf16 (V100/P100) add `OVERRIDES="train.precision=16-mixed" GPU_PARTITION=akya-cuda`. The sweep
resumes from `last.ckpt` if resubmitted, and writes `results.md` (σ dB errors and the surface-current rel-L2 per split).

For the UI, copy the run directory (only `config.json`, the `best-*.ckpt`, `result.json`, `progress.json`; ~10-30 MB)
to Google Drive under `MyDrive/rka/models/`:

```bash
cd /arf/scratch/$USER/rka_surrogate/sweeps/prime_akim
tar czf ~/prime_akim_models.tgz */s0/config.json */s0/best-*.ckpt */s0/result.json */s0/progress.json
```

Download `~/prime_akim_models.tgz` (scp/WinSCP), extract, and upload the `akim_T4096` / `akim_T8192` folders to
`MyDrive/rka/models/`. The one-cell notebook `notebooks/rka_sunum.ipynb` lists them automatically (Veri seti → Model,
Demo, Model eğitimi).
