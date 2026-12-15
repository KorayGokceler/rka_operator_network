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
| `manifests/` | committed design manifests (`large_v1.json`, `pilot_v1.json`) |
| `train.def`, `setup_train_env.sh` | GPU training image (PyTorch + Lightning; repo code via PYTHONPATH, no rebuild after `git pull`) |
| `submit_sweep.sh`, `sweep.sbatch` | surrogate architecture sweep: one variant per GPU array task, resumable (`docs/SURROGATE_RESEARCH.md` §5) |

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
