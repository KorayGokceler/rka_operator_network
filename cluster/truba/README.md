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
