# TRUBA: surrogate data generation

Everything needed to build the image and run `python -m rka_py.datagen` as SLURM array jobs. Full guide (Turkish):
[`docs/DATA_GENERATION.md`](../../docs/DATA_GENERATION.md).

| file | purpose |
|---|---|
| `rka.def` | Apptainer recipe: `rka_solve` (Release, MLFMA, no `-march=native`) + `rka_py` + gmsh |
| `config.sh` | ACCOUNT, PARTITION, CPUS / MEM / TIME per profile, CORE_LIMIT (read from SLURM, default 224), GEN_PARTITIONS (CPU pool of `run`) and MAX_PARALLEL (= CORE_LIMIT / CPUS), DATA_ROOT on `/arf/scratch`, `container_prefix` |
| `setup_env.sh` | build + check the `.sif` on a `debug` node |
| `submit_datagen.sh` | `prepare` / `run` / `pilot` / `select`: array job over the missing tasks (resumable) |
| `gen_shard.sbatch` | one array task: `python -m rka_py.datagen run --start .. --count ..` (OMP threads = CPUS) |
| `status.sh`, `collect.sh` | progress / copy shards off scratch (30-day purge) and make the slim Drive export |
| `dry_sbatch.sh` | prints the sbatch commands without submitting (`bash cluster/truba/dry_sbatch.sh`) |
| `manifests/` | committed design manifests (`large_v1.json`, `large2_v1.json`, `pilot_v1.json`, `ship1_v1.json`) |
| `train.def`, `setup_train_env.sh` | GPU training image (PyTorch + Lightning; repo code via PYTHONPATH, no rebuild after `git pull`) |
| `submit_dataset.sh`, `dataset.sbatch` | one dataset file for the UI: `pack` (every design, every label) / `subset` (a smaller file cut from it), see below |
| `submit_sweep.sh`, `sweep.sbatch` | surrogate architecture sweep: one variant per GPU array task, resumable (`docs/SURROGATE_RESEARCH.md` §5) |

## Ship family: `ship1` (generic frigate, N ~ 133k)

`ship1` is a procedural generic frigate (`rka_py/geometry/ship.py`: L = 100 m full scale, hull closed on the
waterline, deckhouse with inclined walls, pyramidal mast, funnel, gun-house) in free space, with 5 morph parameters
(side flare, deckhouse wall tilt, beam, freeboard, mast height). 9 frequencies 56-84 MHz (L / lambda 19-28), one mesh
at lambda/10 of 84 MHz: **N = 133,428 RWG**, 88,952 triangles. theta = 85 deg (5 deg above the horizon), phi 0-180 x 2
polarizations = 362 excitations per frequency; the currents of every 20th excitation are stored, rotated per design
(the dataset covers every angle), train / val frequencies jittered. 150 designs (120 train, 12 val, 12 test, 6 ood).
The base mesh is generated (no CAD download, ~5 s). Measure the cost first with the pilot (3 designs x 70 MHz x all
362 excitations):

```bash
PROFILE=ship1 bash cluster/truba/submit_datagen.sh prepare
PROFILE=ship1 TEST_PILOT=1 bash cluster/truba/submit_datagen.sh run
PROFILE=ship1 TEST_PILOT=1 bash cluster/truba/status.sh
```

then the full run: `PROFILE=ship1 bash cluster/truba/submit_datagen.sh run`.

## Second round: `large2` (every current stored, jittered frequencies)

`large2` is the `large` solver setup (same mesh, MLFMA, 181 φ x 2 polarizations = 362 excitations, same solve cost)
with two changes, written per design into `manifests/large2_v1.json` (`manifests/make_large2.py` makes it):

* **every current is stored** (`coeff_every 1`): 362 x 9 RWG coefficient vectors per design, ~1.7 GB per design
  (N = 66,474, complex64). Which excitations keep a current label is decided later, when a smaller file is cut
  (`subset`, below), not at solve time.
* **frequencies**: each train design is solved at its own 9 frequencies, one per 0.625 GHz band of the 10-15 GHz grid
  (Latin hypercube over the designs), so the frequency axis is covered continuously. The frequency index keeps its
  meaning (j-th band); the shard root keeps the nominal grid, the design group has `frequencies_hz`. Test / ood stay
  on the grid.

240 designs: the large_v1 designs (same ids, parameters and splits: 200 train, 20 test, 20 ood), re-solved with
every current; test + ood first. Total ~415 GB on scratch (`make_large2.py --n-new N` would append N new train
designs). The large2 run replaces the unfinished large_v1
tasks (cancel them if you like: `scancel -n rka_large`).

`run` sends the tasks to a **pool of CPU partitions** (`GEN_PARTITIONS`, default `orfoz:56,hamsi:56,barbun:20`,
partition:cores per worker): one worker array per partition, each worker claims the next free task
(`shards/claims/`), so the tasks run wherever cores are free and none twice. One process per design (4 per task,
cores / 4 threads each), so a task's shard parts are the same on every partition. The concurrent-core limit
(`CORE_LIMIT`) is read with `sacctmgr`, else 224; `CORE_LIMIT=448 ...` overrides it. A worker that finds no task
left cancels the pending workers. `PARTITION=barbun ...` gives the old single-partition array job.
Per-user submit limit (`QOSMaxSubmitJobPerUserLimit`): a refused array is resubmitted with half the workers.
A broken node fails every worker within seconds (exit 127 on all of them): keep jobs off it with
`EXCLUDE_NODES=barbun73 ...` at submit time, or for queued workers `scontrol update JobId=<id> ExcNodeList=barbun73`.

```bash
cd ~/rka_operator_network && git fetch origin demo/sunum:refs/remotes/origin/demo/sunum
git checkout -B demo/sunum --track origin/demo/sunum && git pull
PROFILE=large2 bash cluster/truba/submit_datagen.sh prepare
PROFILE=large2 bash cluster/truba/submit_datagen.sh run
PROFILE=large2 bash cluster/truba/status.sh
PROFILE=large2 bash cluster/truba/collect.sh        # copy to $HOME (scratch is purged after 30 days)
```

The shards go to `/arf/scratch/$USER/rka_surrogate/large2_v1/shards` (own TAG). The loader reads large_v1 and large2
shards alike.

## One dataset file for the UI (`submit_dataset.sh`: `pack`, `subset`)

Two steps on TRUBA, both `python -m rka_py.datagen` in the datagen image (CPU job, no torch, no feature computation):

1. **`pack`**: every design of the shards in ONE `rka-surrogate` file, every label unchanged (all currents, all
   σ / far-field values). The reference copy; stays on TRUBA / `$HOME`.
2. **`subset`**: a smaller file cut from it: designs, frequencies, and per excitation which labels are kept. This is
   the file that goes to `MyDrive/rka/` and is added in the UI (Veri seti / Model eğitimi lists it with an
   "alt küme" badge; the tooltip shows the selection).

```bash
PROFILE=large2 bash cluster/truba/submit_dataset.sh pack          # -> /arf/scratch/$USER/rka_surrogate/datasets/large2_v1_full.h5
PROFILE=large2 bash cluster/truba/submit_dataset.sh subset l2_s20 --coef stride:20:rotate --eval-coef stride:20
PROFILE=large2 bash cluster/truba/submit_dataset.sh subset l2_f5 --freqs 0,2,4,6,8 --coef count:40 --field all
tail -f /arf/scratch/$USER/rka_surrogate/datasets/logs/rka_ds_*.out
```

`subset` options (anything after the name goes to `python -m rka_py.datagen subset`):

| option | meaning |
|---|---|
| `--coef SPEC` | excitations that keep their **current** label, train / val designs |
| `--eval-coef SPEC` | the same for test / ood designs (default: as `--coef`) |
| `--field SPEC` | excitations that keep their **σ / far-field** label (the others: NaN, `label_mask` 0) |
| `--freqs 0,2,4` | frequency indices (bands) to keep |
| `--splits train,test` | splits to keep; `--designs d000001,..` ids; `--max-per-split N` first N of each split |
| `--seed S` | seed of `count:N` |

SPEC: `all` | `none` | `stride:K` (every K-th excitation, polarization alternating) | `stride:K:rotate` (each design
its own rotation of that set: the designs together cover every angle) | `count:N` (N random per design) |
`phi:0,45,90[:theta|phi]` (these angles, both or one polarization). An excitation with a current label but no field
label is still trained on (current loss only), and the reverse (σ loss only).

Size: one current label = 532 kB (N = 66,474). `stride:K` keeps ~362 / K excitations per frequency, so e.g.
200 train designs x 9 frequencies x `stride:20:rotate` (19) ≈ 34k current snapshots ≈ 18 GB; `stride:10:rotate` (37)
≈ 67k ≈ 35 GB; `stride:5:rotate` ≈ 70 GB. σ / far-field labels and the meshes are small (~25 MB per design). Download with scp / WinSCP
(`/arf/scratch/$USER/rka_surrogate/datasets/<name>.h5`) and upload to `MyDrive/rka/`.

`INPUTS="..."` overrides the input files (globs, several words), e.g. both rounds into one pack:
`INPUTS="$DATA_ROOT/large_v1/shards/*.h5 $DATA_ROOT/large2_v1/shards/*.h5"` (a design id found twice: the ok group of
the higher round, then the one with more stored currents). Inputs in `$HOME`: `EXTRA_BIND=$HOME/rka_surrogate_backup`.
`DS_CPUS`, `DS_MEM`, `DS_TIME`, `DS_PARTITION` set the job size (default 20 cores, 24 GB, 12 h).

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
