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
| `send_drive.sh` | send a dataset file straight to Google Drive |
| `send_colab.sh`, `colab_receive.py` | send a dataset file straight to a running Colab notebook |
| `status.sh`, `collect.sh` | progress / copy shards off scratch (30-day purge) and make the slim Drive export |
| `dry_sbatch.sh` | prints the sbatch commands without submitting (`bash cluster/truba/dry_sbatch.sh`) |
| `manifests/` | committed design manifests (`large_v1.json`, `large2_v1.json`, `pilot_v1.json`, `ship1_v1.json`, `uav1_v1.json`, `uav2_v1.json`) |
| `train.def`, `setup_train_env.sh` | GPU training image (PyTorch + Lightning; repo code via PYTHONPATH, no rebuild after `git pull`) |
| `submit_dataset.sh`, `dataset.sbatch` | one dataset file for the UI: `pack` (every design, every label) / `subset` (a smaller file cut from it), see below |
| `submit_sweep.sh`, `sweep.sbatch` | surrogate architecture sweep: one variant per GPU array task, resumable (`docs/SURROGATE_RESEARCH.md` §5) |

## UAV family: `uav1` (N ~ 400k, a new mesh for every design)

`uav1` is the parametric small UAV (`rka_py/geometry/uav.py`, 34 parameters, span 1.7-2.3 m) at 8.7-9.65 GHz, theta 85
deg. No base mesh and no morph: every design is meshed from scratch at 3.1 mm, so every design has its own number of
unknowns (N ~ 340-460k) and its own triangles in the shard. Per design: 3 frequencies x 20 random angles x 2
polarizations = 120 solves (one random angle in each 9 deg sector, other angles at every frequency); every solved current
is stored (~0.4 GB per design). `manifests/uav1_v1.json` holds 1024 designs in the order 32 test, 32 val, 960 train
(Sobol order). Train designs are solved only at the angles used for training; every test and val design has a full 0.5
deg phi sweep (722 solves) at one of its frequencies, the three frequencies in turn, and 20 angles at the others. So
**the first n designs are a
complete smaller dataset**: `MAX_DESIGNS=256` now, `MAX_DESIGNS=512` later continues in the same folder.

The solver treats 8 excitations together (`solver.block_size`, rka_solve >= 0.2), so the image must be rebuilt once.

**Design queue** (`queue.sbatch`, `QUEUE=1`, default for `uav1`): a job of 56 (barbun: 20) cores runs 8 (3) processes
pinned to ~7 cores each; every process takes the next free design from `shards/` until none is left. Compared with the
fixed slices of `gen_shard.sbatch` no process waits for the slowest design of its job, a job queues once instead of
once per task, and all cores are used on every partition. A dead process loses nothing: its claim expires after 15
min and the next process continues at the finished frequency. Extra workers may be added at any time.

```bash
FORCE=1 bash cluster/truba/setup_env.sh                            # once: image with rka_solve 0.2
PROFILE=uav1 bash cluster/truba/submit_datagen.sh scaling          # optional, ~15 min: best PROC_THREADS (4 / 7 / 14 / 28)
PROFILE=uav1 bash cluster/truba/submit_datagen.sh pilot            # 8 train designs, one job (they count)
PROFILE=uav1 bash cluster/truba/status.sh                          # finished designs, mean core-hours per design
PROFILE=uav1 MAX_DESIGNS=256 bash cluster/truba/submit_datagen.sh run
PROFILE=uav1 bash cluster/truba/submit_dataset.sh pack
PROFILE=uav1 bash cluster/truba/submit_dataset.sh subset uav1_egitim --coef all --eval-coef count:20 --coef-dtype f16
```

Settings: `PROC_THREADS` (7), `PROC_MEM_GB` (10), `JOB_ROUNDS` (3: at most that many wall times are queued per slot).

## Wide-range UAV: `uav2` (N ~ 1 million, meshes made beforehand)

The same 34 parameters over 2 to 3 times wider ranges, built 1.5 times larger (span 2.1-3.9 m, up to 4.3 m with
the winglets): real size at 9.65 GHz (X band), one frequency, 256 designs (32 test, 32 val, 192 train). 20 random angles x 2 polarizations per design; the first 8 test designs
have the full phi sweep, 0-180 deg in steps of 0.2 deg (1802 solves). Designs whose parts do not touch or collide, whose
mesh fails the checks or has more than 1.5 million unknowns were replaced by the next Sobol point. Thin triangles were removed.

The meshes are optional: a design without a ready mesh is meshed during the run (~1 min on one core, same result). To use ready ones
(`notebooks/uav2_mesh_colab.ipynb` writes them to Google Drive), unpack them once:

```bash
mkdir -p /arf/scratch/$USER/rka_surrogate/meshes/uav2_v1
for f in uav2_mesh_*.tar; do tar -xf "$f" -C /arf/scratch/$USER/rka_surrogate/meshes/uav2_v1; done
PROFILE=uav2 bash cluster/truba/submit_datagen.sh pilot      # 8 train designs, one job (they count)
PROFILE=uav2 bash cluster/truba/status.sh                    # core-hours per design
PROFILE=uav2 bash cluster/truba/submit_datagen.sh run
```

Jobs ask for 4 h (`TIME=0-03:00:00` for less): short jobs start sooner. A job that runs out of time puts itself back into the queue;
finished designs stay, full sweeps are kept 50 angles at a time (`PHIS_PER_RUN`), a cut run of a 20-angle design is solved again.

4 processes of 14 cores per 56-core job, 30 GB each (`PROC_THREADS`, `PROC_MEM_GB`; measured: 15.7 GB at N = 841k with
block size 8, so about 28 GB for the largest design, N = 1.49M). All solved currents together take about 200 GB. How the meshes and the manifest were made:

```bash
python -m rka_py.datagen meshes --profile uav2 --n-test-full 8 --angles 20 --eval-first --max-unknowns 1500000 \
    --out meshes --manifest cluster/truba/manifests/uav2_v1.json --jobs 4
```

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

### Straight to Google Drive

Run `notebooks/truba_drive.ipynb` once (no GPU, a few seconds): it opens an upload place in `MyDrive/rka` and prints the
command for the login node. TRUBA sends the file itself, in the background; neither Colab nor the phone must stay open. The
address is valid for a week and good for this one file only; after a cut `bash cluster/truba/send_drive.sh uav2_egitim.h5` goes on
(the address is kept in a private file). The md5 is compared at the end.

```bash
RKA_DRIVE='https://www.googleapis.com/upload/...' bash cluster/truba/send_drive.sh uav2_egitim.h5
```

### Over a private Hugging Face repository

For when Google Drive refuses uploads: no Colab machine stays open, a cut costs at most three parts of 512 MB, every part is
checked by sha256. Needs a free account (100 GB private) and a token of the type Write; the file leaves TRUBA for a third party.

```bash
bash cluster/truba/send_hf.sh check             # is Hugging Face reachable from the login node?
bash cluster/truba/send_hf.sh uav2_egitim.h5    # asks for the token once, then runs in the background
```

In `notebooks/rka_sunum.ipynb` write the file name into `HF_DOSYA`.
To keep a copy on Google Drive run `notebooks/hf_drive.ipynb` (CPU runtime, 50 GB free disk).

### Straight to Colab, without Google Drive

TRUBA accepts no connection from outside, so TRUBA sends: run `notebooks/truba_veri_colab.ipynb` in the runtime that will
train (its disk is lost when the runtime ends), then the command it prints, on the login node:

```bash
RKA_COLAB='https://....trycloudflare.com#KEY' bash cluster/truba/send_colab.sh uav2_egitim.h5
```

The transfer runs in the background, 8 parts of 32 MB at a time, each checked by md5. After a cut run the cell again and use
the new command: finished parts are kept.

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
