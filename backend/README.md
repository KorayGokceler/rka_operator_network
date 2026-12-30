# RKA backend (FastAPI)

REST + WebSocket API (`docs/contracts/rest_api.md`) in front of the `rka_solve` CLI
(`docs/contracts/solver_cli.md`). For interface work without the C++ solver (`RKA_MOCK_SOLVER=1`), `backend/mock_solver.py`
implements the same contract (Mie series for spheres, physical-optics-like data otherwise).

## Run

From the repository root (Python 3.10+; `pip install -r backend/requirements.txt` and
`pip install -e python`, or the code falls back to `PYTHONPATH=python`):

```bash
backend/run.sh                     # uvicorn backend.app.main:app on 127.0.0.1:8000
python -m backend                  # same (RKA_HOST / RKA_PORT / RKA_RELOAD=1)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000     # from the repo root
```

* **Dev**: run the backend on :8000 and `npm run dev` in `frontend/` (Vite on :5173 proxies `/api`,
  including WebSocket, to :8000). CORS for `http://localhost:5173` is enabled as well.
* **Prod**: `cd frontend && npm run build`; if `frontend/dist/` exists the backend serves it at `/`
  (SPA fallback to `index.html`, `/api/*` is never shadowed) — one server, one port.
* Interactive API docs: `http://localhost:8000/docs`.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `RKA_DATA_DIR` | `backend/data` | storage root (geometries, jobs) |
| `RKA_SOLVER_PATH` | auto | real `rka_solve` binary; else `build/*/apps/rka_solve/rka_solve`, `build/apps/rka_solve/rka_solve`; the mock only with `RKA_MOCK_SOLVER=1`. `/api/health` reports `solver: real|mock|none` |
| `RKA_MAX_JOBS` | `1` | concurrently running jobs |
| `RKA_THREADS` | cpu_count / max_jobs | `--threads` passed to the solver |
| `RKA_KILL_TIMEOUT` | `5` | seconds between SIGTERM and SIGKILL on cancellation |
| `RKA_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | comma separated |
| `RKA_FRONTEND_DIST` | `frontend/dist` | built SPA directory |
| `RKA_MAX_UPLOAD_MB` | `500` | upload limit |
| `RKA_GEN_TIMEOUT` | `600` | geometry generation/inspection time limit (s) |
| `RKA_CAD_TIMEOUT` | `3600` | background CAD import / re-mesh time limit (s) |
| `RKA_GEOM_JOBS` | `1` | concurrent background CAD imports / re-meshes (others wait, stage `queued`) |
| `RKA_MESH_THREADS` | `RKA_THREADS`, else all usable cores | Gmsh meshing threads of the geometry worker |
| `RKA_CAD_WORKERS` | min(rungs, cores, memory/1.5 GB) | healing-ladder rungs evaluated concurrently (child processes) |
| `RKA_CAD_RUNG_TIMEOUT` | `300` | a healing rung running longer is killed and recorded as failed (s) |
| `RKA_HOST`, `RKA_PORT`, `RKA_RELOAD` | `127.0.0.1`, `8000`, `0` | used by `python -m backend` / `run.sh`; another address needs `RKA_TUNNEL_TOKEN` |
| `RKA_TUNNEL_TOKEN` | – | access key: required on every request except direct ones from this computer |
| `RKA_REQUIRE_TOKEN` | `0` | `1`: the key also from this computer (shared servers, proxies that add no headers) |
| `RKA_ALLOW_NO_TOKEN` | `0` | `1`: serve other computers without a key (a closed network of your own) |
| `RKA_TRUST_LOCAL_PROXY` | `0` | `1`: a proxy on this computer needs no key (Colab's page) |
| `RKA_TARGETS_FILE` | `<data>/targets.json` | other computers that solve jobs (`docs/HESAP_HEDEFLERI.md`) |
| `RKA_KEEP_JOBS` | `0` | `1`: local solves go on when the server is shut down |
| `RKA_MOCK_SPEED` | `1` | mock solver speed factor (`0` = no delays; 1 ≈ 0.004 s per iteration) |
| `RKA_MOCK_FAIL` | – | `mesh` or `solve`: make the mock solver fail |

## Viewing dataset designs (TRUBA shards) in the UI

In the UI: set `RKA_DATASET_DIRS` (folders with `shard_*.h5`, comma separated; default `<data dir>/datasets`) and
optionally `RKA_MODEL_DIRS` (folders with trained surrogate runs) and `RKA_SURROGATE_DEVICE` (`cpu`/`cuda`), then open
the **Veri seti** page: pick a file, designs and frequencies and press *Aktar*; the jobs appear at once (no restart).
API: `GET /api/datasets`, `GET /api/datasets/designs?file=`, `POST /api/datasets/import {file, designs,
freq_indices?, model?}` (paths are restricted to the configured folders). The CLI below does the same from a shell.

`backend/import_shard.py` turns designs of a surrogate dataset (`docs/contracts/surrogate_dataset.md`) into completed
jobs: RCS, surface currents (the excitations with stored RWG coefficients) and iteration counts appear on the Results
page like those of a job run in the UI. With `--model` a trained surrogate's prediction of the same design is added as
a second job, for a side-by-side comparison.

```bash
python -m backend.import_shard "drive_shards/*.h5" --list                         # designs, splits, frequencies
python -m backend.import_shard "drive_shards/*.h5" --designs d000012 --freqs 0 8   # one job per frequency
python -m backend.import_shard "drive_shards/*.h5" --split test --limit 3 --freqs 8
python -m backend.import_shard "drive_shards/*.h5" --designs d000012 --freqs 8 --model sweeps/arch_v1/anchor_Tall/s0
```

Restart the backend afterwards (the store is read at start-up). Frequencies whose coefficients were dropped by
`datagen export` have no surface current tab content (the RCS is always there).

## Architecture

```
backend/
  mock_solver.py          mock rka_solve (CLI + JSON Lines + result.h5), SIGTERM aware
  app/
    main.py               app factory, CORS, 422 formatting (detail is a string), SPA serving, lifespan
    settings.py           env settings, solver discovery
    models.py             pydantic mirror of job.json (defaults filled, extra keys rejected)
    storage.py            JSON-file persistence + in-memory index
    jobs.py               JobManager: asyncio queue, subprocess supervision, events, cancel, recovery
    geometry_service.py   shape validation, geometry worker call, mesh JSON / mesh.bin encoding
    geom_worker.py        subprocess that runs gmsh generation / CAD import / re-mesh / inspection, streams JSON progress lines
    geom_jobs.py          GeometryManager: background geometry processing (status/progress in meta.json), slots, restart recovery
    routers/              system, geometries, jobs (+WS), results, reference
  tests/                  pytest + TestClient against the mock solver
python/rka_py/io/         ResultFile reader, write_result writer, angle-spec helpers
```

Storage (`RKA_DATA_DIR`):

```
geometries/<g_id>/{mesh.msh | original.<ext>, mesh_cache.npz, healed.brep + healed.json (CAD), meta.json}
jobs/<j_id>/{job.json, events.jsonl, result.h5, solver.log, meta.json}
```

`job.json` is what the solver reads (`mesh.file` is the absolute geometry path, `mesh.scale` the
upload scale); `meta.json` is the job object returned by the API; `events.jsonl` holds every solver
event plus `{"event":"status",...}` records and is replayed to WebSocket clients that connect late.

Job lifecycle: `POST /api/jobs` validates the config against the geometry (e.g. MFIE/CFIE need a
closed mesh), writes `job.json`, queues the job. A worker task starts the solver with
`asyncio.create_subprocess_exec`, reads stdout line by line (every event is stored, applied to
`progress` and broadcast), drains stderr into `solver.log`, and decides the outcome from the exit
code and `result.h5` (failure messages include the solver's `error` event or the stderr tail).
Cancellation sends SIGTERM, then SIGKILL after `RKA_KILL_TIMEOUT`. On startup, a solve that
is still running (after a crash of the server) is found by pid + start time and followed again, or its finished
result is taken over; otherwise it becomes `failed`. `queued` jobs are re-queued. Where a job runs: `backend/app/targets`.

`progress.fraction` is the overall fraction: fill 0–0.10, precondition 0.10–0.15, solve 0.15–0.95
(by completed excitations), farfield 0.95–0.98, write 0.98–1; never decreases; 1.0 when completed.
`progress.stage_fraction` carries the solver's per-stage fraction.

## Tests

From the repository root:

```bash
python tools/run_tests.py                       # every folder, one after the other; results in test-results/
python tools/run_tests.py backend python        # only these
python -m pytest backend/tests -q               # one folder with pytest alone (PYTHONPATH=.:python:surrogate)
```

Run the folders one by one: a single `pytest` call over several of them does not collect (the folders have their own
settings). Tests that need PyTorch, Gmsh or the compiled solver (`RKA_SOLVER_PATH`) are **skipped** without them; the
summary (`test-results/summary.md`) lists every skipped test with its reason. See `CONTRIBUTING.md`.
