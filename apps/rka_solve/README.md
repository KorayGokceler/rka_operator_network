# rka_solve — the solver command line tool

```
rka_solve --config job.json --output result.h5 [--threads N]
rka_solve --version
```

Implements `docs/contracts/solver_cli.md` (job.json, JSON-lines events) and `docs/contracts/result_hdf5.md`
(result file). The backend (`backend/app/jobs.py`) starts it as a subprocess; the binary is found at
`build/*/apps/rka_solve/rka_solve` or via `RKA_SOLVER_PATH`.

Build:

```bash
cmake -S . -B build/cli -DCMAKE_BUILD_TYPE=Release
cmake --build build/cli -j2 --target rka_solve        # + rka_io_tests for the unit tests
```

`rka_solve` links `rka_mlfma` only `if(TARGET rka_mlfma)` (then `RKA_HAVE_MLFMA=1`; configure with
`-DRKA_SOLVE_USE_MLFMA=OFF` to build the dense-MoM-only variant although `core/mlfma` exists). Without it,
`method: "mlfma"` ends with the error event `MLFMA bu derlemede yok` (exit 3) and `method: "auto"` falls back to
dense MoM (with a note on stderr) as long as the dense matrix fits into the available memory.

## Streams and files

* **stdout**: only JSON lines (flushed after every line). The program keeps a private duplicate of fd 1 for the
  events and redirects fd 1 to stderr, so stray prints of any library cannot corrupt the stream.
* **stderr**: human readable logs (mesh warnings, non-converged excitations, ...).
* **result file**: written to `<output>.tmp` and renamed to `<output>` at the very end, so a cancelled or failed run
  never leaves a partial result (nor a `.tmp` file). The `done` event carries the absolute path.
* `--threads N`: OpenMP threads (default: all). `--threads=N` is accepted too.

## Exit codes

| code | meaning |
|---|---|
| 0 | success, result written, `done` event sent |
| 1 | runtime failure: out of memory, I/O error, unexpected exception (error event sent) |
| 2 | bad command line, unreadable / invalid `job.json`, unreadable mesh file |
| 3 | valid input that cannot be solved: CFIE/MFIE on an open surface (or inward normals), MLFMA requested but not built, `direct` with MLFMA, dense matrix does not fit in memory |
| 143 | SIGTERM (cancellation by the backend) |
| 130 | SIGINT |

Every non-zero exit is preceded by exactly one `{"event":"error","message":"..."}` line (Turkish messages, like
the backend's). On SIGTERM/SIGINT the Krylov solvers stop after the current iteration (`SolverOptions::stop_flag`
+ callback). Dense fill, LU and the MLFMA setup cannot be interrupted, so a watchdog thread terminates the process
~0.3 s after the signal if the main thread has not wound down by itself; either way the temporary file is removed
and the error event `SIGTERM ile durduruldu` is sent.

An exception that leaves a parallel region (in practice: out of memory inside a parallel loop) cannot be caught;
OpenMP ends it with `std::terminate`. A terminate handler in `main.cpp` then removes the `.tmp` file, writes the
`error` event (`Bellek yetersiz (std::bad_alloc)`) and exits with code 1, using only `write` and `unlink`.
Not covered: the OpenMP runtime failing to start its threads (it prints its own message and ends the process), and
a crash by signal.

## Pipeline and events

```
start -> mesh -> setup -> stage fill -> (progress) -> stage precondition -> (progress) -> stage solve
      -> iteration* / excitation_done per excitation -> stage farfield -> stage write -> done
```

* `mesh`: `max_edge_wavelengths` = longest edge / wavelength, `n_unknowns` = RWG count.
* `setup` (mom): sent before the fill, `levels = 0`, `memory_bytes` = N^2 * 16 (dense matrix).
  For MLFMA the operator is built first (`stage fill`, progress from the operator callback with sub-stage in the
  extra field `detail`: tree / near_field / translation / patterns, mapped onto one 0..1 bar); `setup` is sent when
  it exists because `levels` and `memory_bytes` are only known then.
* `progress.fraction` is the fraction **within the stage** (0..1, as in the mock); the backend maps it to overall
  progress. Dense fill reports 0 and 1 only (`assemble_dense` has no callback).
* `iteration` events carry (excitation, n_excitations, iteration, residual) and are throttled to <= 10/s
  (first iteration of excitation 0 always sent); `excitation_done` is sent for every excitation.
* The far field is evaluated right after each excitation is solved (inside the `solve` stage); the `farfield`
  stage event marks the collection of the results.

## Selection policy

| setting | `auto` resolves to |
|---|---|
| `formulation.type` | CFIE (alpha from job, default 0.5) for closed surfaces, EFIE for open ones. MFIE/CFIE on open surfaces: error (exit 3) |
| `method` | `mom` if N <= 15000 else `mlfma`. (Not built: `mom`, if the dense matrix needs <= 90 % of the available memory, else error.) An explicit `mom` is refused (exit 3) if N^2 * 16 B exceeds 90 % of `MemAvailable` / the cgroup limit |
| `solver.type` | `mom` -> `direct`, `mlfma` -> `gmres` |
| `solver.preconditioner` | `direct`: none. MLFMA, and every iterative solve on an **open surface**: **SAI** of the near field (see below). Iterative on dense MoM of a closed body: **block-Jacobi** (spatial boxes of ~64 unknowns from a uniform grid over the RWG edge midpoints, double precision LU of the dense diagonal blocks). |
| `solver.restart` | the job's value; at least 100 for EFIE with MLFMA and for every open surface |

Details:

* **mom + direct** (`auto` or `direct`): `assemble_dense`, in-place partial-pivoting LU (`DenseLUSolver`, a single N^2
  buffer), all right-hand sides solved in chunks (<= 256 MB of RHS + solution). A direct solve has no iteration
  history: `iterations = 1` and the stored/reported residual is **estimated** from 96 equally spaced rows of the
  original matrix (`||b_S - Z_S x|| / ||b_S||`, rows copied before the factorisation), i.e. a real but sampled
  check (typically ~1e-15).
* **mom + gmres/fgmres/bicgstab**: Krylov solver on `DenseOperator`. `ilu0` / `sai` on dense MoM use a sparse
  matrix with the entries between a box and its 26 neighbouring boxes (~64 unknowns per box; open surfaces: 0.25 wavelength); `block_jacobi` as above; `none`/`jacobi`
  straightforward.
* **mlfma**: `MlfmaOperator` (`digits`, `leaf_box_wavelengths`, `near_field_precision` from `job.mlfma`), RHS from
  `plane_wave_rhs(op.assembler(), ...)` so scaling matches. `ilu0` uses the domain-decomposed variant (one part per
  OpenMP thread), `sai` uses `pattern_max_nnz = 30`, `matrix_max_nnz = 40`.
* **Open surfaces** (`near_precond_config`): the SAI pattern of a row is 1/12 of its near-field entries, between 30 and 90
  (`SAIOptions::adaptive_fill`), and `ilu0` runs in one part with the diagonal shift 0.1j. With 30 entries everywhere the
  iteration stalls on meshes finer than about lambda/15; block-Jacobi stalls already at lambda/10. Measurements:
  `core/mlfma/README.md`, "Open surfaces". Closed bodies keep the fixed settings above.
* **Warm start** (Krylov): the first guess of an excitation is the solution of the previous excitation with the same
  polarisation, but only if `||b - b_prev|| < 0.7 ||b||` (then the initial residual provably shrinks); otherwise
  zero. Excitations are ordered `e = i_angle * n_pol + i_pol`, so a monostatic sweep warm-starts angle by angle.
* A Krylov excitation that does not reach `tol` is **not** fatal: the true residual is reported in
  `excitation_done.residual`, a warning goes to stderr, and the result is still written.
* Residual histories (`/convergence`) are the implicit relative residuals per iteration. An excitation that is
  already converged by its warm start (zero iterations) stores one entry (the true residual).

## Outputs

* RCS: monostatic -> sigma for both receive polarisations at the incidence direction `(Na, Np, 2)`;
  bistatic -> sigma over the observation grid `(Na, Np, No, 2)`. Complex far fields in `far_field_re/im`.
  Far field: 6-point rule per triangle (`FarFieldEvaluator`).
* Currents at triangle centroids (`currents_at_centroids`): `save_currents` none | first | all; they are streamed
  into the file one excitation at a time (gzip level 1). `save_coefficients` (`false | true | {"every": k} | [indices]`)
  stores the RWG coefficients `(Nc, N)` of the selected excitations in `/currents/coefficients_re/im`, with
  `/currents/coefficient_excitation_index`; it is independent of `save_currents`. `save_rwg: true` writes the RWG
  topology (`/mesh/rwg/*`, solver unknown ordering) next to the mesh that was actually solved.
* `solver.initial_guess` (HDF5, see `docs/contracts/solver_cli.md`): per-excitation Krylov start vectors, e.g. a surrogate
  prediction; an exact guess gives 0 iterations.
* `/meta`: `config_json` is the job.json text verbatim; `solve_seconds` covers the whole solve stage (including the
  far-field evaluation), `total_seconds` the whole run, `peak_memory_bytes` is `ru_maxrss`.

## Examples

```bash
# monostatic theta sweep of a sphere, both polarisations (dense MoM + LU, ~1 s for N = 1080)
cat > job.json <<'EOF'
{ "mesh": {"file": "/abs/sphere.msh"}, "frequency_hz": 1e9,
  "excitation": {"mode": "monostatic", "theta_deg": {"start": 0, "stop": 180, "step": 5}, "phi_deg": 0} }
EOF
build/cli/apps/rka_solve/rka_solve --config job.json --output result.h5 --threads 2

# bistatic pattern, GMRES with block-Jacobi, currents of all excitations
{ "mesh": {"file": "/abs/body.msh", "scale": 0.001}, "frequency_hz": 3e9,
  "solver": {"type": "gmres", "preconditioner": "block_jacobi", "tol": 1e-4},
  "excitation": {"mode": "bistatic", "theta_deg": 30, "phi_deg": 0, "polarizations": ["theta"]},
  "observation": {"theta_deg": {"start": 0, "stop": 180, "step": 1}, "phi_deg": [0, 90]},
  "outputs": {"save_currents": "all", "save_coefficients": true} }

python validation/compare.py result.h5 --reference mie --radius 0.15      # check a sphere result
```

## Code map

| file | content |
|---|---|
| `core/io` (`rka_io`) | `job.hpp` (JobConfig, angle specs, validation), `events.hpp` (thread-safe JSON-lines emitter with throttling), `result_writer.hpp` (streaming HDF5 writer) |
| `main.cpp` | argument parsing, fd juggling, signal handlers, watchdog, exit codes |
| `solve_job.cpp` | pipeline: mesh, policy resolution, dense/MLFMA paths, Krylov loop, far field collector |
| `spatial.cpp` | uniform-grid grouping of the unknowns for dense-MoM preconditioners |

Tests: `build/cli/core/io/rka_io_tests` (gtest: angle specs, config defaults/validation, events, HDF5 round trip with
the C API) and `python -m pytest tests/integration` (runs the binary: event order, Mie / PO comparison, formats,
errors, SIGTERM/SIGINT, `validation/compare.py`).
