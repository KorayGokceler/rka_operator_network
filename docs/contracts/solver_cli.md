# Contract: `rka_solve` command-line solver

The backend runs the C++ solver as a **separate process**. The backend's mock solver
(`backend/mock_solver.py`) implements exactly the same contract so frontend/backend can be
developed before the real solver exists.

```
rka_solve --config job.json --output result.h5 [--threads N]
```

- Exit code 0 on success, non-zero on failure.
- **stdout**: one JSON object per line (JSON Lines), flushed after every line. Nothing else is
  written to stdout. Human-readable logs go to stderr.
- SIGTERM must stop the solver promptly (backend uses it for job cancellation).

## job.json

```jsonc
{
  "mesh": {
    "file": "/abs/path/geometry.msh",   // .msh (Gmsh v2/v4 ASCII), .stl (ASCII/binary), .obj
    "scale": 1.0                        // multiply coordinates to get meters
  },
  "frequency_hz": 3.0e8,
  "formulation": { "type": "auto", "alpha": 0.5 },   // auto | EFIE | MFIE | CFIE
  "method": "auto",                                  // auto | mom | mlfma  (auto: mom if N <= 15000)
  "mlfma": { "digits": 3, "leaf_box_wavelengths": 0.25, "near_field_precision": "single" },
  "solver": {
    "type": "auto",                  // auto | gmres | fgmres | bicgstab | direct (direct only with mom)
                                     //   | none (no solve: only the operator outputs below; RCS NaN)
                                     // auto: mom -> direct (LU, all excitations reuse one factorization);
                                     //       mlfma -> gmres
    "restart": 50, "tol": 1e-3, "max_iter": 1000,
    "block_size": 1,                 // 8, 16, ... 64: MLFMA + GMRES solves that many excitations together (block GMRES;
                                     // restart = block steps kept, 64 bytes x N each per 8 excitations); needs rka_solve >= 0.2
    "preconditioner": "auto",        // auto | none | block_jacobi | ilu0 | sai
                                     // auto: mlfma or an open surface -> sai; dense iterative on a closed body -> block_jacobi
    "initial_guess": "/abs/guess.h5" // optional: Krylov initial guess x0 per excitation (see below); ignored by `direct`
  },
  "excitation": {
    "mode": "monostatic",            // monostatic | bistatic
    "theta_deg": { "start": 0, "stop": 180, "step": 1 },   // or a number, or an explicit list
    "phi_deg": 0,
    "polarizations": ["theta", "phi"]
  },
  "observation": {                   // bistatic only
    "theta_deg": { "start": 0, "stop": 180, "step": 1 },
    "phi_deg": 0
  },
  "outputs": {
    "save_currents": "first",          // none | first | all   (triangle-centroid J for display)
    "save_coefficients": false,        // false | true(=all) | {"every": k} | [excitation indices]
    "save_rwg": false,                 // write the RWG topology (/mesh/rwg) — needed by the surrogate
    "save_rhs": false,                 // write the right-hand side of every excitation (/operator/rhs_*)
    "apply_operator": "/abs/vec.h5"    // optional: write y = Z x for every vector x of this file (/operator/applied_*)
    // save_coefficients false | true | {"every": k} -> excitations 0, k, 2k, ... | [3, 17, ...] (indices into Na*Np);
    // independent of save_currents (coefficients are stored in /currents/coefficients_* with their own index)
  }
}
```

Open surfaces (the mesh has boundary edges, so EFIE): with an iterative solver `restart` is at least 100, the pattern of `sai`
grows with the local mesh density and `ilu0` uses a diagonal shift, whatever the job says; results of closed bodies do not
depend on this (apps/rka_solve/README.md, "Selection policy"). An excitation that misses `tol` does not fail the job:
`/convergence/converged` of the result is 0 for it and the backend reports it (`not_converged`).

Angle specs: a number, a list of numbers, or `{start, stop, step}` (inclusive stop, tolerant to
floating point). The incidence set is the **Cartesian product** θ-list × φ-list with θ varying
fastest: `i_angle = i_phi * n_theta + i_theta`.
The bistatic observation set uses the same rule: `i_obs = i_phi * n_theta + i_theta`.

### `solver.initial_guess` (warm start from a surrogate prediction)

HDF5 file with the RWG coefficients (A, solver unknown ordering, same N as the job's mesh) of some excitations:

```
excitation_index  i32 (Nexc,)    excitation e = i_angle * n_pol + i_pol of this job
coeff_re, coeff_im  f32|f64 (Nexc, N)
```

For every excitation listed there the Krylov solver (gmres / fgmres / bicgstab, dense or MLFMA) starts from that
vector instead of its own warm start (previous excitation of the same polarisation); excitations not listed behave as
before. If the guess already satisfies `tol` the excitation reports `iterations: 0`. The direct (LU) solver ignores the
option. A missing file, missing datasets or a width different from N is an input error (exit code 2). Rows are read
lazily, so the file may be far larger than memory. Not exposed through the backend REST API (server paths).
`python -m rka_surrogate.export_guess` writes this file from a trained surrogate.

### Operator outputs (`outputs.save_rhs`, `outputs.apply_operator`, `solver.type: "none"`)

For reduced-basis / projection workflows (docs/arsiv/hybrid-subspace.md): a candidate solution x (surrogate
prediction, physical optics, phase-shifted neighbour current) is scored and combined through its operator image Z x.
`apply_operator` reads a file in the `initial_guess` layout (`excitation_index` i32 (M,) = free row labels,
`coeff_re` / `coeff_im` (M, N)) and writes `y_m = Z x_m` (one dense or MLFMA matvec per row, the formulation of the
job) to `/operator/applied_*`; `save_rhs` writes every `v_e`. With `solver.type = "none"` nothing is solved (cost:
operator setup + M matvecs). Applying the identity (M = N) dumps the dense matrix of a small problem
(`/operator/applied` row m = column m of Z).

## stdout events (JSON Lines)

```jsonc
{"event":"start","version":"0.2.0","threads":4}
{"event":"mesh","n_vertices":1234,"n_triangles":2464,"n_unknowns":3696,"closed":true,
 "max_edge_wavelengths":0.098,"bbox_min":[..],"bbox_max":[..]}
{"event":"setup","method":"mlfma","formulation":"CFIE","levels":7,"memory_bytes":123456}
{"event":"stage","stage":"fill|precondition|solve|farfield|write","message":"..."}
{"event":"progress","stage":"fill","fraction":0.42}
{"event":"iteration","excitation":3,"n_excitations":362,"iteration":17,"residual":2.1e-3}
{"event":"excitation_done","excitation":3,"n_excitations":362,"iterations":24,"residual":9.1e-4,"seconds":1.9}
{"event":"done","output":"/abs/path/result.h5","seconds":123.4,"peak_memory_bytes":987654321}
{"event":"error","message":"..."}
```

`iteration` events may be throttled (at most ~10 per second).
Events may carry extra fields (e.g. `detail` on `progress`); consumers must ignore unknown fields.
For MLFMA the `setup` event is emitted after the operator is built (levels / memory are known only then).
With the direct (LU) solver each excitation reports `iterations: 1` and a residual estimated from
sampled rows of the original matrix.
An "excitation" is one (incidence angle, polarization) pair:
`excitation = i_angle * n_pol + i_pol`.
