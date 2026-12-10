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
                                     // auto: mom -> direct (LU, all excitations reuse one factorization);
                                     //       mlfma -> gmres
    "restart": 50, "tol": 1e-3, "max_iter": 1000,
    "preconditioner": "auto"         // auto | none | block_jacobi | ilu0 | sai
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
    "save_rwg": false                  // write the RWG topology (/mesh/rwg) — needed by the surrogate
  }
}
```

Angle specs: a number, a list of numbers, or `{start, stop, step}` (inclusive stop, tolerant to
floating point). The incidence set is the **Cartesian product** θ-list × φ-list with θ varying
fastest: `i_angle = i_phi * n_theta + i_theta`.
The bistatic observation set uses the same rule: `i_obs = i_phi * n_theta + i_theta`.

## stdout events (JSON Lines)

```jsonc
{"event":"start","version":"0.1.0","threads":4}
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
