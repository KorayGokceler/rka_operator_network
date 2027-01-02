# Contract: result file (HDF5)

Written by `rka_solve` (C++, core/io) and by `backend/mock_solver.py`; read by the backend
(`python/rka_py/io/results.py`). Angles in degrees, σ in m². All datasets little-endian.

```
/                       attrs: format = "rka-result", format_version = 1, solver_version (str)
/meta                   attrs: frequency_hz (f64), wavelength_m (f64), n_unknowns (i64),
                               method ("mom"|"mlfma"), formulation ("EFIE"|"MFIE"|"CFIE"),
                               alpha (f64), solve_seconds (f64), total_seconds (f64),
                               peak_memory_bytes (i64), mode ("monostatic"|"bistatic"),
                               config_json (str: the full job.json as text),
                               provenance (below)
/mesh/vertices          f64 (Nv, 3)    meters (after scale)
/mesh/triangles         i32 (Nt, 3)    0-based
/excitations/theta_deg  f64 (Na,)      incidence angles (flattened product, see solver_cli.md)
/excitations/phi_deg    f64 (Na,)
/excitations/polarizations  str (Np,)  e.g. ["theta","phi"]
/rcs/sigma_m2           f64            monostatic: (Na, Np, 2)      [angle, tx_pol, rx(θ=0,φ=1)]
                                       bistatic:   (Na, Np, No, 2)  [angle, tx_pol, obs, rx]
/rcs/obs_theta_deg      f64 (No,)      bistatic only
/rcs/obs_phi_deg        f64 (No,)      bistatic only
/rcs/far_field_re       f64            same shape as sigma_m2: complex F_p (V), real part
/rcs/far_field_im       f64            imaginary part
/convergence/residuals  f64 (total,)   concatenated relative residual history of all excitations
/convergence/offsets    i64 (Na*Np+1,) excitation e owns residuals[offsets[e]:offsets[e+1]]
/convergence/iterations i32 (Na*Np,)
/convergence/converged  i32 (Na*Np,)   1 if the relative residual of the excitation met solver.tol, else 0 (also 0 for
                        solver.type "none"); direct solver: the sampled residual estimate is tested
/convergence@fallback_from_excitation  i64  optional attribute: on an open surface the automatic preconditioner stalled at
                        this excitation and a second one (ILU0) was used from there on; such problems are sensitive
/currents/excitation_index  i32 (Ns,)  which excitations have saved currents
/currents/triangle_J_re f64 (Ns, Nt, 3) surface current vector at triangle centroids (A/m), real
/currents/triangle_J_im f64 (Ns, Nt, 3) imaginary part
/currents/coefficients_re, coefficients_im  f64 (Nc, N)   RWG coefficients (A) of the excitations listed in
                        /currents/coefficient_excitation_index i32 (Nc,)   (outputs.save_coefficients; may differ from
                        /currents/excitation_index, which belongs to the triangle_J datasets)
/mesh/rwg/edge_v0, edge_v1     i32 (N,)  vertices of the RWG edge (0-based, into /mesh/vertices)
/mesh/rwg/tri_plus, tri_minus  i32 (N,)  T+ / T- triangles (current flows T+ -> T-)
/mesh/rwg/vert_plus, vert_minus i32 (N,) free vertices of T+ / T-
                        (only with outputs.save_rwg; the ordering IS the unknown ordering of the solve.
                         /mesh/vertices and /mesh/triangles are the mesh actually solved, after orientation fixes.)
/operator/rhs_re, rhs_im       f64 (Na*Np, N)  right-hand side v_e of every excitation (outputs.save_rhs), same row
                        weights as the system matrix (CFIE: alpha V^E + (1-alpha) eta0 V^H);  /operator/rhs_index i32
/operator/applied_re, applied_im  f64 (M, N)  y_m = Z x_m for the vectors of outputs.apply_operator (dense matrix or
                        MLFMA operator, same formulation as the solve); /operator/applied_index i32 (M,) = the
                        excitation_index labels of the input file. Z x - v is the residual of a candidate solution x.
```

## Provenance (attributes of /meta)

```
git_commit    str   commit of the solver sources (40 hex characters), or "unknown" (built without its git checkout)
git_dirty     i64   1 = tracked files had local changes when built, 0 = clean, -1 = unknown
compiler      str   compiler and version, e.g. "GNU 13.3.0"
build_flags   str   build type and compiler flags without warnings and paths; flags of the numerical libraries after ";"
created_at    str   start of the result file, UTC, "YYYY-MM-DDTHH:MM:SSZ"
mesh_sha256   str   SHA-256 of the mesh file (64 lower-case hex, as `sha256sum`), or "unknown"
threads       i64   OpenMP threads of the run
tolerance     f64   solver.tol of the job
```

No host or user name is written. These attributes and `/convergence/converged` are optional for readers: files of
older solvers and of `backend/mock_solver.py` do not have them (show "unknown"). `rka_solve` writes all of them.
A build from exported sources (container image) can give the commit: `-DRKA_GIT_COMMIT=... -DRKA_GIT_DIRTY=0|1`.

Groups that are not produced (e.g. `/currents` with save_currents = none) are simply absent.
