# Contract: result file (HDF5)

Written by `rka_solve` (C++, core/io) and by `backend/mock_solver.py`; read by the backend
(`python/rka_py/io/results.py`). Angles in degrees, σ in m². All datasets little-endian.

```
/                       attrs: format = "rka-result", format_version = 1, solver_version (str)
/meta                   attrs: frequency_hz (f64), wavelength_m (f64), n_unknowns (i64),
                               method ("mom"|"mlfma"), formulation ("EFIE"|"MFIE"|"CFIE"),
                               alpha (f64), solve_seconds (f64), total_seconds (f64),
                               peak_memory_bytes (i64), mode ("monostatic"|"bistatic"),
                               config_json (str: the full job.json as text)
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

Groups that are not produced (e.g. `/currents` with save_currents = none) are simply absent.
