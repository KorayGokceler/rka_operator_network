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
/currents/coefficients_re, coefficients_im  f64 (Ns, N)   optional RWG coefficients
```

Groups that are not produced (e.g. `/currents` with save_currents = none) are simply absent.
