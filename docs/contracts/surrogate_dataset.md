# Contract: surrogate training dataset (HDF5 shards)

Written by the data-generation pipeline (`python/rka_py/datagen/`, runs on TRUBA), read by the surrogate package
(`surrogate/`, trains on Colab). One family per shard set; many shards (one per array task) are merged by glob.
Units SI, angles in degrees, complex values as `_re` / `_im` float32 pairs. Conventions: docs/CONVENTIONS.md.

```
/                              attrs: format = "rka-surrogate", format_version = 1,
                                      family (str), base_geometry (str, e.g. "austin-prime-closed-duct"),
                                      param_names (str[P]), param_lo (f64[P]), param_hi (f64[P]),
                                      frequencies_hz (f64[Nf]), theta_deg (f64[Na]), phi_deg (f64[Na]),
                                      polarizations (str[Np]),  # excitation set, flattened like solver_cli.md
                                      generator_version (str), created_at (ISO8601)
/topology/triangles            i32 (Nt, 3)   shared by every design of a fixed-topology (morphing) family
/topology/rwg/edge_v0, edge_v1, tri_plus, tri_minus, vert_plus, vert_minus   i32 (N,)   (result_hdf5.md order)
/designs/<design_id>/          attrs: params (f64[P], in param_names order), split ("train"|"val"|"test"|"ood"),
                                      status ("ok"|"failed"), n_unknowns, solver_method, solve_seconds (f64[Nf]),
                                      max_rel_residual (f64[Nf]), mesh_quality (JSON str)
    vertices                   f32 (Nv, 3)   morphed mesh (m)
    sigma_m2                   f32 (Nf, Na, Np, 2)        monostatic, rx index 0 = θ, 1 = φ
    far_field_re / _im         f32 (Nf, Na, Np, 2)        complex F (V) per CONVENTIONS.md
    coeff_exc_index            i32 (Nc,)                  excitation indices (into Na*Np) with stored currents
    coeff_re / coeff_im        f32 (Nf, Nc, N)            RWG coefficients (A) of those excitations
    po/sigma_m2, po/far_field_re, po/far_field_im   (optional, low-fidelity Physical-Optics labels, same shapes)
```

- Families whose topology varies per design store `/designs/<id>/triangles` and `/designs/<id>/rwg/*` instead of
  `/topology/*` (the reader must handle both).
- A design that failed to solve keeps `status = "failed"` and no label datasets; readers skip it.
- Shards are append-only; a design id is unique across the shard set (e.g. `d000123`).
