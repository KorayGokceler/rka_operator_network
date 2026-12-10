# Contract: surrogate training dataset (HDF5 shards)

Written by the data-generation pipeline (`python/rka_py/datagen/`, runs on TRUBA), read by the surrogate package
(`surrogate/`, trains on Colab). One family per shard set; many shards (one per array task / selection round) are
merged by glob. Units SI, angles in degrees, complex values as `_re` / `_im` float32 pairs.
Conventions: docs/CONVENTIONS.md. Reference reader / merger: `rka_py.datagen.shard.ShardSet`.

```
/                              attrs: format = "rka-surrogate", format_version = 1,
                                      family (str), base_geometry (str, e.g. "austin-prime-closed-duct"),
                                      param_names (str[P]), param_lo (f64[P]), param_hi (f64[P]),
                                      frequencies_hz (f64[Nf]), theta_deg (f64[Na]), phi_deg (f64[Na]),
                                      polarizations (str[Np]),  # excitation set, flattened like solver_cli.md
                                      generator_version (str), created_at (ISO8601)
                                      # additive (v1-compatible): profile_name, profile_json (str: the whole profile),
                                      #   coeff_every (i64), round (i64: selection round, 0 = planned run), seed (i64)
/topology/triangles            i32 (Nt, 3)   shared by every design of a fixed-topology (morphing) family
/topology/rwg/edge_v0, edge_v1, tri_plus, tri_minus, vert_plus, vert_minus   i32 (N,)   (result_hdf5.md order)
/designs/<design_id>/          attrs: params (f64[P], in param_names order), split ("train"|"val"|"test"|"ood"),
                                      status ("ok"|"failed"), n_unknowns, solver_method, solve_seconds (f64[Nf]),
                                      max_rel_residual (f64[Nf]), mesh_quality (JSON str),
                                      # additive: round (i64), topology ("shared"|"own"), reason (str, failed only),
                                      #   solver_vertex_dev_m (f64: max |solved - morphed vertex|)
    vertices                   f32 (Nv, 3)   the mesh that was solved (m)
    sigma_m2                   f32 (Nf, Na, Np, 2)        monostatic, rx index 0 = θ, 1 = φ
    far_field_re / _im         f32 (Nf, Na, Np, 2)        complex F (V) per CONVENTIONS.md
    label_mask                 u8  (Nf, Na*Np)            1 = this (frequency, excitation) was simulated      [partial labels]
    solve_seconds_per_exc      f32 (Nf, Na*Np)            solver seconds of that excitation (NaN: not simulated)
    setup_seconds              f32 (Nf,)                  fill + factorisation / MLFMA setup + preconditioner + I/O of the
                                                          frequency, i.e. run total minus the sum of the excitation times
    n_iterations               i32 (Nf, Na*Np)            solver iterations (1 for direct LU), -1: not simulated
    coeff_exc_index            i32 (Nc,)                  excitation indices (into Na*Np) with stored currents
    coeff_re / coeff_im        f32 (Nf, Nc, N)            RWG coefficients (A) of those excitations; NaN where that
                                                          (frequency, excitation) was not simulated / not exported
    po/sigma_m2, po/far_field_re, po/far_field_im   (optional, low-fidelity Physical-Optics labels, same shapes)
```

Excitation index: `e = i_phi * Np + i_pol` (θ is fixed per family, so an "angle" is one φ), identical in
`label_mask`, `solve_seconds_per_exc`, `n_iterations`, `coeff_exc_index` and the flattened `sigma_m2[f]`.

## Partial labels (simulate only a fraction of designs, frequencies and excitations)

The surrogate is meant to be trained on a *fraction* of the full parametric study and to predict the rest, so a design
may be labelled only at some frequencies and excitations:

- `sigma_m2`, `far_field_*` keep their full size and are **NaN where `label_mask == 0`** (readers must mask, never
  train on NaN). `label_mask`, `solve_seconds_per_exc`, `setup_seconds` give the cost accounting: the full cost T of a
  design is `Σ_f (setup_f + Σ_e t_fe)` extrapolated with the measured means, the spent cost is the sum over labelled
  entries (+ setup of every frequency that has at least one label).
- `coeff_exc_index` lists the excitations whose RWG coefficients are stored (profile rule: every `coeff_every`-th
  excitation; for a `coeff_every` that is a multiple of `Np` the polarization alternates so that both occur). A stored
  excitation without label at some frequency is NaN there.
- Direct-LU (MoM) runs share one factorisation: the solver computes the φ × polarization hull of the request and all
  of it is labelled (`label_mask` shows exactly what was simulated). MLFMA runs are split into exact Cartesian blocks.

## Rounds and merging (active learning)

`python -m rka_py.datagen run --selection selection.json --round R` simulates an arbitrary list of
`{design_id, frequency_index, excitation_indices}` (the surrogate's `acquire` output) into NEW shards. **A design may
therefore appear in several shards** (planned run + selection rounds). Merge rule (implemented by `ShardSet`):

1. groups of one design id are ordered by (`/` attr `round`, file name); later groups are newer;
2. `status`: `ok` if any group is `ok` (a failed group never hides labels), else `failed`;
3. for every (frequency, excitation) with `label_mask == 1` in a group the value of the **latest** such group wins
   (sigma, far field, seconds, iterations); `setup_seconds` of the latest group that ran that frequency;
4. `coeff_exc_index` of the merged design is the union; coefficients merge like (3);
5. `vertices`, `params`, `split` are identical in all groups (same design id = same morph parameters).

`python -m rka_py.datagen merge --out all.h5 shards/*.h5` writes the merged view as one shard.

## Other rules

- Families whose topology varies per design store `/designs/<id>/triangles` and `/designs/<id>/rwg/*` instead of
  `/topology/*` (the reader must handle both). The writer verifies every design against `/topology` (triangles and RWG
  ordering equal) and falls back to the per-design copy when the solver re-oriented or re-ordered (`topology = "own"`).
- A design that failed to solve keeps `status = "failed"` (+ `reason`) and no label datasets; readers skip it.
  A design group without `status` is an interrupted write and must be ignored (the writer rewrites it).
- Shards are append-only; a design id is unique across the planned run (e.g. `d000123`), repeated only by selection rounds.
- `python -m rka_py.datagen export` writes a slimmer copy for Drive/Colab: identical layout, coefficients kept only for
  chosen frequencies / stored excitations (dropped chunks are never allocated and read back as NaN; attr
  `coeff_freqs_exported` lists the kept frequency indices).
- Dataset sizes: σ/F are tiny (≈ 20 kB per design and frequency set); the coefficients dominate
  (`Nf · Nc · N · 8` bytes per design).
