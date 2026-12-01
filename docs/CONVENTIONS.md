# Physical & Numerical Conventions (binding for ALL modules)

Every module (C++ core, Python analytic/validation, backend, frontend) MUST follow these.
If a module needs a convention not listed here, add it here in the same change.

## Units
- SI everywhere internally: meters, Hz, seconds. Angles are **radians in C++**, **degrees in
  JSON / HDF5 / REST / UI** (field names end with `_deg`).
- RCS stored as **σ in m²** (`sigma_m2`). dBsm = 10·log10(σ / 1 m²) is computed at display time
  (backend may also provide it; floor at -400 dBsm for σ = 0).

## Time-harmonic convention
- **exp(+jωt)** (engineering convention). Fields propagate as exp(-j k·r).
- Free-space Green's function: `G(R) = exp(-jkR) / (4πR)`, k = 2πf/c0, η0 = μ0·c0.
- Constants are in `core/common/include/rka/types.hpp` (`rka::phys`). Python uses
  `scipy.constants` values (identical to CODATA 2018 used there).

## Coordinates and angles
- Spherical: θ measured from +z, φ measured from +x toward +y.
- r̂ = (sinθcosφ, sinθsinφ, cosθ), θ̂ = (cosθcosφ, cosθsinφ, −sinθ), φ̂ = (−sinφ, cosφ, 0).

## Incident plane wave
- Specified by the direction it **comes from**: (θi, φi). Propagation vector k̂i = −r̂(θi, φi).
- Polarization `"theta"` → ê = θ̂(θi, φi); `"phi"` → ê = φ̂(θi, φi). Amplitude E0 = 1 V/m.
- E_inc(r) = ê · exp(−j k k̂i·r) = ê · exp(+j k r̂(θi,φi)·r).
- H_inc(r) = (1/η0) k̂i × E_inc(r).
- Example: θi = 0 → wave travels toward −z (comes from +z). θi = 180° → travels toward +z.

## Scattered far field and RCS
- E_s(r) ≈ (exp(−jkr)/r) · F(θ, φ),  F = F_θ θ̂ + F_φ φ̂.
- For surface current J on S:
  F(r̂) = −(jkη0 / 4π) · (I − r̂r̂) · ∫_S J(r') exp(+jk r̂·r') dS'
- σ_pq(θ,φ) = 4π |F_p|² / |E0|², where **p = receive** polarization (θ or φ) and
  **q = transmit** (incident) polarization.
- Monostatic: observation direction = incidence direction (θ, φ) = (θi, φi).
- Bistatic: forward-scattering direction is r̂ = k̂i = −r̂(θi, φi).

## Surface, normals, basis functions
- Triangular surface meshes. For closed bodies, triangle normals point **outward** (vertex order
  counter-clockwise seen from outside). Geometry module must check / fix orientation.
- RWG basis f_n on edge n shared by triangles T+ (free vertex p+) and T− (free vertex p−):
  f_n = (l_n / 2A±)·(±)(r − p±) in T±; current flows from T+ to T−. Boundary edges of open
  surfaces carry no unknown.
- Unknown ordering = RWG edge index; this is the index used in all vectors and in HDF5.

## Integral equations (PEC)
- EFIE: n̂×n̂×(E_inc + E_s[J]) = 0 tested as  ⟨f_m, E_s[J]⟩_t = −⟨f_m, E_inc⟩.
  Galerkin: Z_mn = jkη0 ∫∫ [ f_m·f_n − (1/k²)(∇·f_m)(∇·f_n) ] G dS dS', V_m = ∫ f_m·E_inc dS.
  (sign/scaling details are owned by core/mom, but the scaling of CFIE below is fixed.)
- MFIE: J − n̂ × PV∫ J × ∇'G dS' ·…  i.e.  ½J − n̂×K[J] = n̂×H_inc (closed surfaces only).
- **CFIE = α·EFIE + (1−α)·η0·MFIE**, default α = 0.5, both parts tested with f_m, EFIE part
  normalized so that both parts have comparable magnitude (document the exact scaling in
  core/mom/README.md).
- Default formulation: CFIE for closed bodies, EFIE for open bodies (auto-detected).

## Discretization guideline
- Default mesh size: edge length ≈ λ/10 at the highest simulated frequency.
- Estimated unknowns N ≈ 1.5 · (number of triangles) for closed surfaces.

## Performance targets (phase 1)
- **N = 1,000,000 unknowns** with MLFMA on a 4-core / 15 GB RAM workstation
  (≈ 30λ diameter PEC sphere). Memory budget for the whole solve: **≤ 12 GB**.
- Matrix-vector product accuracy of MLFMA vs. dense MoM: relative error ≤ 1e-3 (3 digits).
- Iterative solve tolerance default: relative residual 1e-3 (configurable).
