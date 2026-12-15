"""Structural plausibility of the Drive shard from its size alone (the file could not be downloaded):
bytes expected for D designs of the 'large' profile with the PRIME base topology (contract surrogate_dataset.md)."""
import sys, json, os
for _p in (os.path.join(os.path.dirname(__file__), "..", "..", "..", "python"),          # repo: docs/validation/scripts
           os.path.join(os.path.dirname(__file__), "..", "..", "wt_valid", "python")):   # scratch layout
    if os.path.isdir(os.path.join(_p, "rka_py")):
        sys.path.insert(0, _p)
from rka_py.datagen.profiles import get_profile
p = get_profile("large")
Nf, Na, Np, Ne = p.n_freq, p.n_phi, p.n_pol, p.n_exc
Nc = len(p.coeff_excitations())
N, Nv, Nt = 66474, 22160, 44316          # PRIME base mesh of the large profile (datagen cache, prime_base.obj)
per_design = (Nf * Nc * N * 8            # coeff_re/im f32
              + Nf * Na * Np * 2 * 4 * 3 # sigma, F re, F im f32
              + Nf * Ne * (1 + 4 + 4)    # label_mask u8, n_iterations i32, solve_seconds_per_exc f32
              + Nf * 4 + Nc * 4 + Nv * 3 * 4)
shared = Nt * 3 * 4 + 6 * N * 4
actual = 93488847
out = dict(n_freq=Nf, n_phi=Na, n_pol=Np, n_exc_per_freq=Ne, n_coeff_exc=Nc, coeff_exc=p.coeff_excitations().tolist(),
           per_design_bytes=per_design, shared_topology_bytes=shared,
           expected_1_design=per_design + shared, actual=actual, overhead_bytes=actual - per_design - shared,
           designs_if_uncompressed=(actual - shared) / per_design)
print(json.dumps(out, indent=1))
json.dump(out, open("out/drive_size_check.json", "w"), indent=1)
