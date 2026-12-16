"""Builds large2_v1.json: the 240 large_v1 designs (same ids / parameters / splits) solved again with every current
stored.  Train designs get their own jittered frequencies; test / ood keep the grid.  ``--n-new N`` appends N new
train designs (scrambled Sobol, seed 20262, ids after d000239; default 0).  Order: test + ood first (evaluation data early), then train.

    PYTHONPATH=python python3 cluster/truba/manifests/make_large2.py --cache-dir datagen_cache
"""
import argparse
import json
from pathlib import Path

from rka_py.datagen.profiles import PROFILES
from rka_py.datagen.sampling import per_design_sampling, plan_designs, write_manifest

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=None, help="base-mesh cache (validity check of the new designs)")
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--n-new", type=int, default=0)
    a = ap.parse_args()
    prof = PROFILES["large2"]
    v1 = json.loads((HERE / "large_v1.json").read_text())
    validate = None
    if not a.no_validate and a.n_new > 0:
        from rka_py.datagen.basemesh import build_base_mesh
        from rka_py.geometry.meshcheck import check_design
        from rka_py.geometry.morph import AircraftMorph
        bm = build_base_mesh(prof, a.cache_dir)
        morph = AircraftMorph(bm.vertices, bm.triangles)
        base_rep = check_design(bm.vertices, bm.triangles, lambda_min_m=prof.lambda_min_m)

        def validate(params):
            return bool(check_design(morph.deform(params), bm.triangles, base=base_rep,
                                     lambda_min_m=prof.lambda_min_m)["valid"])
    if a.n_new > 0:
        new = plan_designs(prof, a.n_new, 0, 0, 0, seed=20262, validate=validate, id_offset=len(v1["designs"]))
    else:                                                         # header of large_v1 with the large2 profile
        new = dict(v1, profile=prof.to_dict(), n_rejected=0, rejected=[], designs=[],
                   policy=dict(v1["policy"], coeff_rotate=bool(prof.coeff_rotate), freq_jitter=float(prof.freq_jitter),
                               freq_grid_splits=list(prof.freq_grid_splits)))
    old = [{k: d[k] for k in ("id", "params", "split", "valid")} | {"labels": None} for d in v1["designs"]]
    first = [d for d in old if d["split"] in ("test", "ood")]
    designs = first + [d for d in old if d not in first] + [
        {k: d[k] for k in ("id", "params", "split", "valid", "labels")} for d in new["designs"]]
    per_design_sampling(designs, prof, 20262)
    m = dict(new, designs=designs, seed=20262, n_rejected=new["n_rejected"], rejected=new["rejected"],
             note="large_v1 designs re-solved with every current stored"
             + (f" + {a.n_new} new train designs" if a.n_new else "") + "; test/ood first")
    write_manifest(HERE / "large2_v1.json", m)
    cnt = {}
    for d in designs:
        cnt[d["split"]] = cnt.get(d["split"], 0) + 1
    print(f"large2_v1.json: {len(designs)} designs {cnt}")


if __name__ == "__main__":
    main()
