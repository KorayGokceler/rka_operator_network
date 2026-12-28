"""``python -m rka_py.datagen`` command line: plan | run | inspect | merge | base | render | budget."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .profiles import PROFILES, Profile, get_profile

PLAN_DEFAULTS = {"pilot": (210, 45, 45, 30), "large": (200, 0, 20, 20), "large2": (200, 0, 0, 0),
                 "ship1": (120, 12, 12, 6), "uav1": (960, 32, 32, 0), "uav2": (192, 32, 32, 0)}
# large2_v1.json: see cluster/truba/manifests/make_large2.py


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def _profile(args: argparse.Namespace) -> Profile:
    ov = {}
    if getattr(args, "mesh_edge_mm", None):
        ov["mesh_edge_m"] = args.mesh_edge_mm * 1e-3
    if getattr(args, "threads", None):
        ov["threads"] = args.threads
    return get_profile(args.profile, **ov)


def _base(args: argparse.Namespace, profile: Profile):
    from ..geometry.families import is_remeshed
    from .basemesh import BaseMesh, build_base_mesh, load_base_mesh

    if is_remeshed(profile.base_geometry):
        return BaseMesh(None, None, {"n_unknowns": "own mesh per design"})
    if getattr(args, "base_mesh", None):
        return load_base_mesh(args.base_mesh)
    return build_base_mesh(profile, args.cache_dir, getattr(args, "cad", None), log=_log)


# ---------------------------------------------------------------------------------------------
def cmd_base(args: argparse.Namespace) -> int:
    from .basemesh import build_base_mesh

    from ..geometry.families import is_remeshed

    p = _profile(args)
    if is_remeshed(p.base_geometry):
        print(json.dumps({"base_geometry": p.base_geometry, "note": "every design is meshed on its own: no base mesh"}))
        return 0
    bm = build_base_mesh(p, args.cache_dir, args.cad, force=args.force, log=_log)
    print(json.dumps(bm.info, indent=1))
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    from .sampling import write_manifest

    m = _plan(args)
    write_manifest(args.out, m)
    cnt: dict[str, int] = {}
    for dd in m["designs"]:
        cnt[dd["split"]] = cnt.get(dd["split"], 0) + 1
    _log(f"manifest {args.out}: {len(m['designs'])} designs {cnt}, rejected by validity: {m['n_rejected']}")
    return 0


def cmd_meshes(args: argparse.Namespace) -> int:
    from ..geometry.families import is_remeshed
    from .meshes import build_meshes
    from .sampling import read_manifest, write_manifest

    if args.from_manifest:
        m = read_manifest(args.from_manifest)
        build_meshes(Profile.from_dict(m["profile"]), lambda _: m, Path(args.out), args.jobs, None, True, _log)
        lost = [d["id"] for d in m["designs"] if not (Path(args.out) / f"{d['id']}.npz").is_file()]
        _log(f"{len(m['designs']) - len(lost)} of {len(m['designs'])} meshes in {args.out}" + (f"; missing: {lost}" if lost else ""))
        return 1 if lost else 0
    if not args.manifest:
        raise SystemExit("--manifest (new plan) or --from-manifest (finished plan) is needed")
    p = _profile(args)
    if not is_remeshed(p.base_geometry):
        raise SystemExit(f"profile {p.name}: its designs share one base mesh, there is nothing to mesh beforehand")
    m = build_meshes(p, lambda accept: _plan(args, accept), Path(args.out), args.jobs, args.max_unknowns, log=_log)
    write_manifest(args.manifest, m)
    _log(f"manifest {args.manifest}: {len(m['designs'])} designs, all with a checked mesh in {args.out}")
    return 0


def _plan(args: argparse.Namespace, accept: Any = None) -> dict[str, Any]:
    """The manifest of the ``plan`` options; ``accept(params)``: an extra validity test (remeshed families)."""
    from ..geometry.families import is_remeshed, make_morph
    from ..geometry.meshcheck import check_design
    from .sampling import plan_designs

    p = _profile(args)
    d = PLAN_DEFAULTS.get(p.name, PLAN_DEFAULTS["pilot"])
    n_train, n_val, n_test, n_ood = (args.n_train if args.n_train is not None else d[0],
                                     args.n_val if args.n_val is not None else d[1],
                                     args.n_test if args.n_test is not None else d[2],
                                     args.n_ood if args.n_ood is not None else d[3])
    validate = None
    if is_remeshed(p.base_geometry):
        from ..geometry.uav import spec_from_params

        def validate(params: dict[str, float]) -> bool:              # noqa: F811 - the mesh itself is checked by `run`
            return not spec_from_params(params).problems() and (accept is None or accept(params))
    elif not args.no_validate:
        bm = _base(args, p)
        morph = make_morph(p.base_geometry, bm.vertices, bm.triangles)
        base_rep = check_design(bm.vertices, bm.triangles, lambda_min_m=p.lambda_min_m)

        def validate(params: dict[str, float]) -> bool:
            rep = check_design(morph.deform(params), bm.triangles, base=base_rep, lambda_min_m=p.lambda_min_m)
            return bool(rep["valid"])
    return plan_designs(p, n_train, n_val, n_test, n_ood, seed=args.seed, ood_margin=args.ood_margin, test_seed=args.test_seed,
                        frac_exc=args.frac_exc, frac_freq=args.frac_freq, n_test_full=args.n_test_full,
                        validate=validate, id_offset=args.id_offset, n_angles=args.angles,
                        sweep_freqs=[int(f) for f in args.sweep_freqs.split(",")] if args.sweep_freqs else None,
                        eval_first=args.eval_first,
                        sweep_splits=args.sweep_splits.split(",") if args.sweep_splits else ())


def _selection_map(path: str | Path) -> dict[str, dict[int, set[int]]]:
    sel = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(sel, dict) and "selection" in sel:
        sel = sel["selection"]
    out: dict[str, dict[int, set[int]]] = {}
    for item in sel:
        out.setdefault(str(item["design_id"]), {}).setdefault(int(item["frequency_index"]), set()).update(
            int(e) for e in item["excitation_indices"])
    return out


def cmd_run(args: argparse.Namespace) -> int:
    from .run_design import DesignRunner
    from .sampling import design_label_map, design_profile, read_manifest
    from .shard import ShardWriter

    man = read_manifest(args.manifest)
    p = Profile.from_dict(man["profile"])
    if args.threads:
        p.threads = args.threads
    by_id = {d["id"]: d for d in man["designs"]}
    if args.selection:
        sel = _selection_map(args.selection)
        missing = [d for d in sel if d not in by_id]
        if missing:
            raise SystemExit(f"selection references designs not in the manifest: {missing[:5]}")
        ids = sorted(sel)
        label_maps = {d: {f: sorted(es) for f, es in sel[d].items()} for d in ids}
    else:
        ids = [d["id"] for d in man["designs"]]
        label_maps = {d: design_label_map(by_id[d], p) for d in ids}
    if args.designs:
        keep = set(args.designs.split(","))
        ids = [d for d in ids if d in keep]
    if args.splits:
        ids = [d for d in ids if by_id[d]["split"] in args.splits.split(",")]
    ids = ids[args.start:args.start + args.count] if args.count is not None else ids[args.start:]
    if args.queue:
        return _run_queue(args, man, p, by_id, ids, label_maps)
    if not args.out:
        raise SystemExit("--out (one shard) or --queue (shared work queue) is needed")
    out = Path(args.out)
    work = Path(args.work_dir) if args.work_dir else out.parent / ("work_" + out.stem)
    bm = _base(args, p)
    runner = DesignRunner(p, bm.vertices, bm.triangles, work, solver=args.solver, threads=args.threads,
                          keep_work=args.keep_work, log=_log, validate_geometry=not args.no_validate)
    deadline = time.monotonic() + args.time_budget_h * 3600 if args.time_budget_h else None
    _log(f"profile {p.name}: N={bm.info.get('n_unknowns', '?')}, {len(ids)} designs, shard {out}, work {work}, "
         f"threads {runner.threads}, solver {runner.solver}")
    n_ok = n_fail = n_skip = n_pending = 0
    with ShardWriter(out, p, round_index=args.round, manifest_seed=int(man.get("seed", 0)),
                     param_names=man["param_names"], param_lo=man["param_lo"], param_hi=man["param_hi"]) as w:
        for k, did in enumerate(ids):
            if w.has_design(did):
                n_skip += 1
                continue
            if deadline is not None and time.monotonic() > deadline:
                n_pending += len(ids) - k
                _log("wall-time budget used up; remaining designs stay pending (re-run the same command to resume)")
                break
            d = by_id[did]
            t0 = time.monotonic()
            res = runner.run_design(did, d["params"], d["split"], label_maps[did], deadline=deadline,
                                    round_index=args.round, profile=design_profile(p, d))
            if res.status == "pending":
                n_pending += 1
                _log(f"[{k + 1}/{len(ids)}] {did}: PENDING ({res.reason}); work files kept")
                break
            topo = w.write_design(res.record)
            if res.status == "ok":
                n_ok += 1
                _log(f"[{k + 1}/{len(ids)}] {did}: ok in {time.monotonic() - t0:.1f} s "
                     f"(runs {res.runs_done}, resumed {res.runs_skipped}, topology {topo})")
                runner.cleanup(did)
            else:
                n_fail += 1
    _log(f"done: ok {n_ok}, failed {n_fail}, already present {n_skip}, pending {n_pending}")
    return 75 if n_pending else 0        # EX_TEMPFAIL: unfinished (wall-time budget); re-run the same command


def _run_queue(args: argparse.Namespace, man: dict[str, Any], p: Profile, by_id: dict[str, Any], ids: list[str],
               label_maps: dict[str, dict[int, list[int]]]) -> int:
    """Take designs from the shared queue until none is free or the wall time is used up (see queue.py)."""
    from .queue import DesignQueue
    from .run_design import DesignRunner
    from .sampling import design_profile
    from .shard import ShardWriter

    q = DesignQueue(args.queue)
    work = Path(args.work_dir) if args.work_dir else Path(args.queue).parent / "work"
    bm = _base(args, p)
    runner = DesignRunner(p, bm.vertices, bm.triangles, work, solver=args.solver, threads=args.threads,
                          keep_work=args.keep_work, log=_log, validate_geometry=not args.no_validate)
    deadline = time.monotonic() + args.time_budget_h * 3600 if args.time_budget_h else None
    _log(f"queue {q.root}: {len(ids)} designs, {sum(q.done(d) for d in ids)} finished; threads {runner.threads}, "
         f"solver {runner.solver}")
    n_ok = n_fail = 0
    k = 0
    while k < len(ids):
        did = ids[k]
        k += 1
        c = q.claim(did)
        if c is None:
            continue
        try:
            t0 = time.monotonic()
            d = by_id[did]
            res = runner.run_design(did, d["params"], d["split"], label_maps[did], deadline=deadline,
                                    round_index=args.round, profile=design_profile(p, d))
            if res.status == "pending":
                _log(f"{did}: PENDING ({res.reason}); work files kept, another process resumes it")
                _log(f"done: ok {n_ok}, failed {n_fail}")
                return 75
            part = q.partial(did)
            part.unlink(missing_ok=True)
            with ShardWriter(part, p, round_index=args.round, manifest_seed=int(man.get("seed", 0)),
                             param_names=man["param_names"], param_lo=man["param_lo"], param_hi=man["param_hi"]) as w:
                w.write_design(res.record)
            q.commit(did)
            dt = time.monotonic() - t0
            if res.status == "ok":
                n_ok += 1
                n_lab = int(res.record.mask.sum())
                _log(f"{did}: ok in {dt:.0f} s = {dt * runner.threads / 3600:.2f} core-h, N={res.record.n_unknowns}, "
                     f"{n_lab} excitations (resumed runs {res.runs_skipped})")
                runner.cleanup(did)
            else:
                n_fail += 1
        finally:
            c.release()
    busy = sum(not q.done(d) for d in ids)
    _log(f"done: ok {n_ok}, failed {n_fail}; no free design left" + (f", {busy} still with other processes" if busy else ""))
    return 76 if busy else 0             # 76: this process is finished, the queue is not


def cmd_inspect(args: argparse.Namespace) -> int:
    from .inspect import main as imain

    return imain(args.shards + (["--manifest", args.manifest] if args.manifest else []) + (["--json"] if args.json else []))


def cmd_merge(args: argparse.Namespace) -> int:
    from .shard import merge_shards

    print(json.dumps(merge_shards(args.shards, args.out)))
    return 0


def cmd_pack(args: argparse.Namespace) -> int:
    import glob as _glob

    from .dataset import build_dataset
    paths = [p for s in args.inputs for p in (sorted(_glob.glob(s)) if any(c in s for c in "*?[") else [s])]
    lst = lambda x: [t.strip() for t in x.split(",") if t.strip()] if x else None   # noqa: E731
    kw = {}
    if args.subset:
        kw = dict(freq_indices=[int(i) for i in lst(args.freqs)] if args.freqs else None, coef=args.coef,
                  eval_coef=args.eval_coef, field=args.field, seed=args.seed, coef_dtype=args.coef_dtype)
    build_dataset(paths, args.out, splits=lst(args.splits), design_ids=lst(args.designs),
                  max_per_split=args.max_per_split, include_failed=args.include_failed, log=_log, **kw)
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    from ..geometry.families import make_morph
    from ..geometry.morph_plot import render_extremes

    p = _profile(args)
    bm = _base(args, p)
    files = render_extremes(args.out_dir, make_morph(p.base_geometry, bm.vertices, bm.triangles))
    print("\n".join(str(f) for f in files))
    return 0


def cmd_budget(args: argparse.Namespace) -> int:
    from .budget import budget_table

    print(budget_table(get_profile(args.profile), n_unknowns=args.n_unknowns, iter_factor=args.iter_factor))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m rka_py.datagen", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--profile", default="pilot", help="pilot | large | large2 | ship1 | uav1 | uav2 | path to a profile JSON")
        sp.add_argument("--cache-dir", default=None, help="base-mesh / IGES cache (default $RKA_DATAGEN_CACHE or ./datagen_cache)")
        sp.add_argument("--cad", default=None, help="path of Closed-Duct_PRIME_model_s7.igs (default: download; not used by ship1)")
        sp.add_argument("--base-mesh", default=None, help="a ready base-mesh .npz (skips the CAD pipeline)")
        sp.add_argument("--mesh-edge-mm", type=float, default=None, help="override the profile's mesh edge (mm)")

    sp = sub.add_parser("base", help="build / cache the base mesh of a profile")
    common(sp)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(fn=cmd_base)

    def plan_args(sp: argparse.ArgumentParser) -> None:
        common(sp)
        sp.add_argument("--seed", type=int, default=0)
        for k in ("train", "val", "test", "ood"):
            sp.add_argument(f"--n-{k}", type=int, default=None)
        sp.add_argument("--ood-margin", type=float, default=0.15, help="OOD box expansion (fraction of the range width)")
        sp.add_argument("--test-seed", type=int, default=None)
        sp.add_argument("--frac-exc", type=float, default=1.0, help="fraction of excitations simulated for train/val designs")
        sp.add_argument("--frac-freq", type=float, default=1.0, help="fraction of frequencies simulated for train/val designs")
        sp.add_argument("--n-test-full", type=int, default=None, help="number of test designs simulated fully (default all)")
        sp.add_argument("--id-offset", type=int, default=0,
                        help="first design number (d{offset:06d}): a new manifest that extends an existing dataset")
        sp.add_argument("--angles", type=int, default=None, help="random angles per design and frequency (both polarizations)")
        sp.add_argument("--sweep-splits", default=None, help="with --angles: splits (e.g. val,test) whose designs all get a "
                        "full phi sweep at one frequency, the frequencies in turn")
        sp.add_argument("--sweep-freqs", default=None, help="with --angles: frequency indices of the full phi sweeps of the "
                        "first --n-test-full test designs (default all)")
        sp.add_argument("--eval-first", action="store_true", help="order test, ood, val, train: the first n designs are a dataset")
        sp.add_argument("--no-validate", action="store_true", help="do not reject geometrically invalid designs")

    sp = sub.add_parser("plan", help="write the manifest (designs, splits, excitation subsets)")
    plan_args(sp)
    sp.add_argument("--out", required=True)
    sp.set_defaults(fn=cmd_plan)

    sp = sub.add_parser("meshes", help="plan a remeshed family (uav2) and mesh + check every design beforehand")
    plan_args(sp)
    sp.add_argument("--out", required=True, help="folder of the meshes, one .npz per design (resumable)")
    sp.add_argument("--manifest", default=None, help="manifest file to write")
    sp.add_argument("--from-manifest", default=None, help="mesh the designs of this finished manifest instead of planning")
    sp.add_argument("--jobs", type=int, default=4, help="parallel processes")
    sp.add_argument("--max-unknowns", type=int, default=None, help="replace designs with more unknowns (solver memory)")
    sp.set_defaults(fn=cmd_meshes)

    sp = sub.add_parser("run", help="simulate a slice of the manifest (or a selection) into one shard")
    common(sp)
    sp.add_argument("--manifest", required=True)
    sp.add_argument("--out", default=None, help="shard file (append-only, resumable)")
    sp.add_argument("--queue", default=None, metavar="DIR",
                    help="instead of --out: take the next free design from DIR (one file per design) until none is left; "
                         "start as many processes as you like, on any node that sees DIR")
    sp.add_argument("--splits", default=None, help="comma list: only these splits (before --start / --count)")
    sp.add_argument("--start", type=int, default=0)
    sp.add_argument("--count", type=int, default=None)
    sp.add_argument("--designs", default=None, help="comma list of design ids (within the slice)")
    sp.add_argument("--selection", default=None, help="JSON list of {design_id, frequency_index, excitation_indices}")
    sp.add_argument("--round", type=int, default=0, help="round number stored in the shard (merge order)")
    sp.add_argument("--threads", type=int, default=None)
    sp.add_argument("--solver", default=None, help="rka_solve path (default $RKA_SOLVER_PATH / PATH)")
    sp.add_argument("--work-dir", default=None)
    sp.add_argument("--keep-work", action="store_true")
    sp.add_argument("--time-budget-h", type=float, default=None, help="stop starting solver runs after this many hours")
    sp.add_argument("--no-validate", action="store_true", help="skip the geometry validity checks")
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("inspect", help="counts, failures, timing statistics of shards")
    sp.add_argument("shards", nargs="+")
    sp.add_argument("--manifest")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(fn=cmd_inspect)

    sp = sub.add_parser("merge", help="merge shards (several rounds) into one file")
    sp.add_argument("--out", required=True)
    sp.add_argument("shards", nargs="+")
    sp.set_defaults(fn=cmd_merge)

    sub.add_parser("export", help="slim copy of shards for Drive/Colab (python -m rka_py.datagen export -h)")

    def files_arg(sp):
        sp.add_argument("inputs", nargs="+", help="shard / pack files or glob patterns (quoted)")
        sp.add_argument("--out", required=True)
        sp.add_argument("--splits", default=None, help="comma list (default: every split)")
        sp.add_argument("--designs", default=None, help="comma list of design ids")
        sp.add_argument("--max-per-split", type=int, default=None, help="first N design ids of each split")
        sp.add_argument("--include-failed", action="store_true", help="also copy designs with status != ok")

    sp = sub.add_parser("pack", help="ONE file with every design of the inputs (labels and currents unchanged)")
    files_arg(sp)
    sp.set_defaults(fn=cmd_pack, subset=False)
    sp = sub.add_parser("subset", help="a smaller one-file dataset: designs, frequencies, which labels to keep",
                        description=__import__("rka_py.datagen.dataset", fromlist=["x"]).__doc__,
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    files_arg(sp)
    sp.add_argument("--freqs", default=None, help="comma list of frequency indices (default: all)")
    sp.add_argument("--coef", default="all", help="current labels kept (train/val designs): all | none | "
                    "stride:K[:rotate] | count:N | phi:A,B[:theta|phi]")
    sp.add_argument("--eval-coef", default=None, help="current labels kept on test / ood designs (default: --coef)")
    sp.add_argument("--coef-dtype", default="f32", choices=("f32", "f16"), help="f16: half precision currents, half the file")
    sp.add_argument("--field", default="all", help="far-field / sigma labels kept (same syntax; default all)")
    sp.add_argument("--seed", type=int, default=0, help="seed of count:N and of the rotation")
    sp.set_defaults(fn=cmd_pack, subset=True)

    sp = sub.add_parser("render", help="render baseline + extreme designs to PNG")
    common(sp)
    sp.add_argument("--out-dir", required=True)
    sp.set_defaults(fn=cmd_render)

    sp = sub.add_parser("budget", help="print the cost / storage model of a profile")
    sp.add_argument("--profile", default="pilot")
    sp.add_argument("--n-unknowns", type=int, default=None)
    sp.add_argument("--iter-factor", type=float, default=None, help="aircraft GMRES iterations / sphere iterations (default 2, 3.5, 5)")
    sp.set_defaults(fn=cmd_budget)
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "export":                      # own parser (see export.py)
        from .export import main as export_main
        return export_main(argv[1:])
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
