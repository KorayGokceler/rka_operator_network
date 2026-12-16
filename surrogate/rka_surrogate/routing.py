"""Uncertainty-based routing for the hybrid MLFMA + surrogate workflow: which blocks may the model answer, which go to
the solver.

    # 1) dump per-model predictions (dBsm) + labels + solver costs for every split (cheap: one forward pass per model)
    python -m rka_surrogate.routing predict --runs runs/long/s0 runs/long/s1 runs/Tall/s0 ... \\
        --shards "data/*.h5" --splits train val test ood --cache-dir cache --out preds.npz
    # 2) build blocks, error signals, the learned error head, selective-prediction curves and the recommended policy
    python -m rka_surrogate.routing evaluate --preds preds.npz --primary long_s0 \\
        --ensemble seed=long_s0,long_s1 variants=long_s0,Tall_s0,xattn_s0 --block-deg 10 20 --granularity item \\
        --target-rms 1.0 --target-p95 3.0 --out routing.json

Block = the unit that would be sent to the solver: an (item = design x frequency) "item" block (all angles, both
polarisations), or a per-polarisation phi block of `block_deg` degrees. Per block:

    true error   : RMS of co-polar dBsm(pred) - dBsm(label) over entries with label > thresh_dbsm (the rms_db metric)
    cost         : sum of the solver seconds per excitation of the block (`solve_seconds_per_exc`), optionally plus a
                   per-(design, frequency) setup cost paid once when any block of that item is routed
    signals      : ensemble spread (std over members, co-polar dB), spread across different variants, |primary - mean
                   of the others|, and a learned error head (ridge / small MLP on cheap block features: signals,
                   predicted level / dynamic range / roughness, frequency, polarisation, angle, design-parameter
                   distance to the training set) trained on TRAIN-split block errors, selected on VAL.

Routing a block to the solver sets its error to 0 (its entries stay in the denominator of the RMS / percentile).
Selective-prediction curves: remaining sigma RMS dB and 95th-percentile |error| vs. the routed fraction of the solver
cost, for each signal, the oracle (true error), and random routing. Policy: route every block whose predicted RMS
error exceeds tau dB; tau is the largest threshold that meets the target on VAL, then applied unchanged to test / ood.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Optional, Sequence

import numpy as np

from .metrics import dbsm

# ======================================================================================== 1) prediction dump


def run_name(run: str) -> str:
    """'.../anchor_T256_long/s0' -> 'anchor_T256_long_s0'."""
    parts = os.path.normpath(run).split(os.sep)
    return "_".join(parts[-2:]) if len(parts) >= 2 else parts[-1]


def _setup_seconds(ds) -> np.ndarray:
    """(n_designs, Nf) solver setup seconds (matrix fill / factorisation or MLFMA tree + near field); NaN if absent."""
    import h5py
    out = np.full((len(ds.designs), ds.info.freqs.size), np.nan)
    for d, des in enumerate(ds.designs):
        with h5py.File(des["path"], "r") as f:
            g = f["designs"][des["id"]]
            if "setup_seconds" in g:
                out[d] = np.asarray(g["setup_seconds"], dtype=np.float64).reshape(-1)[: out.shape[1]]
    return out


_EXC_KEYS = ("exc_theta", "exc_phi", "exc_pol", "exc_mask", "exc_id", "sigma", "F_re", "F_im")


def _sub_item(item: dict, idx: np.ndarray) -> dict:
    return dict(item, **{k: item[k][idx] for k in _EXC_KEYS})


def predict_splits(runs: Sequence[str], shards: str, splits: Sequence[str], cache_dir: Optional[str] = None,
                   device: str = "cpu", names: Optional[Sequence[str]] = None, currents: bool = True,
                   design_ids: Optional[Sequence[str]] = None, max_designs: Optional[int] = None,
                   progress: bool = True) -> dict:
    """One forward pass per model and item (all models per item, so that the members' RWG currents can be compared
    without storing them). Returns a flat dict of arrays ("<split>/<field>") ready for np.savez:

      label_db (n,E,2), mask (n,E), cost (n,E) [s/exc], setup (n,) [s], design (n,), design_id (n,), freq_idx (n,),
      params (n,P), phi/theta/pol (E,), pred_db/<model> (n,E,2) and infer_s/<model> [s]
      currents (stored-coefficient excitations, Kc per item): coef_exc (n,Kc) excitation index, coef_norm (n,Kc)
      = ||I_true||, coef_err/<model> (n,Kc) = ||I_m - I_true||, coef_pair (n,Kc,M,M) = ||I_m - I_m'|| (models in
      `models` order), coef_pnorm (n,Kc,M) = ||I_m||. Relative L2 error = coef_err / coef_norm. Ensemble means and
      spreads of any member subset follow from these norms exactly (see `current_views`)."""
    import torch

    from .config import to_plain
    from .data import RcsDataset, collate, to_device
    from .inference import load_model

    names = list(names) if names else [run_name(r) for r in runs]
    models, dcfgs = [], []
    for run in runs:
        m, cfg = load_model(run, device)
        models.append(m)
        dcfg = to_plain(cfg["data"])
        dcfg.update(label_fraction=1.0, shards=shards, preload=False)
        if cache_dir:
            dcfg["cache_dir"] = cache_dir
        if design_ids:
            dcfg["design_ids"] = list(design_ids)
        dcfgs.append(dcfg)
    M = len(models)
    out: dict = {"models": np.array(names), "splits": np.array(list(splits))}
    for sp in splits:
        # one dataset per distinct data config (token budget / method), shared by the models that use it
        keyed = {}
        ds_of = []
        for dcfg in dcfgs:
            key = json.dumps(dcfg, sort_keys=True, default=str)
            if key not in keyed:
                keyed[key] = RcsDataset(shards, dcfg, splits=[sp], mode="eval", with_coefficients=False)
            ds_of.append(keyed[key])
        ds = ds_of[0]
        if max_designs and len(ds.designs) > max_designs:      # evenly spaced subset of the split's designs
            keep = set(np.linspace(0, len(ds.designs) - 1, max_designs).round().astype(int).tolist())
            for dsm in {id(x): x for x in ds_of}.values():
                dsm.items = [(d, f) for d, f in dsm.items if d in keep]
        items = ds.items
        n, E = len(items), ds.exc_pol.size
        pred_db = np.zeros((M, n, E, 2), np.float32)
        t_fwd = np.zeros(M)
        kc = max(int(ds.designs[d]["coef_idx"].size) for d, _ in items) if currents else 0
        c_exc = np.full((n, kc), -1, np.int64)
        c_norm = np.full((n, kc), np.nan)
        c_err = np.full((M, n, kc), np.nan)
        c_pair = np.full((n, kc, M, M), np.nan)
        c_pn = np.full((n, kc, M), np.nan)
        for i, (d, f) in enumerate(items):
            des = ds.designs[d]
            cidx = np.intersect1d(des["coef_idx"], np.flatnonzero(des["mask"][f])) if currents else np.zeros(0, np.int64)
            Is = []
            for mi, (m, dsm) in enumerate(zip(models, ds_of)):
                it = dsm[i]
                with torch.no_grad():
                    t0 = time.perf_counter()
                    o = m(to_device(collate([it]), device), return_coefficients=False)
                    pred_db[mi, i] = dbsm(o["sigma"].float().cpu().numpy()[0])
                    if cidx.size:
                        Is.append(m.predict_coefficients(to_device(collate([_sub_item(it, cidx)]), device))[0].numpy())
                    t_fwd[mi] += time.perf_counter() - t0
            if cidx.size:
                g = ds._file(des["path"])["designs"][des["id"]]
                slots = np.array([int(np.flatnonzero(des["coef_idx"] == e)[0]) for e in cidx])
                T = np.stack([np.asarray(g["coeff_re"][f, s]) + 1j * np.asarray(g["coeff_im"][f, s]) for s in slots])
                I = np.stack(Is).astype(np.complex128)                                  # (M, Kc, N)
                k = cidx.size
                c_exc[i, :k] = cidx
                c_norm[i, :k] = np.linalg.norm(T, axis=-1)
                c_err[:, i, :k] = np.linalg.norm(I - T[None], axis=-1)
                c_pn[i, :k] = np.linalg.norm(I, axis=-1).T
                c_pair[i, :k] = np.linalg.norm(I[:, None] - I[None, :], axis=-1).transpose(2, 0, 1)
            if progress and (i + 1) % 20 == 0:
                print(f"[routing] {sp}: {i + 1}/{n} items", flush=True)
        for mi, name in enumerate(names):
            out[f"{sp}/pred_db/{name}"] = pred_db[mi]
            out[f"{sp}/infer_s/{name}"] = np.float64(t_fwd[mi])
            if currents:
                out[f"{sp}/coef_err/{name}"] = c_err[mi]
        if currents:
            out.update({f"{sp}/coef_exc": c_exc, f"{sp}/coef_norm": c_norm, f"{sp}/coef_pair": c_pair,
                        f"{sp}/coef_pnorm": c_pn})
        out[f"{sp}/label_db"] = np.stack([dbsm(ds.designs[d]["sigma"][f]) for d, f in items]).astype(np.float32)
        out[f"{sp}/mask"] = np.stack([ds.designs[d]["mask"][f] for d, f in items])
        out[f"{sp}/cost"] = np.stack([ds.designs[d]["cost"][f] if ds.designs[d]["cost"] is not None else
                                      np.full(E, np.nan) for d, f in items])
        setup = _setup_seconds(ds)
        out[f"{sp}/setup"] = np.array([setup[d, f] for d, f in items])
        out[f"{sp}/design"] = np.array([d for d, _ in items])
        out[f"{sp}/design_id"] = np.array([ds.designs[d]["id"] for d, _ in items])
        out[f"{sp}/freq_idx"] = np.array([f for _, f in items])
        out[f"{sp}/freq_hz"] = np.array([ds.designs[d]["freqs"][f] for d, f in items])
        P = [ds.designs[d]["params"] for d, _ in items]
        out[f"{sp}/params"] = np.stack(P) if all(p is not None for p in P) else np.zeros((n, 0))
        out["phi"], out["theta"], out["pol"] = ds.exc_phi, ds.exc_theta, ds.exc_pol
        if progress:
            print(f"[routing] {sp} done: {n} items, forward s/model " + " ".join(f"{t:.0f}" for t in t_fwd), flush=True)
        keyed = ds_of = ds = None
    return out


def load_preds(paths: Sequence[str] | str) -> dict:
    """Load (and merge) prediction dumps, e.g. one file per split; the model lists must agree."""
    P: dict = {}
    for path in ([paths] if isinstance(paths, str) else paths):
        z = np.load(path, allow_pickle=False)
        for k in z.files:
            if k == "splits":
                P[k] = np.array(list(P.get(k, [])) + [x for x in z[k] if x not in list(P.get(k, []))])
            elif k == "models" and k in P and list(P[k]) != list(z[k]):
                raise ValueError(f"{path}: model list {list(z[k])} differs from {list(P[k])}")
            else:
                P[k] = z[k]
    return P


def split_view(P: dict, split: str) -> dict:
    """{'label_db':..., 'pred_db': {model: ...}, ...} for one split of a flat prediction dump."""
    pre = f"{split}/"
    v = {"pred_db": {}, "phi": P["phi"], "theta": P["theta"], "pol": P["pol"], "models": [str(m) for m in P["models"]]}
    for k, a in P.items():
        if not k.startswith(pre):
            continue
        rest = k[len(pre):]
        if rest.startswith("pred_db/"):
            v["pred_db"][rest[len("pred_db/"):]] = a
        elif rest.startswith("coef_err/"):
            v.setdefault("coef_err", {})[rest[len("coef_err/"):]] = a
        elif not rest.startswith("infer_s/"):
            v[rest] = a
    return v


# ======================================================================================== 2) blocks


def make_blocks(phi: np.ndarray, pol: np.ndarray, n_items: int, granularity: str = "block", block_deg: float = 10.0):
    """Partition every item's excitations into routing blocks.

    Returns (block_item (B,), block_exc list of int arrays (excitation indices of the item), block_pol (B,) [-1 = both],
    block_phi (B,) block centre deg). granularity 'item': one block per item (all angles, both polarisations);
    'block': per polarisation, consecutive phi bins of width block_deg starting at min(phi)."""
    phi, pol = np.asarray(phi, float), np.asarray(pol, int)
    templ = []
    if granularity == "item":
        templ.append((np.arange(phi.size), -1, float(np.mean(phi))))
    elif granularity == "block":
        b = np.floor((phi - phi.min()) / block_deg + 1e-9).astype(int)
        for p in np.unique(pol):
            for k in np.unique(b):
                e = np.flatnonzero((pol == p) & (b == k))
                if e.size:
                    templ.append((e, int(p), float(np.mean(phi[e]))))
    else:
        raise ValueError(granularity)
    bi, be, bp, bphi = [], [], [], []
    for i in range(n_items):
        for e, p, c in templ:
            bi.append(i), be.append(e), bp.append(p), bphi.append(c)
    return np.array(bi), be, np.array(bp), np.array(bphi)


def copol(db: np.ndarray, pol: np.ndarray) -> np.ndarray:
    """(n,E,2) -> (n,E) co-polar channel."""
    return np.take_along_axis(db, np.broadcast_to(pol, db.shape[:2])[..., None].astype(int), -1)[..., 0]


def crosspol(db: np.ndarray, pol: np.ndarray) -> np.ndarray:
    return np.take_along_axis(db, 1 - np.broadcast_to(pol, db.shape[:2])[..., None].astype(int), -1)[..., 0]


def entry_errors(view: dict, pred_cop: np.ndarray, thresh_dbsm: float = -80.0):
    """(err (n,E) co-polar dB error, valid (n,E) entries counted by the rms_db metric)."""
    lab = copol(view["label_db"], view["pol"])
    valid = view["mask"] & (lab > thresh_dbsm)
    return np.where(valid, pred_cop - lab, 0.0), valid


def _segments(bi, be, E: int):
    """(flat entry indices, block id per entry, block sizes) of a block partition; memoised per `be` list (the list
    is kept referenced so its id stays unique while cached)."""
    key = (id(be), E)
    hit = _SEG_CACHE.get(key)
    if hit is None or hit[0] is not be:
        lens = np.array([len(e) for e in be])
        flat = np.concatenate([np.asarray(i) * E + np.asarray(e) for i, e in zip(bi, be)])
        seg = np.repeat(np.arange(len(be)), lens)
        if len(_SEG_CACHE) > 32:
            _SEG_CACHE.clear()
        hit = _SEG_CACHE[key] = (be, (flat, seg, lens))
    return hit[1]


_SEG_CACHE: dict = {}


def block_reduce(x: np.ndarray, bi, be, w: Optional[np.ndarray] = None, fn: str = "mean") -> np.ndarray:
    """Reduce an (n,E) per-entry array to (B,) per block: (weighted) mean / sum / max / std / absdiff (mean |step|
    between consecutive entries of the block = roughness along phi)."""
    flat, seg, lens = _segments(bi, be, x.shape[1])
    B = len(be)
    v = np.asarray(x, float).reshape(-1)[flat]
    ww = np.ones_like(v) if w is None else np.asarray(w, float).reshape(-1)[flat]
    if fn in ("mean", "sum", "std"):
        sw = np.bincount(seg, ww, B)
        s1 = np.bincount(seg, ww * v, B)
        if fn == "sum":
            return s1
        m = np.where(sw > 0, s1 / np.maximum(sw, 1e-300), 0.0)
        if fn == "mean":
            return m
        s2 = np.bincount(seg, ww * v * v, B)
        return np.sqrt(np.maximum(np.where(sw > 0, s2 / np.maximum(sw, 1e-300), 0.0) - m * m, 0.0))
    if fn == "max":
        out = np.full(B, -np.inf)
        np.maximum.at(out, seg, np.where(ww > 0, v, -np.inf))
        return np.where(np.isfinite(out), out, 0.0)
    if fn == "absdiff":
        d = np.abs(np.diff(v))
        same = seg[1:] == seg[:-1]
        num = np.bincount(seg[1:][same], d[same], B)
        return num / np.maximum(lens - 1, 1)
    raise ValueError(fn)


class BlockSet:
    """All routing blocks of one split, with true errors, costs and per-entry errors (for percentiles)."""

    def __init__(self, view: dict, primary: Sequence[str] | str, granularity: str = "block", block_deg: float = 10.0,
                 thresh_dbsm: float = -80.0, setup_cost: bool | float = False):
        self.view = view
        prim = [primary] if isinstance(primary, str) else list(primary)
        pol = view["pol"]
        self.pred_cop = np.mean([copol(view["pred_db"][m], pol) for m in prim], 0)   # dB mean (as Ensemble.predict)
        self.pred_x = np.mean([crosspol(view["pred_db"][m], pol) for m in prim], 0)
        n = self.pred_cop.shape[0]
        self.err, self.valid = entry_errors(view, self.pred_cop, thresh_dbsm)
        self.bi, self.be, self.bpol, self.bphi = make_blocks(view["phi"], pol, n, granularity, block_deg)
        self.granularity, self.block_deg = granularity, block_deg
        vf = self.valid.astype(float)
        self.count = block_reduce(vf, self.bi, self.be, fn="sum")
        self.sse = block_reduce(self.err ** 2, self.bi, self.be, fn="sum")
        self.rms = np.sqrt(self.sse / np.maximum(self.count, 1))
        cost = np.nan_to_num(view["cost"], nan=np.nanmedian(view["cost"]) if np.isfinite(view["cost"]).any() else 1.0)
        self.cost = block_reduce(cost, self.bi, self.be, fn="sum")
        # per-(design, freq) setup paid once when any block of the item is routed: True = measured `setup_seconds`
        # of the shard (dense LU here: dominates), a float f in (0,1) = setup is a fraction f of the item's full cost
        # (MLFMA-like: tree / near-field / preconditioner vs. one iterative solve per excitation), False = none
        if setup_cost is True:
            self.setup = np.nan_to_num(np.asarray(view.get("setup", np.zeros(n)), float))
        elif setup_cost:
            f = float(setup_cost)
            self.setup = f / (1.0 - f) * np.nan_to_num(cost).sum(1)
        else:
            self.setup = np.zeros(n)
        # surface currents: relative L2 error (%) of the RWG coefficients on the stored-coefficient excitations
        self.has_currents = "coef_norm" in view and np.isfinite(view["coef_norm"]).any()
        if self.has_currents:
            bid = np.full(self.err.size, -1, np.int64)
            flat, seg, _ = _segments(self.bi, self.be, self.err.shape[1])
            bid[flat] = seg
            bid = bid.reshape(self.err.shape)
            cexc = np.asarray(view["coef_exc"])
            self.cvalid = (cexc >= 0) & np.isfinite(view["coef_norm"]) & (view["coef_norm"] > 0)
            self.cblock = np.where(self.cvalid, bid[np.arange(n)[:, None], np.maximum(cexc, 0)], -1)
            self.cerr = np.where(self.cvalid, 100.0 * current_group_error(view, prim), np.nan)
            ok = self.cvalid
            B = len(self.bi)
            self.ccount = np.bincount(self.cblock[ok], minlength=B).astype(float)
            self.cmean = np.bincount(self.cblock[ok], self.cerr[ok], B) / np.maximum(self.ccount, 1)
            self.cmean[self.ccount == 0] = np.nan

    def __len__(self):
        return len(self.bi)

    @property
    def n_items(self) -> int:
        return self.pred_cop.shape[0]

    def total_cost(self) -> float:
        return float(self.cost.sum() + self.setup.sum())

    def routed_cost(self, routed: np.ndarray) -> float:
        items = np.unique(self.bi[routed])
        return float(self.cost[routed].sum() + self.setup[items].sum())

    def remaining(self, routed: np.ndarray) -> dict:
        """Metrics after sending the `routed` (bool (B,)) blocks to the solver."""
        flat, seg, _ = _segments(self.bi, self.be, self.err.shape[1])
        keep = np.ones(self.err.size, bool)
        keep[flat[np.asarray(routed, bool)[seg]]] = False
        keep = keep.reshape(self.err.shape)
        n = int(self.valid.sum())
        e = np.abs(self.err[self.valid & keep])
        allerr = np.concatenate([e, np.zeros(n - e.size)])
        # *_kept: over the blocks the MODEL still answers only (0 when everything is routed)
        out = dict(rms_db=float(np.sqrt((allerr ** 2).mean())) if n else float("nan"),
                   p95_db=float(np.percentile(allerr, 95)) if n else float("nan"),
                   rms_kept_db=float(np.sqrt((e ** 2).mean())) if e.size else 0.0,
                   cost_frac=self.routed_cost(routed) / max(self.total_cost(), 1e-12),
                   block_frac=float(np.mean(routed)))
        if self.has_currents:
            r = np.asarray(routed, bool)
            kept = ~r[self.cblock[self.cvalid]]
            cv = self.cerr[self.cvalid]
            ce = cv * kept
            ck = cv[kept]
            out.update(cur_mean=float(ce.mean()), cur_median=float(np.median(ce)), cur_p90=float(np.percentile(ce, 90)),
                       cur_p95=float(np.percentile(ce, 95)),
                       cur_kept_mean=float(ck.mean()) if ck.size else 0.0,
                       cur_kept_median=float(np.median(ck)) if ck.size else 0.0,
                       cur_kept_p90=float(np.percentile(ck, 90)) if ck.size else 0.0)
        return out


# ======================================================================================== 3) signals and error head


def spread_signal(view: dict, members: Sequence[str]) -> np.ndarray:
    """(n,E) std over the members' co-polar dBsm predictions (deep-ensemble / cross-variant disagreement)."""
    pol = view["pol"]
    return np.std([copol(view["pred_db"][m], pol) for m in members], axis=0)


def deviation_signal(view: dict, primary: Sequence[str] | str, others: Sequence[str]) -> np.ndarray:
    """(n,E) |primary - mean(others)| co-polar dB."""
    pol = view["pol"]
    prim = [primary] if isinstance(primary, str) else list(primary)
    a = np.mean([copol(view["pred_db"][m], pol) for m in prim], 0)
    b = np.mean([copol(view["pred_db"][m], pol) for m in others], 0)
    return np.abs(a - b)


def _md2(D: np.ndarray, A: Sequence[int], B: Sequence[int]) -> np.ndarray:
    """mean over a in A, b in B of D[..., a, b]^2."""
    return np.mean(D[..., list(A), :][..., list(B)] ** 2, axis=(-2, -1))


def _idx(view: dict, names: Sequence[str]) -> list[int]:
    return [view["models"].index(m) for m in names]


def current_group_error(view: dict, group: Sequence[str]) -> np.ndarray:
    """(n,Kc) relative L2 error of the ensemble-MEAN coefficients of `group`, exact from the stored norms:
    ||mean_A - T||^2 = mean_a ||I_a - T||^2 - spread_A,  spread_A = mean_{a,a'} ||I_a - I_a'||^2 / 2."""
    A = _idx(view, group)
    e2 = np.mean([view["coef_err"][m] ** 2 for m in group], 0)
    d2 = np.maximum(e2 - 0.5 * _md2(view["coef_pair"], A, A), 0.0)
    return np.sqrt(d2) / view["coef_norm"]


def _group_norm(view: dict, A: list[int]) -> np.ndarray:
    pn2 = np.mean(view["coef_pnorm"][..., A] ** 2, -1)
    return np.sqrt(np.maximum(pn2 - 0.5 * _md2(view["coef_pair"], A, A), 1e-30))


def current_spread(view: dict, members: Sequence[str]) -> np.ndarray:
    """(n,Kc) ensemble spread of the RWG currents, sqrt(mean_m ||I_m - mean||^2) / ||mean||."""
    A = _idx(view, members)
    return np.sqrt(0.5 * _md2(view["coef_pair"], A, A)) / _group_norm(view, A)


def current_deviation(view: dict, primary: Sequence[str], others: Sequence[str]) -> np.ndarray:
    """(n,Kc) ||mean_P - mean_O|| / ||mean_P|| of the currents."""
    A, B = _idx(view, primary), _idx(view, others)
    D = view["coef_pair"]
    d2 = _md2(D, A, B) - 0.5 * _md2(D, A, A) - 0.5 * _md2(D, B, B)
    return np.sqrt(np.maximum(d2, 0.0)) / _group_norm(view, A)


def block_current_signal(bs: BlockSet, s: np.ndarray) -> np.ndarray:
    """(n,Kc) per stored-excitation signal -> (B,) block mean (NaN for blocks without a stored excitation)."""
    ok = bs.cvalid & np.isfinite(s)
    B = len(bs)
    cnt = np.bincount(bs.cblock[ok], minlength=B)
    m = np.bincount(bs.cblock[ok], s[ok], B) / np.maximum(cnt, 1)
    return np.where(cnt > 0, m, np.nan)


def block_signal(bs: BlockSet, s: np.ndarray, how: str = "rms") -> np.ndarray:
    """Per-entry signal -> per-block predicted error (RMS of the signal over the block's predicted-visible entries)."""
    w = (bs.pred_cop > -80.0).astype(float) + 1e-6
    if how == "rms":
        return np.sqrt(block_reduce(s ** 2, bs.bi, bs.be, w))
    return block_reduce(s, bs.bi, bs.be, w, fn=how)


def param_distance(params: np.ndarray, ref: np.ndarray, k: int = 3) -> np.ndarray:
    """Mean distance of each row of `params` to its k nearest rows of `ref` (columns standardised on ref; rows of ref
    identical to the query are skipped, so training designs are scored leave-one-out)."""
    if params.size == 0 or ref.size == 0:
        return np.zeros(len(params))
    mu, sd = ref.mean(0), ref.std(0) + 1e-12
    a, b = (params - mu) / sd, (ref - mu) / sd
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    d = np.where(d < 1e-9, np.inf, d)
    d.sort(1)
    kk = min(k, d.shape[1])
    dd = d[:, :kk]
    return np.where(np.isfinite(dd), dd, 0.0).mean(1)


def block_features(bs: BlockSet, signals: dict, ref_params: Optional[np.ndarray] = None,
                   n_freq: Optional[int] = None, block_signals: Optional[dict] = None) -> tuple[np.ndarray, list[str]]:
    """Cheap inference-time features per block. `signals`: {name: (n,E) per-entry sigma spread signal};
    `block_signals`: {name: (B,) already block-level signal, e.g. current spreads} (NaN -> item median)."""
    v = bs.view
    w = (bs.pred_cop > -80.0).astype(float) + 1e-6
    feats, names = [], []

    def add(name, x):
        feats.append(np.asarray(x, float)), names.append(name)

    for k, s in signals.items():
        add(f"log_{k}", np.log(block_signal(bs, s) + 1e-3))
        add(f"log_{k}_max", np.log(block_signal(bs, s, "max") + 1e-3))
        # item-level context: disagreement over the whole (design, freq)
        item_s = np.sqrt((s ** 2).mean(1))
        add(f"log_{k}_item", np.log(item_s[bs.bi] + 1e-3))
    for k, x in (block_signals or {}).items():
        x = np.asarray(x, float).copy()
        fill = np.nanmedian(x) if np.isfinite(x).any() else 0.0
        x[~np.isfinite(x)] = fill
        add(f"log_{k}", np.log(x + 1e-3))
        item_x = np.bincount(bs.bi, x, bs.n_items) / np.maximum(np.bincount(bs.bi, minlength=bs.n_items), 1)
        add(f"log_{k}_item", np.log(item_x[bs.bi] + 1e-3))
    p = bs.pred_cop
    add("pred_mean_db", block_reduce(p, bs.bi, bs.be))
    add("pred_std_db", block_reduce(p, bs.bi, bs.be, fn="std"))
    add("pred_min_db", -block_reduce(-p, bs.bi, bs.be, fn="max"))
    add("pred_max_db", block_reduce(p, bs.bi, bs.be, fn="max"))
    add("pred_rough_db", block_reduce(p, bs.bi, bs.be, fn="absdiff"))
    add("xpol_minus_cop_db", block_reduce(bs.pred_x - p, bs.bi, bs.be, w))
    # level relative to the item's peak: nulls / low-sigma regions carry the largest dB errors
    add("pred_rel_peak_db", block_reduce(p - p.max(1, keepdims=True), bs.bi, bs.be))
    fi = np.asarray(v["freq_idx"])[bs.bi]
    nf = int(n_freq or (fi.max() + 1))
    for f in range(nf):
        add(f"freq{f}", (fi == f).astype(float))
    add("pol", np.where(bs.bpol < 0, 0.5, bs.bpol))
    ph = np.deg2rad(bs.bphi)
    add("cos_phi", np.cos(ph)), add("sin_phi", np.sin(ph)), add("cos_2phi", np.cos(2 * ph))
    if ref_params is not None and v.get("params") is not None and np.asarray(v["params"]).size:
        add("param_knn_dist", param_distance(np.asarray(v["params"]), ref_params)[bs.bi])
    return np.stack(feats, 1), names


class ErrorHead:
    """Predicts log block RMS error (dB) from block features. kind 'ridge' (closed form, standardised features with
    quadratic terms of the signals) or 'mlp' (2-layer, torch, a few hundred Adam steps)."""

    def __init__(self, kind: str = "ridge", alpha: float = 1.0, hidden: int = 32, steps: int = 1500, lr: float = 3e-3,
                 weight_decay: float = 1e-3, seed: int = 0):
        self.kind, self.alpha, self.hidden, self.steps, self.lr, self.wd, self.seed = kind, alpha, hidden, steps, lr, weight_decay, seed

    def _x(self, X):
        Z = (X - self.mu) / self.sd
        return Z

    def fit(self, X: np.ndarray, y_rms: np.ndarray, weight: Optional[np.ndarray] = None) -> "ErrorHead":
        ok = np.isfinite(y_rms) & (y_rms > 0)
        X, y = X[ok], np.log(y_rms[ok] + 1e-2)
        w = np.ones(len(y)) if weight is None else weight[ok]
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = self._x(X)
        if self.kind == "ridge":
            A = np.concatenate([Z, np.ones((len(Z), 1))], 1)
            R = self.alpha * np.eye(A.shape[1])
            R[-1, -1] = 0.0
            self.coef = np.linalg.solve(A.T @ (A * w[:, None]) + R, A.T @ (w * y))
        elif self.kind == "mlp":
            import torch
            g = torch.Generator().manual_seed(self.seed)
            torch.manual_seed(self.seed)
            self.net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], self.hidden), torch.nn.GELU(),
                                           torch.nn.Linear(self.hidden, self.hidden), torch.nn.GELU(),
                                           torch.nn.Linear(self.hidden, 1))
            opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
            Zt, yt, wt = (torch.tensor(a, dtype=torch.float32) for a in (Z, y, w))
            bs = min(512, len(Zt))
            for _ in range(self.steps):
                idx = torch.randint(0, len(Zt), (bs,), generator=g)
                loss = (wt[idx] * (self.net(Zt[idx])[:, 0] - yt[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.net.eval()
        else:
            raise ValueError(self.kind)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted block RMS error in dB."""
        Z = self._x(X)
        if self.kind == "ridge":
            ly = np.concatenate([Z, np.ones((len(Z), 1))], 1) @ self.coef
        else:
            import torch
            with torch.no_grad():
                ly = self.net(torch.tensor(Z, dtype=torch.float32))[:, 0].numpy()
        return np.exp(np.clip(ly, -12.0, 12.0)) - 1e-2


# ======================================================================================== 4) curves and policy


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0:
        return float("nan")
    return float(spearmanr(a[ok], b[ok]).statistic)


# A target family = which error the routing is meant to reduce. 'sigma': co-polar sigma dB error (RMS / p95 over the
# entries above the threshold); 'current': relative L2 error (%) of the RWG coefficients on the stored-coefficient
# excitations (mean / median / p95 over those excitations).
FAMILIES = {"sigma": dict(truth="rms", count="count", power=2, metrics=("rms_db", "p95_db")),
            "current": dict(truth="cmean", count="ccount", power=1, metrics=("cur_mean", "cur_median", "cur_p95"))}


def order_by_score(bs: BlockSet, score: np.ndarray, family: str = "sigma", per_cost: bool = True) -> np.ndarray:
    """Routing order (most urgent first) = predicted error mass per solver second. score = predicted block error
    (sigma: RMS dB -> mass = score^2 * entries; current: mean rel-L2 -> mass = score * stored excitations)."""
    fam = FAMILIES[family]
    s = np.asarray(score, float)
    s = np.where(np.isfinite(s), s, np.nanmedian(s) if np.isfinite(s).any() else 0.0)
    benefit = s ** fam["power"] * np.maximum(getattr(bs, fam["count"]), 0) if per_cost else s
    if per_cost:
        benefit = benefit / np.maximum(bs.cost, 1e-12)
    return np.argsort(-benefit, kind="stable")


def selective_curve(bs: BlockSet, order: np.ndarray, fracs: Sequence[float]) -> list[dict]:
    """Metrics after routing the first blocks of `order` until the routed cost reaches each fraction of the total."""
    total = bs.total_cost()
    seen_items = np.zeros(bs.n_items, bool)
    cum = np.zeros(len(order))
    c = 0.0
    for k, j in enumerate(order):
        c += bs.cost[j]
        if not seen_items[bs.bi[j]]:
            seen_items[bs.bi[j]] = True
            c += bs.setup[bs.bi[j]]
        cum[k] = c
    out = []
    for fr in fracs:
        k = int(np.searchsorted(cum, fr * total + 1e-12, side="right"))
        routed = np.zeros(len(bs), bool)
        routed[order[:k]] = True
        r = bs.remaining(routed)
        r["target_frac"] = float(fr)
        out.append(r)
    return out


def random_curve(bs: BlockSet, fracs, n_rep: int = 20, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    reps = [selective_curve(bs, rng.permutation(len(bs)), fracs) for _ in range(n_rep)]
    return [{k: float(np.mean([r[i][k] for r in reps])) for k in reps[0][i]} for i in range(len(fracs))]


def oracle_order(bs: BlockSet, family: str = "sigma") -> np.ndarray:
    return order_by_score(bs, getattr(bs, FAMILIES[family]["truth"]), family)


def _is_kept(targets: dict) -> bool:
    return any("kept" in k for k in targets)


def meets(m: dict, targets: dict) -> bool:
    return all(m[k] <= v for k, v in targets.items())


def min_route_for_target(bs: BlockSet, order: np.ndarray, targets: dict, n_grid: int = 400) -> dict:
    """Smallest prefix of `order` to route so that all `targets` ({metric: max}) hold. Returns the metrics there
    (cost_frac, block_frac, ...); cost_frac = 1 when only routing everything works. Metrics where routed entries
    count as 0 are non-increasing in the prefix (bisection, exact); '*_kept' metrics (over the blocks the model
    still answers) are not, so those are scanned on a grid of prefix lengths (first hit)."""
    def ev(k):
        r = np.zeros(len(bs), bool)
        r[order[:k]] = True
        return bs.remaining(r)

    m0 = ev(0)
    if meets(m0, targets):
        return m0
    if _is_kept(targets):
        ks = np.unique(np.linspace(1, len(order), min(n_grid, len(order))).round().astype(int))
        for k in ks:
            m = ev(int(k))
            if meets(m, targets):
                return m
        return ev(len(order))
    lo, hi = 0, len(order)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if meets(ev(mid), targets):
            hi = mid
        else:
            lo = mid
    return ev(hi)


def min_cost_for_target(bs: BlockSet, order: np.ndarray, targets: dict) -> float:
    """Routed cost fraction of `min_route_for_target`."""
    return min_route_for_target(bs, order, targets)["cost_frac"]


def threshold_policy(bs: BlockSet, pred_err: np.ndarray, tau: float) -> dict:
    pe = np.asarray(pred_err, float)
    routed = np.where(np.isfinite(pe), pe, np.inf) > tau
    r = bs.remaining(routed)
    r["tau"] = float(tau)
    return r


def calibrate_threshold(bs_val: BlockSet, pred_err_val: np.ndarray, targets: dict) -> float:
    """Largest tau (route the blocks whose predicted error > tau) whose VAL metrics meet `targets`."""
    pe = np.asarray(pred_err_val, float)
    pe = pe[np.isfinite(pe)]
    grid = np.unique(np.quantile(pe, np.linspace(0, 1, 401))) if pe.size > 400 else np.unique(pe)
    for t in np.concatenate([[np.inf], grid[::-1] - 1e-9]):
        if meets(threshold_policy(bs_val, pred_err_val, t), targets):
            return float(t)
    return float(-np.inf)


# ======================================================================================== driver


def parse_groups(specs: Sequence[str]) -> dict:
    """['seed=a,b', 'variants=a,c,d'] -> {'seed': ['a','b'], 'variants': ['a','c','d']}."""
    out = {}
    for s in specs:
        k, v = s.split("=", 1)
        out[k] = [x for x in v.split(",") if x]
    return out


def parse_targets(specs: Sequence[str]) -> dict:
    """['current:kept10:cur_kept_mean=10', 'sigma:1dB:rms_db=1,p95_db=3'] -> {family: {name: {metric: max}}}."""
    out: dict = {}
    for sp in specs:
        fam, name, conds = sp.split(":", 2)
        out.setdefault(fam, {})[name] = {k: float(v) for k, v in (c.split("=") for c in conds.split(","))}
    return out


def compute_signals(view: dict, primary: Sequence[str], groups: dict) -> dict:
    """Per-entry (n,E) sigma signals: std_<g> (spread of group g), dev_<g> (|primary - mean of g's other members|)."""
    sig = {}
    for k, mem in groups.items():
        sig[f"std_{k}"] = spread_signal(view, mem)
        others = [m for m in mem if m not in primary]
        if others and len(others) < len(mem):
            sig[f"dev_{k}"] = deviation_signal(view, primary, others)
    return sig


def compute_current_signals(bs: BlockSet, view: dict, primary: Sequence[str], groups: dict) -> dict:
    """Block-level current signals (%): cstd_<g> (relative spread of the members' RWG currents), cdev_<g>."""
    if not bs.has_currents:
        return {}
    sig = {}
    for k, mem in groups.items():
        sig[f"cstd_{k}"] = block_current_signal(bs, 100.0 * current_spread(view, mem))
        others = [m for m in mem if m not in primary]
        if others and len(others) < len(mem):
            sig[f"cdev_{k}"] = block_current_signal(bs, 100.0 * current_deviation(view, primary, others))
    return sig


def default_heads(mlp_steps: int = 1500) -> list[dict]:
    return [dict(kind="ridge", alpha=a) for a in (0.1, 1.0, 10.0, 100.0)] + \
        [dict(kind="mlp", hidden=h, weight_decay=wd, steps=mlp_steps) for h in (16, 32) for wd in (1e-3, 1e-1)]


# Named target sets per family (a threshold policy is calibrated on val for each). 'kept' = averaged over the
# blocks the model still answers (routed blocks excluded), otherwise routed blocks count with error 0.
DEFAULT_TARGETS = {
    "current": {"kept_mean<=10%": {"cur_kept_mean": 10.0}, "kept_p90<=10%": {"cur_kept_p90": 10.0},
                "kept_mean<=25%": {"cur_kept_mean": 25.0}, "kept_mean<=30%": {"cur_kept_mean": 30.0},
                "mean<=10%": {"cur_mean": 10.0}, "mean<=20%": {"cur_mean": 20.0}},
    "sigma": {"rms<=1dB,p95<=3dB": {"rms_db": 1.0, "p95_db": 3.0}, "kept_rms<=1dB": {"rms_kept_db": 1.0}},
}


def run_routing(P: dict, primary: Sequence[str], groups: dict, granularity: str = "block", block_deg: float = 10.0,
                eval_splits: Sequence[str] = ("test", "ood"), train_split: str = "train", val_split: str = "val",
                targets: Optional[dict] = None, setup_cost: bool | float = False, thresh_dbsm: float = -80.0,
                fracs: Optional[Sequence[float]] = None, heads: Optional[Sequence[dict]] = None,
                verbose: bool = True) -> dict:
    """Full routing study for one block definition and both target families (current first, then sigma)."""
    fracs = list(fracs) if fracs is not None else [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
                                                   0.95, 1.0]
    heads = list(heads) if heads is not None else default_heads()
    targets = {k: {n: dict(t) for n, t in v.items()} for k, v in (targets or DEFAULT_TARGETS).items()}
    splits = [train_split, val_split] + [s for s in eval_splits if s not in (train_split, val_split)]
    views = {s: split_view(P, s) for s in splits}
    ref = np.asarray(views[train_split].get("params", np.zeros((0,))))
    ref_params = ref if ref.size else None
    nf = int(max(np.max(views[s]["freq_idx"]) for s in splits)) + 1
    B, F, SIG = {}, {}, {}
    for s in splits:
        bs = BlockSet(views[s], primary, granularity, block_deg, thresh_dbsm, setup_cost)
        sig = compute_signals(views[s], primary, groups)
        csig = compute_current_signals(bs, views[s], primary, groups)
        B[s] = bs
        SIG[s] = dict({k: block_signal(bs, v) for k, v in sig.items()}, **csig)
        F[s], fnames = block_features(bs, sig, ref_params, nf, csig)
    fams = [f for f in ("current", "sigma") if f in targets and (f != "current" or B[train_split].has_currents)]
    res = dict(granularity=granularity, block_deg=block_deg, primary=list(primary), groups=groups, targets=targets,
               n_blocks={s: len(B[s]) for s in splits}, feature_names=fnames, families={})
    for fam in fams:
        truth = FAMILIES[fam]["truth"]
        y = {s: getattr(B[s], truth) for s in splits}
        # learned error head: fit on TRAIN-split block errors, select on VAL (Spearman); weights = block entry counts
        w_tr = np.maximum(getattr(B[train_split], FAMILIES[fam]["count"]), 1.0)
        best, best_rho, head_tab = None, -np.inf, []
        for h in heads:
            hd = ErrorHead(**h).fit(F[train_split], y[train_split], w_tr)
            rho = spearman(hd.predict(F[val_split]), y[val_split])
            head_tab.append(dict(h, val_spearman=rho))
            if rho > best_rho:
                best, best_rho = hd, rho
        S = {s: dict(SIG[s], head=best.predict(F[s])) for s in splits}
        # affine recalibration of the log error on VAL (train errors are optimistic: the surrogate was fitted on them)
        lv, lt = np.log(np.maximum(S[val_split]["head"], 1e-3)), np.log(np.maximum(y[val_split], 1e-3))
        okv = np.isfinite(lt) & (getattr(B[val_split], FAMILIES[fam]["count"]) > 0)
        a, b = np.polyfit(lv[okv], lt[okv], 1)
        for s in splits:
            S[s]["head_cal"] = np.exp(a * np.log(np.maximum(S[s]["head"], 1e-3)) + b)
        tsets = targets[fam]
        policy_target = next(iter(tsets.values()))        # drawn as the reference line of the plots
        fr = dict(head_selected=dict(kind=best.kind, alpha=best.alpha, hidden=best.hidden, wd=best.wd), heads=head_tab,
                  head_recal=dict(a=float(a), b=float(b)), targets=tsets, policy_target=policy_target, splits={})
        for s in splits:
            bs = B[s]
            r = dict(base=bs.remaining(np.zeros(len(bs), bool)), true_block_err_mean=float(np.nanmean(y[s])),
                     spearman={k: spearman(v, y[s]) for k, v in S[s].items()}, curves={},
                     min_route={tn: {} for tn in tsets})
            if s == train_split:
                fr["splits"][s] = dict(base=r["base"], spearman=r["spearman"])
                continue
            # error mass per solver second for the 'routed = 0' metrics; plain predicted error (worst first) for the
            # '*_kept' metrics, which only ask which blocks the model may keep
            orders = {k: order_by_score(bs, v, fam) for k, v in S[s].items()}
            orders["oracle"] = oracle_order(bs, fam)
            orders_k = {k: order_by_score(bs, v, fam, per_cost=False) for k, v in S[s].items()}
            orders_k["oracle"] = order_by_score(bs, y[s], fam, per_cost=False)
            r["curves_kept"] = {}
            for k, o in orders.items():
                r["curves"][k] = selective_curve(bs, o, fracs)
                r["curves_kept"][k] = selective_curve(bs, orders_k[k], fracs)
                for tn, tg in tsets.items():
                    r["min_route"][tn][k] = min_route_for_target(bs, orders_k[k] if _is_kept(tg) else o, tg)
            r["curves"]["random"] = random_curve(bs, fracs)
            r["curves_kept"]["random"] = r["curves"]["random"]
            for tn, tg in tsets.items():
                rng = np.random.default_rng(1)
                reps = [min_route_for_target(bs, rng.permutation(len(bs)), tg) for _ in range(10)]
                r["min_route"][tn]["random"] = {k: float(np.mean([m[k] for m in reps])) for k in reps[0]}
            fr["splits"][s] = r
        # threshold policy per target set: tau on VAL, applied unchanged to the evaluation splits
        fr["threshold_policy"] = {}
        for tn, tg in tsets.items():
            pol = {}
            for k in S[val_split]:
                tau = calibrate_threshold(B[val_split], S[val_split][k], tg)
                pol[k] = dict(tau=tau, **{s: threshold_policy(B[s], S[s][k], tau) for s in splits if s != train_split})
            fr["threshold_policy"][tn] = pol
        res["families"][fam] = fr
    if verbose:
        print_summary(res, eval_splits)
    return res


def _fmt_metrics(m: dict, fam: str) -> str:
    if fam == "current":
        return (f"cur mean {m['cur_mean']:5.1f}% med {m['cur_median']:5.1f}% p90 {m['cur_p90']:5.1f}% | kept mean "
                f"{m['cur_kept_mean']:5.1f}% p90 {m['cur_kept_p90']:5.1f}%")
    return f"rms {m['rms_db']:.3f} dB p95 {m['p95_db']:.2f} dB kept rms {m['rms_kept_db']:.3f} dB"


def print_summary(res: dict, eval_splits=("test", "ood")) -> None:
    g = res["granularity"] + (f" {res['block_deg']:g} deg" if res["granularity"] == "block" else "")
    print(f"\n=== routing [{g}]  blocks: {res['n_blocks']}")
    for fam, fr in res["families"].items():
        key = FAMILIES[fam]["metrics"][0]
        print(f"--- target family: {fam}  head {fr['head_selected']} (recal {fr['head_recal']})")
        for s, r in fr["splits"].items():
            if "curves" not in r:
                continue
            print(f"[{s}] model only: {_fmt_metrics(r['base'], fam)}" + (
                f" | sigma rms {r['base']['rms_db']:.3f} dB" if fam == "current" else ""))
            fx = [c["target_frac"] for c in r["curves"]["oracle"]]
            i10, i20 = fx.index(0.1), fx.index(0.2)
            tn = list(r["min_route"])
            print(f"   {'signal':16s} spearman {key}@10% {key}@20%  | routed cost fraction (block fraction) to reach: "
                  + "; ".join(tn))
            for k in r["curves"]:
                c = r["curves"][k]
                mr = "  ".join(f"{r['min_route'][t][k]['cost_frac']:.3f} ({r['min_route'][t][k]['block_frac']:.3f})"
                               for t in tn)
                print(f"   {k:16s} {r['spearman'].get(k, float('nan')):8.3f} {c[i10][key]:9.3f} {c[i20][key]:9.3f}  | {mr}")
        for tn, pols in fr["threshold_policy"].items():
            print(f"   threshold policy, tau from val for {tn} {fr['targets'][tn]} -> routed cost fraction / metrics:")
            for k in ("head_cal", "head", *[x for x in pols if x not in ("head", "head_cal")][:3]):
                if k not in pols:
                    continue
                p = pols[k]
                cells = "  ".join(f"{s}: cost {p[s]['cost_frac']:.3f} {_fmt_metrics(p[s], fam)}"
                                  for s in ["val", *eval_splits] if s in p)
                print(f"     {k:14s} tau {p['tau']:.3g}  {cells}")


def plot_curves(res: dict, path: str, splits=("test", "ood"), signals: Optional[Sequence[str]] = None) -> None:
    """Selective-prediction curves (remaining error vs routed solver-cost fraction) of one run_routing result:
    one row per target family (current first), one column per split."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [(f, k) for f in res["families"] for k in
            (("cur_mean", "cur_kept_mean") if f == "current" else ("rms_db",))]
    ylab = {"cur_mean": "current rel. L2 err, mean over all (%)\n(routed = 0)",
            "cur_kept_mean": "current rel. L2 err, mean over\nmodel-answered blocks (%)",
            "rms_db": "sigma RMS error (dB)\n(routed = 0)"}
    lines = {"cur_mean": (10.0, 20.0), "cur_kept_mean": (10.0,), "rms_db": (1.0,)}
    fig, axes = plt.subplots(len(rows), len(splits), figsize=(5.2 * len(splits), 3.4 * len(rows)), squeeze=False)
    style = {"oracle": dict(color="#222222", ls="--"), "random": dict(color="#999999", ls=":")}
    for r_, (fam, key) in enumerate(rows):
        for c_, sp in enumerate(splits):
            ax = axes[r_, c_]
            cur = res["families"][fam]["splits"][sp]["curves_kept" if "kept" in key else "curves"]
            other = ("std_", "dev_") if fam == "current" else ("cstd_", "cdev_")   # draw the family's own signals
            names = ["oracle", "random"] + [k for k in (signals or cur) if k in cur and k not in ("oracle", "random")
                                            and not k.startswith(other)]
            for k in names:
                x = [p["cost_frac"] for p in cur[k]]
                y = [p[key] for p in cur[k]]
                ax.plot(x, y, label=k, lw=1.6, **style.get(k, {}))
            for t in lines[key]:
                ax.axhline(t, color="#c0392b", lw=0.8)
            ax.set_xlabel("routed fraction of solver cost")
            ax.set_ylabel(ylab[key], fontsize=8)
            ax.set_title(f"{sp}: route by {fam} error", fontsize=9)
            ax.grid(alpha=0.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(bottom=0)
        axes[r_, -1].legend(fontsize=7, loc="upper right")
    g = res["granularity"] + (f" {res['block_deg']:g} deg blocks" if res["granularity"] == "block" else " (design x freq)")
    fig.suptitle(f"Routing to the solver by predicted error - {g}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("predict", help="dump per-model predictions + labels + costs (+ current errors)")
    a.add_argument("--runs", nargs="+", required=True)
    a.add_argument("--names", nargs="*", default=None)
    a.add_argument("--shards", required=True)
    a.add_argument("--splits", nargs="+", default=["train", "val", "test", "ood"])
    a.add_argument("--cache-dir", default=None)
    a.add_argument("--device", default="cpu")
    a.add_argument("--no-currents", action="store_true", help="skip the RWG-coefficient (surface-current) errors")
    a.add_argument("--max-designs", type=int, default=None, help="evenly spaced subset of each split's designs")
    a.add_argument("--out", required=True)
    b = sub.add_parser("evaluate", help="routing study on a prediction dump")
    b.add_argument("--preds", nargs="+", required=True, help="prediction dump(s), merged (e.g. one per split)")
    b.add_argument("--primary", nargs="+", required=True, help="model name(s) whose (mean) prediction is served")
    b.add_argument("--ensemble", nargs="+", default=[], help="name=m1,m2,... disagreement groups")
    b.add_argument("--granularity", nargs="+", default=["item", "block"])
    b.add_argument("--block-deg", nargs="+", type=float, default=[10.0, 20.0])
    b.add_argument("--eval-splits", nargs="+", default=["test", "ood"])
    b.add_argument("--target", nargs="+", default=None, metavar="FAMILY:NAME:METRIC=MAX[,METRIC=MAX]",
                   help="named target sets, e.g. current:kept10:cur_kept_mean=10 sigma:1dB:rms_db=1,p95_db=3 "
                        "(the first set per family drives the threshold policy; default: DEFAULT_TARGETS)")
    b.add_argument("--setup-cost", action="store_true", help="add the measured per-(design,freq) setup seconds once per routed item")
    b.add_argument("--setup-frac", type=float, default=0.0, help="instead: setup = this fraction of an item's full solver cost")
    b.add_argument("--mlp-steps", type=int, default=1500, help="Adam steps of the MLP error heads (0: ridge heads only)")
    b.add_argument("--plot-dir", default=None, help="write selective-prediction curve PNGs here")
    b.add_argument("--plot-signals", nargs="*", default=None, help="signals drawn besides oracle/random (default all)")
    b.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "predict":
        import torch
        torch.set_num_threads(1)
        P = predict_splits(args.runs, args.shards, args.splits, args.cache_dir, args.device, args.names,
                           currents=not args.no_currents, max_designs=args.max_designs)
        np.savez(args.out, **P)
        print(f"[routing] wrote {args.out}")
        return P
    import torch
    torch.set_num_threads(1)
    P = load_preds(args.preds)
    groups = parse_groups(args.ensemble)
    targets = parse_targets(args.target) if args.target else None
    heads = default_heads(args.mlp_steps) if args.mlp_steps > 0 else default_heads()[:4]
    out = []
    for g in args.granularity:
        for bd in (args.block_deg if g == "block" else [0.0]):
            out.append(run_routing(P, args.primary, groups, g, bd, args.eval_splits, targets=targets,
                                   setup_cost=True if args.setup_cost else args.setup_frac, heads=heads))
            if args.plot_dir:
                os.makedirs(args.plot_dir, exist_ok=True)
                tag = g if g == "item" else f"block{bd:g}"
                plot_curves(out[-1], os.path.join(args.plot_dir, f"routing_{tag}.png"), args.eval_splits, args.plot_signals)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1, default=float)
    return out


if __name__ == "__main__":
    main()
