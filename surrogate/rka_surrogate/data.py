"""Reader for the surrogate shard format (docs/contracts/surrogate_dataset.md) and the PyTorch dataset.

Item = one (design, frequency). Everything expensive (features, token selection, interpolation operator, token graph)
is computed once per design (`DesignCache`, in memory, optionally npz-cached in `cache_dir`); a `__getitem__` only
slices labels. Extensions accepted by the reader (all optional, not yet written by the official generator):
  * `exc_mask` (u1, (Nf, Na*Np) or (Na*Np,)) per design: which excitations carry labels (partial labels); NaN in
    `sigma_m2` also marks a missing label.
  * `solve_seconds_per_exc` f32 (Nf, Na*Np) per design: per-excitation solver seconds (NaN = unknown).
`label_fraction` / `label_block` emulate partial labels on fully labelled shards (deterministic per design).

Context excitations (hybrid MLFMA + model, docs/research/conditioned-context.md): with `ctx_max` > 0 (training) every
item also carries k ~ U{0..ctx_max} SOLVED excitations of the same design and frequency (only stored-coefficient
excitations qualify: their RWG coefficients are the context), drawn at random and removed from the item's targets;
with `ctx_eval` = k > 0 (evaluation) k stored-coefficient excitations evenly spread over the sweep are the context and
are masked out of the labels (metrics are computed on the remaining, predicted excitations only).
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Optional, Sequence

import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree

from .features import N_FEATURES, knn_graph, rwg_adjacency, rwg_features
from .interp import build_interpolation, embed_points, select_tokens
from .rwg import RWG_KEYS, build_rwg_topology

DEFAULT_DATA = dict(
    shards="data/*.h5", splits=["train"], token_budget=None, token_method="auto", knn=8, interp_k=4, sharp_deg=30.0,
    n_exc_per_item=32, max_coef_exc=2, label_fraction=1.0, label_block=1, label_seed=0, mirror_augment=False,
    cache_dir=None, freq_indices=None, design_ids=None, batch_size=1, num_workers=0, preload=True,
    fine_features=False,     # also ship the static features of EVERY RWG (rwg_feat, (N,F)): needed by model.decoder=xattn
    ctx_max=0,               # train: k ~ U{0..ctx_max} solved context excitations per item (0 = no context keys at all)
    ctx_eval=0,              # eval: k evenly spread stored-coefficient excitations as context (masked out of the labels)
)


def context_eval_ids(coef_idx: np.ndarray, valid: np.ndarray, k: int) -> np.ndarray:
    """k stored-coefficient excitations evenly spread over the sweep (cell centres of k equal slices of the sorted
    stored, labelled excitations): the deterministic context set of an evaluation (the user solves k of them)."""
    avail = np.intersect1d(np.asarray(coef_idx, dtype=np.int64), np.asarray(valid, dtype=np.int64))
    k = min(int(k), avail.size)
    if k <= 0:
        return np.zeros(0, np.int64)
    pos = np.floor((np.arange(k) + 0.5) * avail.size / k).astype(np.int64)
    return avail[pos]


def _str(x):
    return x.decode("utf-8") if isinstance(x, bytes) else str(x)


def _strs(a):
    return [_str(x) for x in np.asarray(a).ravel()]


def expand_shards(spec) -> list[str]:
    """A glob / list of globs / list of files -> sorted list of existing files."""
    specs = [spec] if isinstance(spec, (str, os.PathLike)) else list(spec)
    out: list[str] = []
    for s in specs:
        hits = sorted(glob.glob(str(s)))
        out += hits if hits else ([str(s)] if os.path.isfile(str(s)) else [])
    if not out:
        raise FileNotFoundError(f"no shard matches {spec!r}")
    return sorted(dict.fromkeys(out))


def mirror_symmetric(vertices: np.ndarray, tol: float = 1e-4) -> bool:
    """True if the vertex set is symmetric under y -> -y (xz-plane mirror) within tol * body size."""
    v = np.asarray(vertices, dtype=np.float64)
    L = max(np.linalg.norm(v.max(0) - v.min(0)), 1e-12)
    m = v * np.array([1.0, -1.0, 1.0])
    d, _ = cKDTree(v).query(m)
    return bool(d.max() < tol * L)


def mirror_labels(F: np.ndarray, pol: np.ndarray) -> np.ndarray:
    """Far field of the mirrored excitation (theta, -phi, same pol) of a y -> -y symmetric body.
    F (..., 2) = (F_theta, F_phi); pol (...): tx polarisation. tx theta: (F_th, -F_ph); tx phi: (-F_th, F_ph).
    sigma = 4 pi |F|^2 is invariant."""
    s = np.where(np.asarray(pol)[..., None] == 0, np.array([1.0, -1.0]), np.array([-1.0, 1.0]))
    return F * s


@dataclass
class ShardInfo:
    path: str
    freqs: np.ndarray
    theta: np.ndarray
    phi: np.ndarray
    pols: list
    family: str
    param_names: list
    param_lo: np.ndarray = None
    param_hi: np.ndarray = None


def read_shard_info(path: str) -> ShardInfo:
    with h5py.File(path, "r") as f:
        a = f.attrs
        fmt = _str(a.get("format", ""))
        if fmt != "rka-surrogate":
            raise ValueError(f"{path}: not an rka-surrogate shard (format={fmt!r})")
        return ShardInfo(path, np.asarray(a["frequencies_hz"], dtype=np.float64), np.asarray(a["theta_deg"], dtype=np.float64),
                         np.asarray(a["phi_deg"], dtype=np.float64), _strs(a["polarizations"]), _str(a.get("family", "")),
                         _strs(a["param_names"]) if "param_names" in a else [],
                         np.asarray(a["param_lo"], dtype=np.float64) if "param_lo" in a else None,
                         np.asarray(a["param_hi"], dtype=np.float64) if "param_hi" in a else None)


@dataclass
class DesignCache:
    """Static, per-design (frequency independent) arrays."""
    vertices: np.ndarray        # (Nv,3) f32
    triangles: np.ndarray       # (Nt,3) i32
    rwg: dict                   # int32 (N,)
    L: float
    center: np.ndarray
    tok_feat: np.ndarray        # (T,F) f32
    tok_x: np.ndarray           # (T,3) f32  (x - center)/L
    tok_n: np.ndarray           # (T,3) f32
    tok_w: np.ndarray           # (T,) f32, sums to 1
    tok_spacing: float          # token spacing / L
    edge_index: np.ndarray      # (2,E) i32 over tokens
    interp_idx: np.ndarray      # (N,k) i32
    interp_w: np.ndarray        # (N,k) f32
    symmetric: bool
    n_tokens: int
    rwg_feat: Optional[np.ndarray] = None    # (N,F) f32 features of all RWGs (data.fine_features)


def build_design_cache(vertices, triangles, rwg, cfg: dict) -> DesignCache:
    v64 = np.asarray(vertices, dtype=np.float64)
    feat, g = rwg_features(v64, triangles, rwg, cfg.get("sharp_deg", 30.0))
    n = feat.shape[0]
    budget = cfg.get("token_budget") or n
    ids = select_tokens(g["mid"], g["n_avg"], int(budget), cfg.get("token_method", "auto"))
    idx, w, mass, spacing = build_interpolation(g["mid"], g["n_avg"], g["support"], ids, cfg.get("interp_k", 4))
    if ids.size == n:
        edge = rwg_adjacency(rwg, triangles.shape[0])
    else:
        edge = knn_graph(embed_points(g["mid"][ids], g["n_avg"][ids], spacing), cfg.get("knn", 8))
    L = g["L"]
    return DesignCache(
        vertices=v64.astype(np.float32), triangles=np.asarray(triangles, dtype=np.int32), rwg=rwg, L=float(L),
        center=g["center"].astype(np.float32), tok_feat=feat[ids], tok_x=((g["mid"][ids] - g["center"]) / L).astype(np.float32),
        tok_n=g["n_avg"][ids].astype(np.float32), tok_w=(mass / mass.sum()).astype(np.float32), tok_spacing=float(spacing / L),
        edge_index=edge, interp_idx=idx, interp_w=w, symmetric=mirror_symmetric(v64), n_tokens=int(ids.size),
        rwg_feat=feat if cfg.get("fine_features") else None)


_CACHE_KEYS = ("vertices", "triangles", "L", "center", "tok_feat", "tok_x", "tok_n", "tok_w", "tok_spacing", "edge_index",
               "interp_idx", "interp_w", "symmetric", "n_tokens")


def _cache_path(cache_dir, shard, design, cfg, topo_sig) -> str:
    key = json.dumps([os.path.abspath(shard), design, cfg.get("token_budget"), cfg.get("token_method"), cfg.get("knn"),
                      cfg.get("interp_k"), cfg.get("sharp_deg"), topo_sig], sort_keys=True)
    return os.path.join(cache_dir, hashlib.sha1(key.encode()).hexdigest()[:20] + ".npz")


class RcsDataset(torch.utils.data.Dataset):
    """Items (design, frequency) of the selected splits.

    mode "train": K = n_exc_per_item random labelled excitations per item (the stored-coefficient excitations are put
    first); mode "eval": all excitations (labels masked) -- use batch_size 1 for the full 362-excitation sweeps."""

    def __init__(self, shards, cfg: Optional[dict] = None, splits: Optional[Sequence[str]] = None, mode: str = "train",
                 with_coefficients: Optional[bool] = None, seed: int = 0, allow_unlabeled: bool = False):
        c = dict(DEFAULT_DATA)
        c.update(cfg or {})
        self.cfg = c
        self.mode = mode
        self.splits = list(splits if splits is not None else c["splits"])
        self.with_coeff = (mode == "train") if with_coefficients is None else with_coefficients
        self.rng = np.random.default_rng(seed)
        self.allow_unlabeled = allow_unlabeled
        self.files = expand_shards(shards)
        self.designs: list[dict] = []
        self._topo: dict[str, tuple] = {}
        self._h5: dict[str, h5py.File] = {}
        self._caches: dict[int, DesignCache] = {}
        self.info = read_shard_info(self.files[0])
        for path in self.files:
            self._index_shard(path)
        if not self.designs:
            raise ValueError(f"no designs with status ok and split in {self.splits}")
        self.items = [(d, f) for d, des in enumerate(self.designs) for f in des["freq_idx"]]
        if c.get("preload", True) and mode != "none":
            self.preload()

    # ------------------------------------------------------------------ indexing / labels
    def _index_shard(self, path: str) -> None:
        info = read_shard_info(path)
        na, npol = info.theta.size, len(info.pols)
        if path != self.files[0] and (info.freqs.shape != self.info.freqs.shape or info.theta.shape != self.info.theta.shape):
            raise ValueError(f"{path}: excitation / frequency grid differs from {self.files[0]}")
        E = na * npol
        pol_idx = np.array([0 if p == "theta" else 1 for p in info.pols])
        self.exc_theta = np.repeat(info.theta, npol)
        self.exc_phi = np.repeat(info.phi, npol)
        self.exc_pol = np.tile(pol_idx, na)
        with h5py.File(path, "r") as f:
            if "topology" in f:
                self._topo[path] = (np.asarray(f["topology/triangles"], dtype=np.int32),
                                    {k: np.asarray(f[f"topology/rwg/{k}"], dtype=np.int32) for k in RWG_KEYS})
            for did, g in f["designs"].items():
                if _str(g.attrs.get("status", "ok")) != "ok" or ("vertices" not in g) or ("sigma_m2" not in g and not self.allow_unlabeled):
                    continue
                if _str(g.attrs.get("split", "train")) not in self.splits:
                    continue
                if self.cfg.get("design_ids") and did not in self.cfg["design_ids"]:
                    continue
                if "sigma_m2" in g:
                    sig = np.asarray(g["sigma_m2"], dtype=np.float64).reshape(info.freqs.size, E, 2)
                    F = (np.asarray(g["far_field_re"], dtype=np.float64) + 1j * np.asarray(g["far_field_im"], dtype=np.float64)
                         ).reshape(info.freqs.size, E, 2)
                    mask = np.isfinite(sig).all(-1) & np.isfinite(F).all(-1)
                else:       # unlabelled candidate design (active learning pool)
                    sig = np.zeros((info.freqs.size, E, 2))
                    F = np.zeros((info.freqs.size, E, 2), dtype=complex)
                    mask = np.zeros((info.freqs.size, E), dtype=bool)
                if "exc_mask" in g:
                    m = np.asarray(g["exc_mask"]).astype(bool)
                    mask &= m.reshape(-1, E) if m.size == info.freqs.size * E else m.reshape(1, E)
                mask = self._thin_labels(mask, len(self.designs))
                cost = (np.asarray(g["solve_seconds_per_exc"], dtype=np.float64).reshape(info.freqs.size, E)
                        if "solve_seconds_per_exc" in g else None)
                if cost is None and "solve_seconds" in g.attrs:
                    cost = np.broadcast_to(np.asarray(g.attrs["solve_seconds"], dtype=np.float64).reshape(-1, 1) / E,
                                           (info.freqs.size, E)).copy()
                fidx = list(range(info.freqs.size)) if self.cfg["freq_indices"] is None else list(self.cfg["freq_indices"])
                fidx = [i for i in fidx if mask[i].any() or "sigma_m2" not in g]
                coef_idx = np.asarray(g["coeff_exc_index"], dtype=np.int64) if "coeff_exc_index" in g else np.zeros(0, np.int64)
                self.designs.append(dict(
                    path=path, id=did, split=_str(g.attrs.get("split", "train")), sigma=np.nan_to_num(sig),
                    F=np.nan_to_num(F), mask=mask, cost=cost, coef_idx=coef_idx, freq_idx=fidx, info=info,
                    params=np.asarray(g.attrs["params"], dtype=np.float64) if "params" in g.attrs else None,
                    n_unknowns=int(g.attrs.get("n_unknowns", 0))))

    def _thin_labels(self, mask: np.ndarray, d: int) -> np.ndarray:
        """label_fraction < 1: keep a random fraction of the angle blocks (same blocks for all frequencies)."""
        frac = float(self.cfg["label_fraction"])
        if frac >= 1.0:
            return mask
        nf, E = mask.shape
        na = E // len(self.info.pols)
        blk = max(1, int(self.cfg["label_block"]))
        nb = (na + blk - 1) // blk
        rng = np.random.default_rng(self.cfg["label_seed"] * 1_000_003 + d)
        keep_b = np.zeros(nb, dtype=bool)
        keep_b[rng.permutation(nb)[: max(1, int(round(frac * nb)))]] = True
        keep_a = np.repeat(keep_b, blk)[:na]
        return mask & np.repeat(keep_a, len(self.info.pols))[None, :]

    # ------------------------------------------------------------------ per-design cache
    def _topology(self, d: int):
        des = self.designs[d]
        if des["path"] in self._topo:
            return self._topo[des["path"]]
        f = self._file(des["path"])
        g = f["designs"][des["id"]]
        return (np.asarray(g["triangles"], dtype=np.int32), {k: np.asarray(g[f"rwg/{k}"], dtype=np.int32) for k in RWG_KEYS})

    def _file(self, path: str) -> h5py.File:
        if path not in self._h5:
            self._h5[path] = h5py.File(path, "r")
        return self._h5[path]

    def cache(self, d: int) -> DesignCache:
        if d in self._caches:
            return self._caches[d]
        des = self.designs[d]
        tri, rwg = self._topology(d)
        verts = np.asarray(self._file(des["path"])["designs"][des["id"]]["vertices"], dtype=np.float64)
        cd = self.cfg.get("cache_dir")
        dc = None
        if cd:
            os.makedirs(cd, exist_ok=True)
            p = _cache_path(cd, des["path"], des["id"], self.cfg, int(tri.shape[0]))
            fine = bool(self.cfg.get("fine_features"))
            if os.path.isfile(p):
                z = np.load(p, allow_pickle=False)
                if not fine or "rwg_feat" in z.files:          # a cache without rwg_feat is rebuilt when they are needed
                    dc = DesignCache(rwg=rwg, rwg_feat=z["rwg_feat"] if fine else None,
                                     **{k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in _CACHE_KEYS})
        if dc is None:
            dc = build_design_cache(verts, tri, rwg, self.cfg)
            if cd:
                tmp = f"{p[:-4]}.{os.getpid()}.tmp.npz"       # atomic: parallel jobs may share the cache dir
                extra = {"rwg_feat": dc.rwg_feat} if dc.rwg_feat is not None else {}
                np.savez(tmp, **{k: getattr(dc, k) for k in _CACHE_KEYS}, **extra)
                os.replace(tmp, p)
        self._caches[d] = dc
        return dc

    def preload(self) -> None:
        for d in range(len(self.designs)):
            self.cache(d)

    def __len__(self) -> int:
        return len(self.items)

    def __getstate__(self):
        s = self.__dict__.copy()
        s["_h5"] = {}
        return s

    # ------------------------------------------------------------------ cost accounting
    def excitation_costs(self, d: int) -> Optional[np.ndarray]:
        """(Nf, E) solver seconds per excitation of design d (NaN where unknown) or None."""
        return self.designs[d]["cost"]

    def label_cost(self) -> tuple[float, float]:
        """(seconds spent on the labelled excitations, seconds of the fully simulated designs), NaN-safe sums."""
        spent = full = 0.0
        for des in self.designs:
            if des["cost"] is None:
                continue
            c = np.nan_to_num(des["cost"])
            spent += float((c * des["mask"]).sum())
            full += float(c.sum())
        return spent, full

    # ------------------------------------------------------------------ item
    def __getitem__(self, i: int) -> dict:
        d, f = self.items[i]
        des, dc = self.designs[d], self.cache(d)
        info = des["info"]
        E = des["mask"].shape[1]
        valid = np.flatnonzero(des["mask"][f])
        theta, phi, pol = self.exc_theta.copy(), self.exc_phi.copy(), self.exc_pol.copy()
        sigma, F = des["sigma"][f].copy(), des["F"][f].copy()
        mirrored = False
        if self.cfg["mirror_augment"] and self.mode == "train" and dc.symmetric and self.rng.random() < 0.5:
            mirrored = True
            phi = -phi
            F = mirror_labels(F, pol)
        coef_pos = np.zeros(0, np.int64)
        coef_src = np.zeros(0, np.int64)
        use_ctx = int(self.cfg.get("ctx_max") or 0) > 0 or int(self.cfg.get("ctx_eval") or 0) > 0
        ctx = np.zeros(0, np.int64)
        if use_ctx and not mirrored:        # (mirrored items: no context, the coefficients are not mirrored)
            if self.mode == "train" and int(self.cfg.get("ctx_max") or 0) > 0:
                avail = np.intersect1d(des["coef_idx"], valid)
                kc = min(int(self.rng.integers(0, int(self.cfg["ctx_max"]) + 1)), avail.size)
                ctx = np.sort(self.rng.permutation(avail)[:kc]).astype(np.int64)
            elif self.mode != "train":
                ctx = context_eval_ids(des["coef_idx"], valid, int(self.cfg.get("ctx_eval") or 0))
            valid = np.setdiff1d(valid, ctx)
        if self.mode == "train":
            K = min(int(self.cfg["n_exc_per_item"]), valid.size)
            have = np.intersect1d(des["coef_idx"], valid) if (self.with_coeff and not mirrored) else np.zeros(0, np.int64)
            if have.size:
                have = self.rng.permutation(have)[: int(self.cfg["max_coef_exc"])]
            rest = np.setdiff1d(valid, have)
            sel = np.concatenate([have, self.rng.permutation(rest)[: max(0, K - have.size)]]).astype(np.int64)
            coef_src, coef_pos = have, np.arange(have.size)
            emask = np.ones(sel.size, dtype=bool)
        else:
            sel = np.arange(E)
            emask = des["mask"][f].copy()
            emask[ctx] = False                # context excitations are solved, not predicted: no metrics on them
        out = dict(
            design=d, freq_idx=f, verts=dc.vertices, tris=dc.triangles, L=dc.L, center=dc.center, freq_hz=float(info.freqs[f]),
            tok_feat=dc.tok_feat, tok_x=dc.tok_x, tok_n=dc.tok_n, tok_w=dc.tok_w, tok_spacing=dc.tok_spacing,
            edge_index=dc.edge_index, interp_idx=dc.interp_idx, interp_w=dc.interp_w,
            exc_theta=theta[sel].astype(np.float32), exc_phi=phi[sel].astype(np.float32), exc_pol=pol[sel].astype(np.int64),
            exc_mask=emask, exc_id=sel, sigma=sigma[sel].astype(np.float32), F_re=F[sel].real.astype(np.float32),
            F_im=F[sel].imag.astype(np.float32), **{f"rwg_{k}": dc.rwg[k] for k in RWG_KEYS})
        if dc.rwg_feat is not None:
            out["rwg_feat"] = dc.rwg_feat
        if self.with_coeff and self.mode == "train":
            cre, cim = self.read_coefficients(d, f, coef_src)
            out.update(coef_re=cre, coef_im=cim, coef_mask=np.ones(coef_pos.size, bool))
        if use_ctx:
            cre, cim = self.read_coefficients(d, f, ctx)
            out.update(ctx_re=cre, ctx_im=cim, ctx_theta=theta[ctx].astype(np.float32), ctx_phi=phi[ctx].astype(np.float32),
                       ctx_pol=pol[ctx].astype(np.int64), ctx_id=ctx)
        return out

    def read_coefficients(self, d: int, f: int, exc_ids) -> tuple[np.ndarray, np.ndarray]:
        """Stored RWG coefficients (re, im) (len(exc_ids), N) float32 of design d at frequency index f; every id must be
        in the design's coeff_exc_index."""
        des, dc = self.designs[d], self.cache(d)
        exc_ids = np.asarray(exc_ids, dtype=np.int64)
        n = dc.rwg["tri_plus"].size
        cre = np.zeros((exc_ids.size, n), np.float32)
        cim = np.zeros_like(cre)
        if exc_ids.size:
            g = self._file(des["path"])["designs"][des["id"]]
            ci = des["coef_idx"]
            slots = np.searchsorted(ci, exc_ids) if np.all(np.diff(ci) > 0) else \
                np.array([int(np.flatnonzero(ci == e)[0]) for e in exc_ids])
            for j, s in enumerate(slots):
                if int(ci[int(s)]) != int(exc_ids[j]):
                    raise KeyError(f"excitation {int(exc_ids[j])} has no stored coefficients")
                cre[j] = g["coeff_re"][f, int(s)]
                cim[j] = g["coeff_im"][f, int(s)]
        return cre, cim


def collate(items: list[dict]) -> dict:
    """Pad a list of dataset items into a batch of tensors (tokens, RWGs, vertices, excitations padded; masks given)."""
    B = len(items)
    pad = lambda key, shape, dtype: np.zeros((B,) + tuple(shape), dtype=dtype)                  # noqa: E731
    Nv = max(it["verts"].shape[0] for it in items)
    Nt = max(it["tris"].shape[0] for it in items)
    N = max(it["rwg_tri_plus"].shape[0] for it in items)
    T = max(it["tok_feat"].shape[0] for it in items)
    K = max(it["exc_theta"].shape[0] for it in items)
    kk = items[0]["interp_idx"].shape[1]
    b: dict[str, np.ndarray] = dict(
        verts=pad("verts", (Nv, 3), np.float32), tris=pad("tris", (Nt, 3), np.int32), rwg_mask=pad("m", (N,), bool),
        tok_feat=pad("f", (T, items[0]["tok_feat"].shape[1]), np.float32), tok_x=pad("x", (T, 3), np.float32),
        tok_n=np.tile(np.array([0, 0, 1], np.float32), (B, T, 1)), tok_w=pad("w", (T,), np.float32), tok_mask=pad("m", (T,), bool),
        interp_idx=pad("i", (N, kk), np.int32), interp_w=pad("w", (N, kk), np.float32),
        exc_theta=pad("e", (K,), np.float32), exc_phi=pad("e", (K,), np.float32), exc_pol=pad("e", (K,), np.int64),
        exc_mask=pad("e", (K,), bool), exc_id=pad("e", (K,), np.int64), sigma=pad("s", (K, 2), np.float32),
        F_re=pad("s", (K, 2), np.float32), F_im=pad("s", (K, 2), np.float32))
    for k in RWG_KEYS:
        b[f"rwg_{k}"] = pad(k, (N,), np.int32)
    if "rwg_feat" in items[0]:
        b["rwg_feat"] = pad("f", (N, items[0]["rwg_feat"].shape[1]), np.float32)
    edges = []
    scal = {k: np.zeros(B, np.float32) for k in ("L", "tok_spacing")}
    freq = np.zeros(B, np.float64)
    center = np.zeros((B, 3), np.float32)
    for i, it in enumerate(items):
        nv, nt, n, t, kx = it["verts"].shape[0], it["tris"].shape[0], it["rwg_tri_plus"].shape[0], it["tok_feat"].shape[0], it["exc_theta"].shape[0]
        b["verts"][i, :nv], b["tris"][i, :nt] = it["verts"], it["tris"]
        b["rwg_mask"][i, :n] = True
        for k in RWG_KEYS:
            b[f"rwg_{k}"][i, :n] = it[f"rwg_{k}"]
        for k in ("tok_feat", "tok_x", "tok_n", "tok_w"):
            b[k][i, :t] = it[k]
        b["tok_mask"][i, :t] = True
        b["interp_idx"][i, :n], b["interp_w"][i, :n] = it["interp_idx"], it["interp_w"]
        if "rwg_feat" in b:
            b["rwg_feat"][i, :n] = it["rwg_feat"]
        for k in ("exc_theta", "exc_phi", "exc_pol", "exc_mask", "exc_id", "sigma", "F_re", "F_im"):
            b[k][i, :kx] = it[k]
        if kx < K:      # padded excitations: copy a valid direction so the physics stays finite
            b["exc_theta"][i, kx:], b["exc_phi"][i, kx:] = it["exc_theta"][0], it["exc_phi"][0]
        edges.append(it["edge_index"].astype(np.int64) + i * T)
        scal["L"][i], scal["tok_spacing"][i], freq[i], center[i] = it["L"], it["tok_spacing"], it["freq_hz"], it["center"]
    batch = {k: torch.from_numpy(v) for k, v in b.items()}
    batch["edge_index"] = torch.from_numpy(np.concatenate(edges, axis=1))
    batch.update(L=torch.from_numpy(scal["L"]), tok_spacing=torch.from_numpy(scal["tok_spacing"]), freq_hz=torch.from_numpy(freq),
                 center=torch.from_numpy(center), design=torch.tensor([it["design"] for it in items]),
                 freq_idx=torch.tensor([it["freq_idx"] for it in items]))
    if "coef_re" in items[0]:
        Kc = max(it["coef_re"].shape[0] for it in items)
        cre = np.zeros((B, Kc, N), np.float32)
        cim = np.zeros_like(cre)
        cm = np.zeros((B, Kc), bool)
        for i, it in enumerate(items):
            kc, n = it["coef_re"].shape
            cre[i, :kc, :n], cim[i, :kc, :n], cm[i, :kc] = it["coef_re"], it["coef_im"], True
        batch.update(coef_re=torch.from_numpy(cre), coef_im=torch.from_numpy(cim), coef_mask=torch.from_numpy(cm))
    if "ctx_re" in items[0]:            # context excitations (solved coefficients), padded to the largest k of the batch
        C = max(it["ctx_re"].shape[0] for it in items)
        cre = np.zeros((B, C, N), np.float32)
        cim = np.zeros_like(cre)
        cth, cph = np.full((B, C), 90.0, np.float32), np.zeros((B, C), np.float32)
        cpol, cid, cm = np.zeros((B, C), np.int64), np.full((B, C), -1, np.int64), np.zeros((B, C), bool)
        for i, it in enumerate(items):
            kc, n = it["ctx_re"].shape
            cre[i, :kc, :n], cim[i, :kc, :n], cm[i, :kc] = it["ctx_re"], it["ctx_im"], True
            cth[i, :kc], cph[i, :kc], cpol[i, :kc], cid[i, :kc] = it["ctx_theta"], it["ctx_phi"], it["ctx_pol"], it["ctx_id"]
        batch.update(ctx_re=torch.from_numpy(cre), ctx_im=torch.from_numpy(cim), ctx_theta=torch.from_numpy(cth),
                     ctx_phi=torch.from_numpy(cph), ctx_pol=torch.from_numpy(cpol), ctx_id=torch.from_numpy(cid),
                     ctx_mask=torch.from_numpy(cm))
    return batch


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
