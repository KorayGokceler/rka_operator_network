"""Reader for the surrogate shard format (docs/contracts/surrogate_dataset.md) and the PyTorch dataset.

Item = one (design, frequency). Everything expensive (features, token selection, interpolation operator, token graph)
is computed once per design (`DesignCache`, in memory, optionally npz-cached in `cache_dir`); a `__getitem__` only
slices labels. Extensions accepted by the reader (all optional, not yet written by the official generator):
  * `exc_mask` (u1, (Nf, Na*Np) or (Na*Np,)) per design: which excitations carry labels (partial labels); NaN in
    `sigma_m2` also marks a missing label.
  * `solve_seconds_per_exc` f32 (Nf, Na*Np) per design: per-excitation solver seconds (NaN = unknown).
`label_fraction` / `label_block` emulate partial labels on fully labelled shards (deterministic per design).
"""
from __future__ import annotations

import functools
import glob
import hashlib
import json
import os
import zipfile
import zlib
from dataclasses import dataclass
from typing import Optional, Sequence

import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree

from .features import FEATURE_NAMES, knn_graph, rwg_adjacency, rwg_features
from .interp import build_interpolation, embed_points, select_tokens
from .rwg import RWG_KEYS

_SUPPORT = FEATURE_NAMES.index("sqrtSupport")

DEFAULT_DATA = dict(
    shards="data/*.h5", splits=["train"], token_budget=None, token_method="auto", knn=8, interp_k=4, sharp_deg=30.0,
    n_exc_per_item=32, max_coef_exc=2, label_fraction=1.0, label_block=1, label_seed=0, mirror_augment=False,
    cache_dir=None, freq_indices=None, design_ids=None, batch_size=1, num_workers=0, preload=True,
    fine_features=False,     # also ship the static features of EVERY RWG (rwg_feat, (N,F)): needed by model.decoder=xattn
    anchors=None,            # int: precompute the model's farthest-point anchors (+ Voronoi masses) once per design and
                             # ship them in the batch (model.backbone=anchor with model.n_anchors == this; GPU speed)
    pin_memory=False,        # DataLoader pin_memory (GPU: asynchronous host -> device copies)
    val_batch_size=1,        # validation only: items per forward (training uses batch_size)
    val_num_workers=None,    # validation loader processes; None: min(num_workers, 2)
    prepare_workers=None,    # processes that build the missing per-design feature caches in parallel before training
                             # (needs cache_dir); None: CPU count - 1, 0 / 1: in this process, one design after another
    max_cache_gb=None,       # RAM for the per-design features (~55 MB per design at N = 365k); the least recently used
                             # design is dropped and read back from cache_dir. None: no limit while all designs fit in
                             # 70 % of the free memory (the loader processes share these pages)
    val_fraction=0.0,        # move this fraction of the "train" designs to "val" (deterministic hash of the design id);
                             # for shards generated without a val split (TRUBA large_v1: train / test / ood only)
    n_query=4096,            # random query RWGs per training item, resampled every __getitem__ (model.decoder=query);
                             # 0: no queries (full coef_re / coef_im and rwg_feat, e.g. the coefficient-validation set)
    query=False,             # ship queries (q_idx, q_feat, q_coef_*, tok_coef_*) in train mode; set by
                             # config.resolve_derived for model.decoder=query
    # model.arch=abupt (AB-UPT, Alkin et al. 2025): every item ships uniform random anchor RWGs, geometry points,
    # supernodes and their radius graph (see abupt_sample); set by config.resolve_derived
    abupt=False,
    n_anchor=16384,          # anchor RWGs per item (A = min(n_anchor, N)); also n_query queries from the non-anchors
    geo_points=65536,        # geometry points (RWG midpoints) of the geometry branch (G = min(geo_points, N))
    geo_supernodes=16384,    # supernodes, a subset of the geometry points (S = min(geo_supernodes, G))
    geo_radius="auto",       # supernode pooling radius in normalised units ((x - centre)/L); "auto": 2.5 *
                             # sqrt(total support area / G), i.e. ~20 geometry points per supernode on average
    geo_max_degree=32,       # at most this many neighbours per supernode (nearest first, the supernode itself included)
    compact=False,           # abupt / query training items without the RWGs that the step does not use (see compact_item): the same
                             # loss, ~10 times fewer bytes at N = 1M. Set by config.resolve_derived (off with train.ff_every,
                             # whose steps decode every RWG)
    eval_labelled_only=False,  # mode "eval": only the labelled excitations (+ a few unlabelled, masked ones, so that all
                             # items have the same number). Set for the validation set by train.build_datasets
    eval_seed=0,             # eval / coef-val / inference anchors and geometry: rng seeded by (eval_seed, design, freq)
)

# column of sqrt(support area)/L in rwg_feat (features.FEATURE_NAMES)
_SQRT_SUPPORT = -1


def _design_hash(design_id: str) -> int:
    """Stable (process / run independent) integer of a design id (Python's hash() is salted per process)."""
    return int(hashlib.sha1(str(design_id).encode(), usedforsecurity=False).hexdigest()[:12], 16)


def abupt_eval_rngs(eval_seed: int, design_id: str, freq_idx: int):
    """(anchor rng, geometry rng) of the deterministic (eval / coef-val / inference) draws of one (design, frequency):
    the same in every epoch, process and dataset instance; two independent streams. Different eval_seed values give
    independent draws (anchor-draw averaging at inference)."""
    base = [int(eval_seed) & 0xFFFFFFFFFFFFFFFF, _design_hash(design_id), int(freq_idx)]
    return np.random.default_rng(base + [0]), np.random.default_rng(base + [1])


def supernode_radius(rwg_feat: np.ndarray, n_geo: int, radius="auto") -> float:
    """Radius of the supernode pooling graph in normalised units. "auto" (or None): 2.5 * sqrt(A / G) with A the total
    support area of the RWGs in normalised units (sum of sqrtSupport^2 ~ surface area / L^2), i.e. 2.5 times the mean
    geometry-point spacing (~ pi * 2.5^2 ~ 20 points inside the radius on a smooth surface)."""
    if radius is None or (isinstance(radius, str) and radius.lower() == "auto"):
        area = float(np.square(np.asarray(rwg_feat[:, _SQRT_SUPPORT], dtype=np.float64)).sum())
        return 2.5 * float(np.sqrt(area / max(int(n_geo), 1)))
    r = float(radius)
    if not r > 0:
        raise ValueError(f"data.geo_radius must be > 0 or 'auto', got {radius!r}")
    return r


def radius_neighbours(pos: np.ndarray, centres: np.ndarray, radius: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Radius graph of the supernode pooling: for every centre (positions into `pos`) at most k points of `pos` within
    `radius` (Euclidean, <=), nearest first, the centre itself always in column 0 (so every row has >= 1 neighbour).
    Returns (nbr (S, k) int64 positions into pos, 0 where padded; mask (S, k) bool)."""
    pos = np.asarray(pos, dtype=np.float64)
    centres = np.asarray(centres, dtype=np.int64)
    S, k = centres.size, max(1, int(k))
    if S == 0:
        return np.zeros((0, k), np.int64), np.zeros((0, k), bool)
    tree = cKDTree(pos, balanced_tree=False, compact_nodes=False)     # faster build; queries cost about the same
    # cKDTree.query: sorted by distance, inf / len(pos) where fewer than k points lie within the bound
    dist, nbr = tree.query(pos[centres], k=k, distance_upper_bound=float(radius) * (1.0 + 1e-9))
    dist, nbr = np.asarray(dist).reshape(S, k), np.asarray(nbr, dtype=np.int64).reshape(S, k)
    mask = np.isfinite(dist)
    nbr[~mask] = 0
    # the centre is at distance 0; it is not in column 0 only for duplicate positions (ties at 0) -> move it there
    bad = np.flatnonzero(~((nbr[:, 0] == centres) & mask[:, 0]))
    for s in bad:
        hit = np.flatnonzero((nbr[s] == centres[s]) & mask[s])
        if hit.size:
            j = int(hit[0])
            nbr[s, [0, j]] = nbr[s, [j, 0]]
        else:
            nbr[s, 1:], mask[s, 1:] = nbr[s, :-1].copy(), mask[s, :-1].copy()
            nbr[s, 0], mask[s, 0] = centres[s], True
    return nbr, mask


def abupt_sample(rwg_feat: np.ndarray, rng_anchor: np.random.Generator, rng_geo: np.random.Generator,
                 n_anchor: int = 16384, n_query: int = 0, geo_points: int = 65536, geo_supernodes: int = 16384,
                 geo_radius="auto", geo_max_degree: int = 32) -> dict:
    """AB-UPT index sets of one (design, frequency) item (official AnchorPointSamplingPreprocessor with keep_queries:
    one uniform permutation of the N RWGs, the first A are the anchors, the next Q the queries; geometry branch: G
    uniform geometry points, S uniform supernodes among them, radius graph of the supernodes over the geometry points).
    All index arrays are sorted (memory locality; the model is permutation invariant). Returns a_idx (A,), q_idx (Q,)
    (only if n_query > 0 and N > A), geo_idx (G,) RWG indices; sn_idx (S,) and sn_nbr (S, K) positions into geo_idx;
    sn_nbr_mask (S, K); geo_radius (float, normalised units)."""
    n = int(rwg_feat.shape[0])
    A = min(int(n_anchor), n)
    perm = rng_anchor.permutation(n)
    out = dict(a_idx=np.sort(perm[:A]).astype(np.int64))
    Q = min(int(n_query or 0), n - A)
    if Q > 0:                       # every RWG is an anchor (N <= n_anchor): no queries
        out["q_idx"] = np.sort(perm[A:A + Q]).astype(np.int64)
    G = min(int(geo_points), n)
    geo = np.sort(rng_geo.permutation(n)[:G]).astype(np.int64)
    S = min(int(geo_supernodes), G)
    sn = np.sort(rng_geo.permutation(G)[:S]).astype(np.int64)
    r = supernode_radius(rwg_feat, G, geo_radius)
    nbr, mask = radius_neighbours(rwg_feat[geo, :3], sn, r, int(geo_max_degree))
    out.update(geo_idx=geo, sn_idx=sn, sn_nbr=nbr, sn_nbr_mask=mask, geo_radius=r)
    return out


def compact_item(it: dict, index_keys=("a_idx", "q_idx", "geo_idx")) -> dict:
    """A training item cut down to the RWGs of its index sets (anchors, queries, geometry points), with their triangles
    and vertices. Everything is renumbered, so the model sees a smaller mesh whose RWGs are all in use; per-RWG values
    (features, quadrature, labels) are the same. Not for steps that need the whole surface (far field, full decoding)."""
    n = it["rwg_tri_plus"].shape[0]

    def renumber(size, used):
        keep = np.zeros(size, bool)
        for u in used:
            keep[u] = True
        ids = np.flatnonzero(keep)
        new = np.zeros(size, np.int32)
        new[ids] = np.arange(ids.size, dtype=np.int32)
        return ids, new

    keys = [k for k in index_keys if k in it]
    ids, new = renumber(n, [it[k] for k in keys])
    out = {k: v for k, v in it.items() if k != "tok_rwg"}                 # tok_rwg: RWG numbers of the whole mesh
    for k in keys:
        out[k] = new[it[k]].astype(np.int64)
    for k in ("rwg_feat", "interp_idx", "interp_w", *(f"rwg_{r}" for r in RWG_KEYS)):
        if k in it:
            out[k] = it[k][ids]
    tid, tnew = renumber(it["tris"].shape[0], [out["rwg_tri_plus"], out["rwg_tri_minus"]])
    tris = it["tris"][tid]
    vid, vnew = renumber(it["verts"].shape[0], [tris.ravel()])            # an RWG's own vertices are corners of these
    out["verts"], out["tris"] = it["verts"][vid], vnew[tris]
    for r in RWG_KEYS:
        out[f"rwg_{r}"] = (tnew if r.startswith("tri_") else vnew)[out[f"rwg_{r}"]]
    return out


def _str(x):
    return x.decode("utf-8") if isinstance(x, bytes) else str(x)


def _strs(a):
    return [_str(x) for x in np.asarray(a).ravel()]


def design_split(design_id: str, split: str, val_fraction: float = 0.0) -> str:
    """Split of a design: a "train" design whose hash(id) < val_fraction becomes "val" (same for every run / process)."""
    if split == "train" and val_fraction and float(val_fraction) > 0:
        h = int(hashlib.sha1(design_id.encode(), usedforsecurity=False).hexdigest()[:8], 16) / 2.0 ** 32
        if h < float(val_fraction):
            return "val"
    return split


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
    tok_ids: Optional[np.ndarray] = None     # (T,) i32 RWG index of every token (select_tokens)
    rwg_feat: Optional[np.ndarray] = None    # (N,F) f32 features of all RWGs (data.fine_features)
    anchor_idx: Optional[np.ndarray] = None  # (A,) i64 farthest-point anchors of the tokens (data.anchors)
    anchor_valid: Optional[np.ndarray] = None
    anchor_mass: Optional[np.ndarray] = None


def _attach_anchors(dc: "DesignCache", n_anchors) -> "DesignCache":
    """data.anchors: farthest-point anchors + masses of the design's tokens (backbones.precompute_anchors)."""
    if n_anchors and dc.anchor_idx is None:
        from .backbones import precompute_anchors
        r = precompute_anchors(dc.tok_x, dc.tok_w, int(n_anchors))
        if r is not None:
            dc.anchor_idx, dc.anchor_valid, dc.anchor_mass = r
    return dc


@functools.lru_cache(maxsize=1)
def _selection_code() -> str:
    """The source of everything that decides the selected points: changed code never reads the picks of the old code."""
    import inspect

    from . import backbones, interp
    return "".join(map(inspect.getsource, (interp, rwg_features, backbones.precompute_anchors, backbones.fps_indices,
                                           backbones.anchor_mass)))


def _picks_path(vertices: np.ndarray, triangles, rwg, cfg: dict) -> Optional[str]:
    """File with the selected points of this very mesh (tokens, anchors) in RKA_FEATURE_KEEP_DIR, a folder that outlives
    the machine (Google Drive on Colab). ~0.3 MB per design; selecting them is ~80 % of the preparation at N = 1M. The
    name is a digest of the mesh and the settings, so the location of the shard does not matter."""
    keep = os.environ.get("RKA_FEATURE_KEEP_DIR", "").strip()
    if not keep:
        return None
    h = hashlib.sha1(json.dumps([cfg.get("token_budget"), cfg.get("token_method"), cfg.get("interp_k"), cfg.get("anchors"),
                                 _selection_code()]).encode(), usedforsecurity=False)
    for a in (vertices, np.asarray(triangles, np.int32), *(np.asarray(rwg[k], np.int32) for k in RWG_KEYS)):
        h.update(np.ascontiguousarray(a))
    return os.path.join(keep, h.hexdigest()[:24] + ".npz")


def _load_picks(path: Optional[str], n: int) -> dict:
    """{} when there is no usable file (missing, cut off, unreadable drive): the points are then selected again."""
    try:
        with np.load(path or "", allow_pickle=False) as z:
            p = {k: z[k] for k in z.files}
        ids = p["tok_ids"]
        ok = 0 < ids.size <= n and int(ids.min()) >= 0 and int(ids.max()) < n
        if "anchor_idx" in p:
            ok = ok and p["anchor_idx"].shape == p["anchor_mass"].shape and int(p["anchor_idx"].max()) < ids.size
        return p if ok else {}
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error):
        return {}


def _save_picks(path: str, dc: "DesignCache") -> None:
    anchors = {} if dc.anchor_idx is None else {k: getattr(dc, k) for k in _ANCHOR_KEYS}
    tmp = f"{path[:-4]}.{os.getpid()}.tmp.npz"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(tmp, tok_ids=dc.tok_ids, **anchors)
        os.replace(tmp, path)
    except OSError as exc:                                   # full or disconnected drive: the training does not need it
        print(f"[data] the selected points could not be kept in {path}: {exc}", flush=True)


def build_design_cache(vertices, triangles, rwg, cfg: dict) -> DesignCache:
    v64 = np.asarray(vertices, dtype=np.float64)
    feat, g = rwg_features(v64, triangles, rwg, cfg.get("sharp_deg", 30.0))
    n = feat.shape[0]
    budget = cfg.get("token_budget") or n
    kept = _picks_path(v64, triangles, rwg, cfg) if budget < n else None
    picks = _load_picks(kept, n)
    ids = picks["tok_ids"] if picks else select_tokens(g["mid"], g["n_avg"], int(budget), cfg.get("token_method", "auto"))
    idx, w, mass, spacing = build_interpolation(g["mid"], g["n_avg"], g["support"], ids, cfg.get("interp_k", 4))
    if ids.size == n:
        edge = rwg_adjacency(rwg, triangles.shape[0])
    else:
        edge = knn_graph(embed_points(g["mid"][ids], g["n_avg"][ids], spacing), cfg.get("knn", 8))
    L = g["L"]
    dc = DesignCache(
        vertices=v64.astype(np.float32), triangles=np.asarray(triangles, dtype=np.int32), rwg=rwg, L=float(L),
        center=g["center"].astype(np.float32), tok_feat=feat[ids], tok_x=((g["mid"][ids] - g["center"]) / L).astype(np.float32),
        tok_n=g["n_avg"][ids].astype(np.float32), tok_w=(mass / mass.sum()).astype(np.float32), tok_spacing=float(spacing / L),
        edge_index=edge, interp_idx=idx, interp_w=w, symmetric=mirror_symmetric(v64), n_tokens=int(ids.size),
        tok_ids=np.asarray(ids, dtype=np.int32), rwg_feat=feat if cfg.get("fine_features") else None)
    if "anchor_idx" in picks:
        dc.anchor_idx, dc.anchor_valid, dc.anchor_mass = (picks[k] for k in _ANCHOR_KEYS)
    _attach_anchors(dc, cfg.get("anchors"))
    if kept and not picks:
        _save_picks(kept, dc)
    return dc


_CACHE_KEYS = ("vertices", "triangles", "L", "center", "tok_feat", "tok_x", "tok_n", "tok_w", "tok_spacing", "edge_index",
               "interp_idx", "interp_w", "symmetric", "n_tokens", "tok_ids")


def _read_design_mesh(f: h5py.File, did: str):
    """(vertices f64, triangles i32, rwg) of a design: its own topology if it has one, else the file's shared one."""
    g = f["designs"][did]
    src = g if "triangles" in g else f["topology"]
    tri = np.asarray(src["triangles"], dtype=np.int32)
    rwg = {k: np.asarray(src[f"rwg/{k}"], dtype=np.int32) for k in RWG_KEYS}
    return np.asarray(g["vertices"], dtype=np.float64), tri, rwg


_ANCHOR_KEYS = ("anchor_idx", "anchor_valid", "anchor_mass")


def _save_cache(path: str, dc: "DesignCache", n_anchors=None) -> None:
    tmp = f"{path[:-4]}.{os.getpid()}.tmp.npz"            # atomic: parallel jobs may share the cache dir
    extra = {"rwg_feat": dc.rwg_feat} if dc.rwg_feat is not None else {}
    if n_anchors and dc.anchor_idx is not None:            # seconds per design at 65k tokens: kept as well
        extra.update(anchor_n=int(n_anchors), **{k: getattr(dc, k) for k in _ANCHOR_KEYS})
    np.savez(tmp, **{k: getattr(dc, k) for k in _CACHE_KEYS}, **extra)
    os.replace(tmp, path)


def _prepare_to_disk(args) -> str:
    """Pool task of RcsDataset.preload: build one design's feature cache and write it to its npz path."""
    shard, did, cfg, path = args
    with h5py.File(shard, "r") as f:
        v, tri, rwg = _read_design_mesh(f, did)
    _save_cache(path, build_design_cache(v, tri, rwg, cfg), cfg.get("anchors"))
    return did


def _nbytes(dc: "DesignCache") -> int:
    vals = list(vars(dc).values())
    return sum(a.nbytes for v in vals for a in (v.values() if isinstance(v, dict) else (v,)) if isinstance(a, np.ndarray))


def _free_memory() -> int:
    """Bytes this process may still use: MemAvailable, bounded by the SLURM memory request."""
    free = 8 * 2 ** 30
    try:
        with open("/proc/meminfo") as f:
            free = next(int(ln.split()[1]) * 1024 for ln in f if ln.startswith("MemAvailable"))
    except (OSError, StopIteration, ValueError):
        pass
    lim = os.environ.get("SLURM_MEM_PER_NODE", "")
    return min(free, int(lim) * 2 ** 20) if lim.isdigit() and int(lim) > 0 else free


def _cache_path(cache_dir, shard, design, cfg, topo_sig) -> str:
    key = json.dumps([os.path.abspath(shard), design, cfg.get("token_budget"), cfg.get("token_method"), cfg.get("knn"),
                      cfg.get("interp_k"), cfg.get("sharp_deg"), topo_sig], sort_keys=True)
    return os.path.join(cache_dir, hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:20] + ".npz")


class RcsDataset(torch.utils.data.Dataset):
    """Items (design, frequency) of the selected splits.

    mode "train": K = n_exc_per_item random labelled excitations per item (the stored-coefficient excitations are put
    first); mode "eval": all excitations (labels masked) -- use batch_size 1 for the full 362-excitation sweeps.

    data.abupt: anchors / geometry points / supernodes (abupt_sample) are drawn from self.rng on every call in train
    mode, from abupt_eval_rngs(eval_seed, design, freq) otherwise or with deterministic=True (coefficient-validation
    set: train-mode excitation selection, fixed anchors, full coef_re / coef_im rows)."""

    def __init__(self, shards, cfg: Optional[dict] = None, splits: Optional[Sequence[str]] = None, mode: str = "train",
                 with_coefficients: Optional[bool] = None, seed: int = 0, allow_unlabeled: bool = False,
                 deterministic: bool = False):
        c = dict(DEFAULT_DATA)
        c.update(cfg or {})
        self.cfg = c
        self.mode = mode
        self.abupt = bool(c.get("abupt"))
        self.deterministic = bool(deterministic)
        self._seed = int(seed)
        self._rng_worker = None
        self.splits = list(splits if splits is not None else c["splits"])
        self.with_coeff = (mode == "train") if with_coefficients is None else with_coefficients
        self.rng = np.random.default_rng(seed)
        self.allow_unlabeled = allow_unlabeled
        self.files = expand_shards(shards)
        self.designs: list[dict] = []
        self._topo: dict[str, tuple] = {}
        self._h5: dict[str, h5py.File] = {}
        self._caches: dict[int, DesignCache] = {}      # insertion order = least recently used first
        self._cache_bytes = 0
        gb = c.get("max_cache_gb")
        free = _free_memory()
        self._cache_limit = float(gb) * 2 ** 30 if gb is not None else 0.7 * free
        # once designs are exchanged, every loader process fills its own copy: smaller share each
        self._cache_limit_full = self._cache_limit if gb is not None else 0.7 * free / (1 + int(c.get("num_workers") or 0))
        self.info = read_shard_info(self.files[0])
        for path in self.files:
            self._index_shard(path)
        if not self.designs:
            raise ValueError(f"no designs with status ok and split in {self.splits}")
        self.items = [(d, f) for d, des in enumerate(self.designs) for f in des["freq_idx"]]
        self._eval_k = None                            # eval items: number of excitations (None: all)
        if c.get("eval_labelled_only") and mode == "eval":
            self._eval_k = max(1, max(int(self.designs[d]["mask"][f].sum()) for d, f in self.items))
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
                split = design_split(did, _str(g.attrs.get("split", "train")), self.cfg.get("val_fraction") or 0.0)
                if split not in self.splits:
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
                if "label_mask" in g:        # datagen: 0 = not simulated / label dropped (datagen subset --field)
                    lm = np.asarray(g["label_mask"]).astype(bool)
                    if lm.size == info.freqs.size * E:
                        mask &= lm.reshape(-1, E)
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
                # which stored currents exist at which frequency: with random angles per frequency (datagen plan --angles)
                # coeff_exc_index is the union over the frequencies.  n_iterations = -1: never solved.
                coef_have = np.ones((info.freqs.size, coef_idx.size), dtype=bool)
                if coef_idx.size and "n_iterations" in g and g["n_iterations"].size == info.freqs.size * E:
                    solved = np.asarray(g["n_iterations"]).reshape(info.freqs.size, E)[:, coef_idx] >= 0
                    if solved.any():
                        coef_have = solved
                freqs = info.freqs                   # a design may have its own frequencies (jittered sampling)
                if "frequencies_hz" in g.attrs:
                    freqs = np.asarray(g.attrs["frequencies_hz"], dtype=np.float64).reshape(-1)
                    if freqs.size != info.freqs.size:
                        raise ValueError(f"{path}:{did}: {freqs.size} frequencies, the shard grid has {info.freqs.size}")
                self.designs.append(dict(
                    path=path, id=did, split=split, sigma=np.nan_to_num(sig),
                    F=np.nan_to_num(F), mask=mask, cost=cost, coef_idx=coef_idx, coef_have=coef_have, freq_idx=fidx, info=info, freqs=freqs,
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
        f = self._file(des["path"])
        g = f["designs"][des["id"]]
        if "triangles" not in g and des["path"] in self._topo:     # the file's shared topology (else the design's own)
            return self._topo[des["path"]]
        return (np.asarray(g["triangles"], dtype=np.int32), {k: np.asarray(g[f"rwg/{k}"], dtype=np.int32) for k in RWG_KEYS})

    def _file(self, path: str) -> h5py.File:
        if path not in self._h5:
            self._h5[path] = h5py.File(path, "r")
        return self._h5[path]

    def cache(self, d: int) -> DesignCache:
        if d in self._caches:
            dc = self._caches.pop(d)
            self._caches[d] = dc                                # most recently used
            return dc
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
                # a cache without tok_ids (older format) is rebuilt; one without rwg_feat when they are needed
                if "tok_ids" in z.files and (not fine or "rwg_feat" in z.files):
                    dc = DesignCache(rwg=rwg, rwg_feat=z["rwg_feat"] if fine else None,
                                     **{k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in _CACHE_KEYS})
                    if "anchor_n" in z.files and int(z["anchor_n"]) == int(self.cfg.get("anchors") or 0):
                        dc.anchor_idx, dc.anchor_valid, dc.anchor_mass = (z[k] for k in _ANCHOR_KEYS)
                    dc = _attach_anchors(dc, self.cfg.get("anchors"))    # tokens only: other anchor counts share the file
        if dc is None:
            dc = build_design_cache(verts, tri, rwg, self.cfg)
            if cd:
                _save_cache(p, dc, self.cfg.get("anchors"))
        self._caches[d] = dc
        self._cache_bytes += _nbytes(dc)
        if self._cache_bytes > self._cache_limit:
            self._cache_limit = self._cache_limit_full
        while self._cache_bytes > self._cache_limit and len(self._caches) > 1:
            self._cache_bytes -= _nbytes(self._caches.pop(next(iter(self._caches))))
        return dc

    def _cache_file(self, d: int) -> Optional[str]:
        cd = self.cfg.get("cache_dir")
        if not cd:
            return None
        des = self.designs[d]
        tri, _ = self._topology(d)
        return _cache_path(cd, des["path"], des["id"], self.cfg, int(tri.shape[0]))

    def preload(self, log=None) -> None:
        """Feature caches of every design. The missing ones are built by a process pool first (prepare_workers,
        default CPU count - 1; the work per design is serial numpy / scipy, so this is the speed-up), written to
        cache_dir, then loaded here."""
        log = log or (lambda m: print(f"[data] {m}", flush=True))
        nw = self.cfg.get("prepare_workers")
        nw = max(1, (os.cpu_count() or 1) - 1) if nw is None else int(nw)
        if self.cfg.get("cache_dir") and nw > 1:
            os.makedirs(self.cfg["cache_dir"], exist_ok=True)
            fine = bool(self.cfg.get("fine_features"))
            todo = []
            for d in range(len(self.designs)):
                if d in self._caches:
                    continue
                p = self._cache_file(d)
                if os.path.isfile(p):
                    with np.load(p, allow_pickle=False) as z:     # same rebuild rule as cache()
                        if "tok_ids" in z.files and (not fine or "rwg_feat" in z.files):
                            continue
                todo.append((self.designs[d]["path"], self.designs[d]["id"], dict(self.cfg), p))
            if len(todo) > 1:
                try:
                    self._prepare_parallel(todo, min(nw, len(todo)), log)
                except Exception as exc:  # noqa: BLE001 - the serial loop below builds whatever is missing
                    log(f"parallel feature preparation failed ({type(exc).__name__}: {exc}); continuing serially")
        every = max(8, len(self.designs) // 8)
        for d in range(len(self.designs)):
            self.cache(d)
            if (d + 1) % every == 0:
                log(f"loaded {d + 1}/{len(self.designs)} designs ({self._cache_bytes / 2**30:.1f} GB, "
                    f"{_free_memory() / 2**30:.0f} GB of memory free)")
            if len(self._caches) <= d:                          # memory budget reached: the rest is read when needed
                log(f"features of {len(self._caches)}/{len(self.designs)} designs fit in {self._cache_limit / 2**30:.1f} GB "
                    + ("(data.max_cache_gb), the others are read from data.cache_dir" if self.cfg.get("cache_dir") else
                       "(data.max_cache_gb), the others are recomputed at every use: set data.cache_dir"))
                break

    @staticmethod
    def _prepare_parallel(todo: list, nw: int, log=None) -> None:
        import multiprocessing as mp
        import sys
        import time as _time
        from concurrent.futures import ProcessPoolExecutor, as_completed
        t0 = _time.time()
        # the workers need rka_surrogate.data only: hide the main module from "spawn" (it would re-import it as
        # __mp_main__: a script without a __main__ guard would start the training again, stdin / notebooks fail)
        main = sys.modules.get("__main__")
        hidden = {k: main.__dict__.pop(k) for k in ("__file__",) if main is not None and k in main.__dict__}
        spec = getattr(main, "__spec__", None)
        if main is not None:
            main.__spec__ = None
        # one thread per process (nw processes already use the cores); "spawn": a clean interpreter, no forked
        # OpenMP / BLAS / CUDA state of the training process
        pin = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        old = {k: os.environ.get(k) for k in pin}
        os.environ.update(pin)
        try:
            with ProcessPoolExecutor(nw, mp_context=mp.get_context("spawn")) as ex:
                futs = [ex.submit(_prepare_to_disk, t) for t in todo]
                for i, fu in enumerate(as_completed(futs), 1):
                    fu.result()
                    if log and (i == len(futs) or i % max(1, len(futs) // 20) == 0):
                        log(f"features {i}/{len(futs)} designs ({nw} processes, {_time.time() - t0:.0f} s)")
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            if main is not None:
                main.__dict__.update(hidden)
                main.__spec__ = spec

    def __len__(self) -> int:
        return len(self.items)

    def __getstate__(self):
        s = self.__dict__.copy()
        s["_h5"] = {}
        return s

    # ------------------------------------------------------------------ cost accounting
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
    def _abupt_rngs(self, des: dict, f: int):
        """(anchor rng, geometry rng): self.rng (fresh draws every call) in train mode, else the eval-seeded ones."""
        if self.mode == "train" and not self.deterministic:
            return self.rng, self.rng
        return abupt_eval_rngs(int(self.cfg.get("eval_seed") or 0), des["id"], f)

    def _worker_rng(self) -> None:
        """abupt train mode in a DataLoader worker: every worker holds a copy of self.rng in the same state, so all
        workers would draw the same anchor sets. Reseed once per worker from torch's per-worker seed (distinct per
        worker, reproducible under a seeded main process)."""
        wi = torch.utils.data.get_worker_info()
        if wi is not None and self._rng_worker != (wi.id, wi.seed):
            self.rng = np.random.default_rng([self._seed & 0xFFFFFFFF, int(wi.seed)])
            self._rng_worker = (wi.id, wi.seed)

    def __getitem__(self, i: int) -> dict:
        d, f = self.items[i]
        des, dc = self.designs[d], self.cache(d)
        if self.abupt and self.mode == "train" and not self.deterministic:
            self._worker_rng()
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
        if self.mode == "train":
            # current-labelled excitations first (also those without a field label: datagen subset --field), then
            # field-labelled ones; exc_mask marks the field labels (sigma / F losses), coef_mask the currents
            have = np.asarray(des["coef_idx"], dtype=np.int64)[des["coef_have"][f]] if (self.with_coeff and not mirrored) else np.zeros(0, np.int64)
            if have.size:
                have = self.rng.permutation(have)[: int(self.cfg["max_coef_exc"])]
            rest = np.setdiff1d(valid, have)
            K = min(int(self.cfg["n_exc_per_item"]), valid.size + np.setdiff1d(have, valid).size)
            sel = np.concatenate([have, self.rng.permutation(rest)[: max(0, K - have.size)]]).astype(np.int64)
            coef_src, coef_pos = have, np.arange(have.size)
            emask = np.isin(sel, valid)
        elif self._eval_k is not None:
            fill = np.flatnonzero(~des["mask"][f])[: self._eval_k - valid.size]
            sel = np.sort(np.concatenate([valid, fill]))
            emask = des["mask"][f][sel]
        else:
            sel = np.arange(E)
            emask = des["mask"][f].copy()
        out = dict(
            design=d, freq_idx=f, verts=dc.vertices, tris=dc.triangles, L=dc.L, center=dc.center, freq_hz=float(des["freqs"][f]),
            tok_feat=dc.tok_feat, tok_x=dc.tok_x, tok_n=dc.tok_n, tok_w=dc.tok_w, tok_spacing=dc.tok_spacing,
            edge_index=dc.edge_index, interp_idx=dc.interp_idx, interp_w=dc.interp_w,
            exc_theta=theta[sel].astype(np.float32), exc_phi=phi[sel].astype(np.float32), exc_pol=pol[sel].astype(np.int64),
            exc_mask=emask, exc_id=sel, sigma=sigma[sel].astype(np.float32), F_re=F[sel].real.astype(np.float32),
            F_im=F[sel].imag.astype(np.float32), **{f"rwg_{k}": dc.rwg[k] for k in RWG_KEYS})
        out["tok_rwg"] = np.asarray(dc.tok_ids, dtype=np.int64)
        n = dc.rwg["tri_plus"].size
        q_idx = a_idx = None
        if self.abupt:
            # AB-UPT: anchors (+ queries in train mode) and the geometry branch's points / supernodes / radius graph;
            # the full per-RWG features always ship (full decoding, far field)
            if dc.rwg_feat is None:
                raise ValueError("data.abupt needs the per-RWG features in the design cache (data.fine_features=true)")
            ra, rg = self._abupt_rngs(des, f)
            c = self.cfg
            s = abupt_sample(dc.rwg_feat, ra, rg, n_anchor=c["n_anchor"],
                             n_query=int(c.get("n_query") or 0) if (self.mode == "train" and not self.deterministic) else 0,
                             geo_points=c["geo_points"], geo_supernodes=c["geo_supernodes"],
                             geo_radius=c["geo_radius"], geo_max_degree=c["geo_max_degree"])
            a_idx, q_idx = s["a_idx"], s.get("q_idx")
            out.update(rwg_feat=dc.rwg_feat, **{k: s[k] for k in ("a_idx", "geo_idx", "sn_idx", "sn_nbr", "sn_nbr_mask")})
            if q_idx is not None:
                out["q_idx"] = q_idx
        elif self.mode == "train" and self.cfg.get("query") and int(self.cfg.get("n_query") or 0) > 0:
            # AB-UPT style training: Q random RWGs as decoder queries (resampled every call); their static features
            # replace the full rwg_feat (bandwidth), their labels replace the full coefficient rows
            if dc.rwg_feat is None:
                raise ValueError("data.query needs the per-RWG features in the design cache (data.fine_features=true)")
            q = min(int(self.cfg["n_query"]), n)
            q_idx = np.sort(self.rng.choice(n, size=q, replace=False)).astype(np.int64)
            out.update(q_idx=q_idx, q_feat=np.ascontiguousarray(dc.rwg_feat[q_idx], dtype=np.float32))
        elif dc.rwg_feat is not None:
            out["rwg_feat"] = dc.rwg_feat
        if dc.anchor_idx is not None:
            out.update(anchor_idx=dc.anchor_idx, anchor_valid=dc.anchor_valid, anchor_mass=dc.anchor_mass)
        if self.with_coeff and self.mode == "train":
            # abupt training: labels at the anchors / queries only (half-precision files are converted after the cut)
            cut = a_idx is not None and not self.deterministic
            pick = None if not cut else (a_idx if q_idx is None else np.concatenate([a_idx, q_idx]))
            cre = np.zeros((coef_pos.size, n if pick is None else pick.size), np.float32)
            cim = np.zeros_like(cre)
            if coef_src.size:
                g = self._file(des["path"])["designs"][des["id"]]
                slots = np.searchsorted(des["coef_idx"], coef_src) if np.all(np.diff(des["coef_idx"]) > 0) else \
                    np.array([int(np.flatnonzero(des["coef_idx"] == e)[0]) for e in coef_src])
                for j, s in enumerate(slots):
                    re, im = g["coeff_re"][f, int(s)], g["coeff_im"][f, int(s)]
                    cre[j], cim[j] = (re, im) if pick is None else (re[pick], im[pick])
            # a current row is a label only if it is finite and non-zero: an unfinished or failed solve (e.g. a
            # frequency-level resume of datagen) can leave NaN or all-zero rows, which would turn the coef loss into
            # NaN or |pred|^2/eps. Such rows are masked out and zeroed (NaN * 0 would still be NaN in the masked mean).
            ok = np.isfinite(cre).all(1) & np.isfinite(cim).all(1)
            cre[~ok] = 0.0
            cim[~ok] = 0.0
            ok &= (np.square(cre, dtype=np.float64).sum(1) + np.square(cim, dtype=np.float64).sum(1)) > 0.0
            if cut:
                A = a_idx.size
                out.update(a_coef_re=cre[:, :A], a_coef_im=cim[:, :A])
                if q_idx is not None:
                    out.update(q_coef_re=cre[:, A:], q_coef_im=cim[:, A:])
            elif q_idx is None or a_idx is not None:   # full rows (also the deterministic abupt coef-val set)
                out.update(coef_re=cre, coef_im=cim)
            else:           # labels at the queries and at the token RWGs only
                tok = out["tok_rwg"]
                out.update(q_coef_re=np.ascontiguousarray(cre[:, q_idx]), q_coef_im=np.ascontiguousarray(cim[:, q_idx]),
                           tok_coef_re=np.ascontiguousarray(cre[:, tok]), tok_coef_im=np.ascontiguousarray(cim[:, tok]))
            out["coef_mask"] = ok
        if self.cfg.get("compact") and self.mode == "train" and not self.deterministic:
            if self.abupt:
                out = compact_item(out)
            elif q_idx is not None:
                # the model normalises the query areas by the mean over the whole surface
                mean = float(np.square(dc.rwg_feat[:, _SUPPORT], dtype=np.float64).mean())
                out = dict(compact_item(out, ("q_idx", "tok_rwg")), mean_support=mean)
        return out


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
    if all("tok_rwg" in it for it in items):       # hand-built items (export_guess, demo, ...) may not have it
        b["tok_rwg"] = pad("r", (T,), np.int64)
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
        if "tok_rwg" in b:
            b["tok_rwg"][i, :t] = it["tok_rwg"]
        b["interp_idx"][i, :n], b["interp_w"][i, :n] = it["interp_idx"], it["interp_w"]
        if "rwg_feat" in b:
            b["rwg_feat"][i, :n] = it["rwg_feat"]
        for k in ("exc_theta", "exc_phi", "exc_pol", "exc_mask", "exc_id", "sigma", "F_re", "F_im"):
            b[k][i, :kx] = it[k]
        if kx < K:      # padded excitations: copy a valid direction so the physics stays finite
            b["exc_theta"][i, kx:], b["exc_phi"][i, kx:] = it["exc_theta"][0], it["exc_phi"][0]
        edges.append(it["edge_index"].astype(np.int64) + i * T)
        scal["L"][i], scal["tok_spacing"][i], freq[i], center[i] = it["L"], it["tok_spacing"], it["freq_hz"], it["center"]
    if all("anchor_idx" in it for it in items) and len({it["anchor_idx"].shape[0] for it in items}) == 1:
        b["anchor_idx"] = np.stack([it["anchor_idx"] for it in items]).astype(np.int64)
        b["anchor_valid"] = np.stack([it["anchor_valid"] for it in items]).astype(bool)
        b["anchor_mass"] = np.stack([it["anchor_mass"] for it in items]).astype(np.float32)
    batch = {k: torch.from_numpy(v) for k, v in b.items()}
    if "mean_support" in items[0]:      # compact query items: tokens and queries only, no far field
        batch["mean_support"] = torch.tensor([it["mean_support"] for it in items], dtype=torch.float32)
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
            # the item's finite / non-zero row mask (hand-built items without one: every row is a label)
            cre[i, :kc, :n], cim[i, :kc, :n], cm[i, :kc] = it["coef_re"], it["coef_im"], it.get("coef_mask", True)
        batch.update(coef_re=torch.from_numpy(cre), coef_im=torch.from_numpy(cim), coef_mask=torch.from_numpy(cm))
    if "a_idx" in items[0]:
        batch.update(_collate_abupt(items))
    elif "q_idx" in items[0]:
        Q = max(it["q_idx"].shape[0] for it in items)
        qi = np.zeros((B, Q), np.int64)
        qm = np.zeros((B, Q), bool)
        qf = np.zeros((B, Q, items[0]["q_feat"].shape[1]), np.float32)
        for i, it in enumerate(items):
            q = it["q_idx"].shape[0]
            qi[i, :q], qm[i, :q], qf[i, :q] = it["q_idx"], True, it["q_feat"]
        batch.update(q_idx=torch.from_numpy(qi), q_mask=torch.from_numpy(qm), q_feat=torch.from_numpy(qf))
        if "q_coef_re" in items[0]:
            Kc = max(it["q_coef_re"].shape[0] for it in items)
            arr = {k: np.zeros((B, Kc, Q if k.startswith("q_") else T), np.float32)
                   for k in ("q_coef_re", "q_coef_im", "tok_coef_re", "tok_coef_im")}
            cm = np.zeros((B, Kc), bool)
            for i, it in enumerate(items):
                for k, a in arr.items():
                    kc, m = it[k].shape
                    a[i, :kc, :m] = it[k]
                cm[i, :it["coef_mask"].shape[0]] = it["coef_mask"]
            batch.update({k: torch.from_numpy(a) for k, a in arr.items()})
            batch["coef_mask"] = torch.from_numpy(cm)
    return batch


def _collate_abupt(items: list[dict]) -> dict:
    """AB-UPT index sets and labels of a batch, padded with index 0 and mask False: a_idx / a_mask (B, A), q_idx /
    q_mask (B, Q) (if any item has queries), geo_idx / geo_mask (B, G), sn_idx / sn_mask (B, S), sn_nbr / sn_nbr_mask
    (B, S, K) and the labels a_coef_* (B, Kc, A), q_coef_* (B, Kc, Q) with coef_mask (B, Kc)."""
    B = len(items)
    out: dict[str, torch.Tensor] = {}

    def idx(key, mkey):
        m = max(it[key].shape[0] if key in it else 0 for it in items)
        a, msk = np.zeros((B, m), np.int64), np.zeros((B, m), bool)
        for i, it in enumerate(items):
            if key in it:
                k = it[key].shape[0]
                a[i, :k], msk[i, :k] = it[key], True
        out[key], out[mkey] = torch.from_numpy(a), torch.from_numpy(msk)
        return m

    A = idx("a_idx", "a_mask")
    Q = idx("q_idx", "q_mask") if any("q_idx" in it for it in items) else None
    idx("geo_idx", "geo_mask")
    idx("sn_idx", "sn_mask")
    S = out["sn_idx"].shape[1]
    K = max(it["sn_nbr"].shape[1] for it in items)
    nb, nm = np.zeros((B, S, K), np.int64), np.zeros((B, S, K), bool)
    for i, it in enumerate(items):
        s, k = it["sn_nbr"].shape
        nb[i, :s, :k], nm[i, :s, :k] = it["sn_nbr"], it["sn_nbr_mask"]
    out.update(sn_nbr=torch.from_numpy(nb), sn_nbr_mask=torch.from_numpy(nm))
    if "a_coef_re" in items[0]:
        Kc = max(it["a_coef_re"].shape[0] for it in items)
        keys = [("a_coef_re", A), ("a_coef_im", A)] + ([("q_coef_re", Q), ("q_coef_im", Q)] if Q is not None else [])
        arr = {k: np.zeros((B, Kc, w), np.float32) for k, w in keys}
        cm = np.zeros((B, Kc), bool)
        for i, it in enumerate(items):
            for k, a in arr.items():
                if k in it:
                    kc, m = it[k].shape
                    a[i, :kc, :m] = it[k]
            cm[i, :it["coef_mask"].shape[0]] = it["coef_mask"]
        out.update({k: torch.from_numpy(a) for k, a in arr.items()})
        out["coef_mask"] = torch.from_numpy(cm)
    return out


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
