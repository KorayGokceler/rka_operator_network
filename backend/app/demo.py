"""Live design demo: morph the aircraft family of a dataset shard and predict its surface current with a surrogate.

A *family* is the set of shard files (format ``rka-surrogate``) that share the family attribute, the profile and the
fixed topology (triangles + RWG numbering). Every design of a family is ``AircraftMorph(v0, tri).deform(params)``
(``ShipMorph`` for the generic frigate family, chosen by the shard's parameter names) of
one base mesh ``v0``. The shards store the topology and the morphed vertices of each design but not ``v0``, so the
base mesh is recovered once from the design closest to the baseline by inverting the morph (fixed point iteration
``v0 <- v_d - u(v0; p_d)``; the landmarks are found from ``v0`` itself), checked against other designs and cached in
``<data_dir>/demo_cache``. A shard that carries ``topology/vertices`` (or ``topology/base_vertices``) is used as is.

The surrogate (``surrogate/rka_surrogate``) predicts per (geometry, frequency) a trunk embedding (``encode``) and per
excitation the token currents -> RWG coefficients -> exact far field. For the demo

* the static per-design features are rebuilt for every morph, but the token selection, the token -> RWG neighbour
  lists and the anchor set are taken from the base mesh (the morph is smooth and keeps the topology, so these stay
  valid; a farthest point selection on a 66k-RWG mesh would cost seconds),
* the trunk embedding of the last (geometry, frequency) is memoised, so moving only the incidence angle or the
  polarisation re-runs the excitation head alone,
* one forward pass gives the coefficients of the selected excitation (put first) and the far field of the whole
  monostatic azimuth cut of the shard.

model.arch = "abupt" (AbuptOperator, docs/SURROGATE_RESEARCH.md 4f): the item carries seeded uniform anchors and the
geometry-branch inputs (``abupt_item_keys``: the same RWG indices for every morph of a family, the radius graph rebuilt
on the morphed midpoints), and per (design, params, frequency) the results of ``model.encode`` (geometry + anchor
branch) and ``model.decode_queries`` (all N RWGs as queries) are memoised across the excitation chunks and requests.

Everything heavy (families, base meshes, loaded models, design caches) lives in process memory.
"""
from __future__ import annotations

import fnmatch
import glob
import hashlib
import json
import logging
import os
import sys
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

import h5py
import numpy as np

from .datasets import RWG_KEYS, triangle_currents

log = logging.getLogger("rka.demo")

C0 = 299792458.0
MAGIC = b"RKAD"


def _s(v: Any) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


EXC_CHUNK_CPU = 16   # excitations per forward pass on the CPU (cancellation granularity of a σ cut)


class Cancelled(Exception):
    """The client went away (a newer slider position superseded the request)."""


class DemoError(RuntimeError):
    """A user-facing problem (Turkish message) -> HTTP 4xx."""

    def __init__(self, msg: str, status: int = 422):
        super().__init__(msg)
        self.status = status


# ----------------------------------------------------------------------------------------------- binary payloads
def pack(meta: dict[str, Any], arrays: Sequence[tuple[str, np.ndarray]]) -> bytes:
    """``RKAD`` | u32 json length | json | pad to 4 | arrays (each 4-byte aligned).

    ``meta["arrays"]`` lists ``{name, dtype ("f32" | "f16"), offset, count}``; offsets count from the buffer start."""
    descs, blobs = [], []
    for name, a in arrays:
        a = np.ascontiguousarray(a)
        dt = {np.dtype("float32"): "f32", np.dtype("float16"): "f16"}[a.dtype]
        b = a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
        descs.append({"name": name, "dtype": dt, "count": int(a.size), "nbytes": len(b)})
        blobs.append(b + b"\0" * (-len(b) % 4))
    # offsets depend on the json length, which depends on the offsets: fix the json length by padding generously
    meta = dict(meta, arrays=[dict(d, offset=0) for d in descs])
    js = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode()
    head = 8 + len(js) + 64 + 16 * len(descs)
    head += -head % 4
    off = head
    for d, b in zip(meta["arrays"], blobs):
        d["offset"] = off
        off += len(b)
    js = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode()
    assert 8 + len(js) <= head, "header estimate too small"
    js = js + b" " * (head - 8 - len(js))
    return MAGIC + np.uint32(len(js)).astype("<u4").tobytes() + js + b"".join(blobs)


def unpack(buf: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Inverse of ``pack`` (tests)."""
    assert buf[:4] == MAGIC
    n = int(np.frombuffer(buf[4:8], "<u4")[0])
    meta = json.loads(buf[8:8 + n])
    out = {}
    for d in meta["arrays"]:
        dt = {"f32": "<f4", "f16": "<f2"}[d["dtype"]]
        out[d["name"]] = np.frombuffer(buf, dt, count=d["count"], offset=d["offset"])
    return meta, out


def finite_list(a: np.ndarray, digits: int = 3) -> list[Optional[float]]:
    a = np.asarray(a, np.float64)
    return [None if not np.isfinite(x) else round(float(x), digits) for x in a]


def dbsm(sigma: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(np.maximum(np.asarray(sigma, np.float64), 1e-30))


def current_magnitude(coef: np.ndarray, v: np.ndarray, t: np.ndarray, rwg: dict[str, np.ndarray]) -> np.ndarray:
    J = triangle_currents(np.asarray(coef, np.complex128), np.asarray(v, np.float64), t, rwg)
    return np.sqrt((np.abs(J) ** 2).sum(1))


def current_difference(coef: np.ndarray, v: np.ndarray, ref_coef: np.ndarray, ref_v: np.ndarray, t: np.ndarray,
                       rwg: dict[str, np.ndarray]) -> tuple[np.ndarray, float, float]:
    """Model vs solver current of one excitation, each on its own vertices (same topology): |J_model - J_ref| per
    triangle (A/m), the surface relative L2 error sqrt(∫|ΔJ|² / ∫|J_ref|²) (area weighted, on the reference mesh) and
    the relative L2 error of the RWG coefficient vectors (the training metric coef_rel)."""
    cp, cr = np.asarray(coef, np.complex128), np.asarray(ref_coef, np.complex128)
    d = triangle_currents(cp, np.asarray(v, np.float64), t, rwg) - triangle_currents(cr, np.asarray(ref_v, np.float64), t, rwg)
    jr = triangle_currents(cr, np.asarray(ref_v, np.float64), t, rwg)
    dm2, jr2 = (np.abs(d) ** 2).sum(1), (np.abs(jr) ** 2).sum(1)
    rv = np.asarray(ref_v, np.float64)[t]
    area = 0.5 * np.linalg.norm(np.cross(rv[:, 1] - rv[:, 0], rv[:, 2] - rv[:, 0]), axis=1)
    den = float((area * jr2).sum())
    rel = float(np.sqrt((area * dm2).sum() / den)) if den > 0 else float("nan")
    cn = float(np.linalg.norm(cr))
    crel = float(np.linalg.norm(cp - cr) / cn) if cn > 0 else float("nan")
    return np.sqrt(dm2), rel, crel


def compact_current(mag: np.ndarray) -> tuple[np.ndarray, float, float]:
    """|J| per triangle -> (float16 of |J| / max, max, min)."""
    mag = np.nan_to_num(np.asarray(mag, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mx = float(mag.max()) if mag.size else 0.0
    mn = float(mag.min()) if mag.size else 0.0
    return (mag / (mx if mx > 0 else 1.0)).astype(np.float16), mx, mn


# ----------------------------------------------------------------------------------------------- families
@dataclass
class ShardMeta:
    path: str
    family: str
    profile: str
    param_names: list[str]
    lo: np.ndarray
    hi: np.ndarray
    freqs: np.ndarray
    theta: np.ndarray
    phi: np.ndarray
    pols: list[str]
    n_rwg: int
    n_tri: int
    has_base: bool


def read_shard_meta(path: str) -> Optional[ShardMeta]:
    with h5py.File(path, "r") as f:
        a = f.attrs
        if _s(a.get("format", "")) != "rka-surrogate" or "designs" not in f or "topology" not in f:
            return None
        topo = f["topology"]
        if "triangles" not in topo or "rwg" not in topo:
            return None
        names = [_s(x) for x in np.asarray(a.get("param_names", []))]
        return ShardMeta(
            path=path, family=_s(a.get("family", "")), profile=_s(a.get("profile_name", "")), param_names=names,
            lo=np.asarray(a.get("param_lo", np.zeros(len(names))), np.float64),
            hi=np.asarray(a.get("param_hi", np.zeros(len(names))), np.float64),
            freqs=np.asarray(a["frequencies_hz"], np.float64), theta=np.asarray(a["theta_deg"], np.float64),
            phi=np.asarray(a["phi_deg"], np.float64), pols=[_s(p) for p in np.asarray(a["polarizations"])],
            n_rwg=int(topo["rwg"]["tri_plus"].shape[0]), n_tri=int(topo["triangles"].shape[0]),
            has_base=("vertices" in topo or "base_vertices" in topo))


@dataclass
class Family:
    id: str
    name: str
    family: str
    profile: str
    files: list[str]
    meta: ShardMeta
    designs: list[dict[str, Any]] = field(default_factory=list)   # {id, file, split, params (list)}
    # loaded lazily (Family.load)
    tri: Optional[np.ndarray] = None
    rwg: Optional[dict[str, np.ndarray]] = None
    v0: Optional[np.ndarray] = None
    morph: Any = None
    base_info: dict[str, Any] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def loaded(self) -> bool:
        return self.morph is not None

    def specs(self) -> list[dict[str, Any]]:
        from rka_py.geometry.morph import PARAMS
        from rka_py.geometry.ship import SHIP_PARAMS
        by = {p.name: p for p in (*PARAMS, *SHIP_PARAMS)}
        out = []
        for i, n in enumerate(self.meta.param_names):
            p = by.get(n)
            lo, hi = float(self.meta.lo[i]), float(self.meta.hi[i])
            out.append({"name": n, "lo": lo, "hi": hi, "default": float(min(max(0.0, lo), hi)),
                        "unit": p.unit if p else "", "description": p.description if p else ""})
        return out

    def clamp(self, params: dict[str, float]) -> np.ndarray:
        unknown = sorted(set(params) - set(self.meta.param_names))
        if unknown:
            raise DemoError(f"bilinmeyen parametre: {', '.join(unknown)}")
        vec = np.array([float(params.get(n, 0.0)) for n in self.meta.param_names])
        if not np.all(np.isfinite(vec)):
            raise DemoError("parametreler sonlu sayılar olmalı")
        return np.clip(vec, self.meta.lo, self.meta.hi)

    def nearest(self, vec: np.ndarray) -> Optional[dict[str, Any]]:
        if not self.designs:
            return None
        P = np.array([d["params"] for d in self.designs], np.float64)
        span = np.where(self.meta.hi > self.meta.lo, self.meta.hi - self.meta.lo, 1.0)
        d = np.sqrt((((P - vec) / span) ** 2).sum(1))
        i = int(np.argmin(d))
        return dict(self.designs[i], distance=float(d[i]))


def family_key(m: ShardMeta) -> str:
    return hashlib.sha1(json.dumps([m.family, m.profile, m.n_rwg, m.n_tri, m.param_names]).encode()).hexdigest()[:12]


def morphable(m: ShardMeta) -> bool:
    """The sliders need one mesh that a morph moves; families meshed anew for every design (uav) have none."""
    from rka_py.geometry.families import kind_of_params
    return kind_of_params(m.param_names) not in (None, "uav")


def _base_cache_path(cache_dir: Optional[Path], fam: Family) -> Optional[Path]:
    if cache_dir is None:
        return None
    src = fam.files[0]
    try:
        st = os.stat(src)
    except OSError:
        return None
    key = hashlib.sha1(json.dumps([str(Path(src).resolve()), st.st_size, round(st.st_mtime, 3)]).encode()).hexdigest()[:20]
    return cache_dir / f"base_v2_{fam.id}_{key}.npz"


def _invert(tri: np.ndarray, p: np.ndarray, vd: np.ndarray, iters: int = 40, tol: float = 1e-12,
            names: Optional[list[str]] = None) -> tuple[np.ndarray, int]:
    from rka_py.geometry.families import morph_for_params
    from rka_py.geometry.morph import PARAM_NAMES
    names = list(names or PARAM_NAMES)
    vd = np.asarray(vd, np.float64)
    v0 = vd.copy()
    it = 0
    for it in range(1, iters + 1):
        new = vd - morph_for_params(names, v0, tri).displacement(p)
        step = float(np.abs(new - v0).max())
        v0 = new
        if step < tol:
            break
    return v0, it


def recover_base(tri: np.ndarray, designs: list[tuple[np.ndarray, np.ndarray]], n_candidates: int = 6,
                 names: Optional[list[str]] = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Base vertices v0 with AircraftMorph(v0).deform(p_d) == v_d for every design [(params, vertices)], ordered
    closest to the baseline first. The landmark detection is not continuous in the geometry, so the inversion of one
    design can settle on a slightly different region split; the first ``n_candidates`` designs are inverted and the
    base that reproduces ALL given designs best is kept. Returns (v0, info)."""
    from rka_py.geometry.families import morph_for_params
    from rka_py.geometry.morph import PARAM_NAMES
    names = list(names or PARAM_NAMES)
    size = float(np.linalg.norm(designs[0][1].max(0) - designs[0][1].min(0)))
    best: Optional[tuple[float, np.ndarray, int, int]] = None
    for ci in range(min(n_candidates, len(designs))):
        v0, it = _invert(tri, *designs[ci], names=names)
        m = morph_for_params(names, v0, tri)
        err = max(float(np.abs(m.deform(p) - np.asarray(v, np.float64)).max()) for p, v in designs)
        if best is None or err < best[0]:
            best = (err, v0, it, ci)
        if err < 1e-7 * size:
            break
    assert best is not None
    err, v0, it, ci = best
    return v0, {"method": "inverted", "iterations": it, "candidate": ci, "check_designs": len(designs),
                "max_error_m": err, "rel_error": err / max(size, 1e-30)}


def load_family(fam: Family, cache_dir: Optional[Path]) -> Family:
    """Topology, base mesh and morph object of the family (once)."""
    from rka_py.geometry.families import morph_for_params
    with fam.lock:
        if fam.loaded:
            return fam
        t0 = time.perf_counter()
        src = fam.files[0]
        with h5py.File(src, "r") as f:
            topo = f["topology"]
            tri = np.asarray(topo["triangles"], np.int64)
            rwg = {k: np.asarray(topo["rwg"][k], np.int64) for k in RWG_KEYS}
            base = None
            for k in ("base_vertices", "vertices"):
                if k in topo:
                    base = np.asarray(topo[k], np.float64)
                    fam.base_info = {"method": f"topology/{k}"}
                    break
        cp = _base_cache_path(cache_dir, fam)
        if base is None and cp is not None and cp.is_file():
            try:
                with np.load(cp, allow_pickle=False) as z:
                    if z["v"].shape[0] and z["n_tri"] == tri.shape[0]:
                        base = np.asarray(z["v"], np.float64)
                        fam.base_info = json.loads(str(z["info"]))
                        fam.base_info["cached"] = True
            except (OSError, ValueError, KeyError):
                base = None
        if base is None:
            if not fam.designs:
                raise DemoError("ailede tasarım yok: taban ağ bulunamadı")
            P = np.array([d["params"] for d in fam.designs], np.float64)
            span = np.where(fam.meta.hi > fam.meta.lo, fam.meta.hi - fam.meta.lo, 1.0)
            order = np.argsort(np.abs(P / span).max(1))
            rng = np.random.default_rng(0)
            chosen = list(order[:6]) + list(rng.permutation(order[6:])[:6])
            pairs = []
            for i in chosen:
                d = fam.designs[i]
                with h5py.File(d["file"], "r") as f:
                    pairs.append((np.asarray(d["params"], np.float64), np.asarray(f["designs"][d["id"]]["vertices"], np.float64)))
            base, info = recover_base(tri, pairs, names=list(fam.meta.param_names))
            info["from_design"] = fam.designs[chosen[info["candidate"]]]["id"]
            fam.base_info = info
            size = float(np.linalg.norm(base.max(0) - base.min(0)))
            if info["max_error_m"] > 1e-4 * size:
                log.warning("demo: taban ağ kurtarma hatası yüksek (%s): %.3g m", fam.name, info["max_error_m"])
            if cp is not None:
                try:
                    cp.parent.mkdir(parents=True, exist_ok=True)
                    tmp = cp.with_name(cp.stem + f".{os.getpid()}.tmp.npz")
                    np.savez(tmp, v=base, n_tri=np.int64(tri.shape[0]), info=json.dumps(info))
                    os.replace(tmp, cp)
                except OSError as exc:
                    log.warning("demo: taban ağ önbelleğe yazılamadı: %s", exc)
        fam.tri, fam.rwg, fam.v0 = tri, rwg, base
        fam.morph = morph_for_params(list(fam.meta.param_names), base, tri)
        fam.base_info["load_seconds"] = round(time.perf_counter() - t0, 3)
        log.info("demo: aile %s yüklendi (%d üçgen, taban: %s)", fam.name, tri.shape[0], fam.base_info.get("method"))
        return fam


# ----------------------------------------------------------------------------------------------- models
def _surrogate_path() -> None:
    repo = Path(__file__).resolve().parents[2]
    if str(repo / "surrogate") not in sys.path:
        sys.path.append(str(repo / "surrogate"))


def read_run_config(run: str) -> dict[str, Any]:
    try:
        return json.loads((Path(run) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def best_val_loss(run: str) -> Optional[float]:
    """val_loss of the run's best checkpoint (``best-epoch=NN-val_loss=X.ckpt``), None if there is none."""
    vals = []
    for p in glob.glob(os.path.join(run, "best-*.ckpt")):
        try:
            vals.append(float(p.rsplit("=", 1)[1][:-5]))
        except (IndexError, ValueError):
            continue
    return min(vals) if vals else None


def model_match(cfg: dict[str, Any], fam: Family, fam_keys_of_file: dict[str, str],
                run_dir: Optional[str] = None) -> Optional[str]:
    """How a run relates to a family: "exact" (trained on one of its files), "family" (trained on shards of the same
    family/profile/topology), "pattern" (the training glob names files like the family's), else None.

    ``<run>/dataset.json`` ({"family_keys": [...]}, written when the UI starts a training) decides first: the training
    shards may have been a local copy that no longer exists (a Colab runtime restart)."""
    if run_dir:
        try:
            keys = json.loads((Path(run_dir) / "dataset.json").read_text(encoding="utf-8")).get("family_keys") or []
            if fam.id in keys:
                return "family"
        except (OSError, ValueError, AttributeError):
            pass
    spec = (cfg.get("data") or {}).get("shards")
    if not spec:
        return None
    specs = [spec] if isinstance(spec, str) else [str(s) for s in spec]
    files = {str(Path(f).resolve()) for f in fam.files}
    hit_family = False
    for s in specs:
        for p in glob.glob(s):
            rp = str(Path(p).resolve())
            if rp in files:
                return "exact"
            k = fam_keys_of_file.get(rp)
            if k is None and p.endswith(".h5"):
                try:
                    m = read_shard_meta(rp)
                    k = family_key(m) if m else ""
                except OSError:
                    k = ""
                fam_keys_of_file[rp] = k
            if k and k == fam.id:
                hit_family = True
    if hit_family:
        return "family"
    for s in specs:
        base = os.path.basename(s)
        if any(fnmatch.fnmatch(os.path.basename(f), base) for f in fam.files) and (
                fam.profile and fam.profile in s or fam.family and fam.family in s):
            return "pattern"
    return None


class DesignPlan:
    """Token selection, token -> RWG neighbours and anchors of a family's base mesh for one data config."""

    def __init__(self, fam: Family, dcfg: dict[str, Any], n_anchors: Optional[int]):
        from rka_surrogate.features import rwg_adjacency, rwg_features
        from rka_surrogate.interp import build_interpolation, select_tokens
        t0 = time.perf_counter()
        self.tri = fam.tri.astype(np.int32)
        self.rwg = {k: v.astype(np.int32) for k, v in fam.rwg.items()}
        self.sharp = float(dcfg.get("sharp_deg", 30.0))
        self.knn = int(dcfg.get("knn", 8))
        self.fine = bool(dcfg.get("fine_features"))     # rwg_feat of all RWGs (xattn / query: inference_data_cfg)
        _, g = rwg_features(fam.v0, self.tri, self.rwg, self.sharp)
        n = g["mid"].shape[0]
        budget = int(dcfg.get("token_budget") or n)
        self.ids = select_tokens(g["mid"], g["n_avg"], budget, dcfg.get("token_method", "auto"))
        self.idx, _, _, _ = build_interpolation(g["mid"], g["n_avg"], g["support"], self.ids, int(dcfg.get("interp_k", 4)))
        self.idx = self.idx.astype(np.int64)
        self.full = self.ids.size == n
        self.edge = rwg_adjacency(self.rwg, self.tri.shape[0]) if self.full else None
        self.anchor_idx = self.anchor_valid = None
        if n_anchors and int(n_anchors) < self.ids.size:
            from rka_surrogate.backbones import precompute_anchors
            dc = self.build(fam.v0)
            r = precompute_anchors(dc["tok_x"], dc["tok_w"], int(n_anchors))
            if r is not None:
                self.anchor_idx, self.anchor_valid = r[0], r[1]
        self.seconds = time.perf_counter() - t0

    def build(self, v: np.ndarray) -> dict[str, Any]:
        """Item arrays (data.RcsDataset.__getitem__ keys without the excitations) of morphed vertices v."""
        from rka_surrogate.features import knn_graph, rwg_features
        from rka_surrogate.interp import embed_points
        v = np.asarray(v, np.float64)
        feat, g = rwg_features(v, self.tri, self.rwg, self.sharp)
        ids, idx = self.ids, self.idx
        t = ids.size
        support = g["support"]
        spacing = float(np.sqrt(float(support.sum()) / max(t, 1)))
        pts = embed_points(g["mid"], g["n_avg"], spacing)
        d = np.linalg.norm(pts[:, None, :] - pts[ids][idx], axis=2)
        w = 1.0 / (d ** 2 + (1e-3 * spacing) ** 2)
        exact = d[:, 0] < 1e-12 * max(spacing, 1e-30)
        w[exact] = 0.0
        w[exact, 0] = 1.0
        w /= w.sum(axis=1, keepdims=True)
        mass = np.bincount(idx[:, 0], weights=support, minlength=t)
        edge = self.edge if self.full else knn_graph(embed_points(g["mid"][ids], g["n_avg"][ids], spacing), self.knn)
        L, center = float(g["L"]), g["center"]
        out = dict(verts=v.astype(np.float32), tris=self.tri, L=L, center=center.astype(np.float32),
                   tok_feat=feat[ids], tok_x=((g["mid"][ids] - center) / L).astype(np.float32),
                   tok_n=g["n_avg"][ids].astype(np.float32), tok_w=(mass / max(mass.sum(), 1e-30)).astype(np.float32),
                   tok_rwg=ids.astype(np.int64), tok_spacing=float(spacing / L), edge_index=edge,
                   interp_idx=idx.astype(np.int32), interp_w=w.astype(np.float32),
                   **{f"rwg_{k}": self.rwg[k] for k in RWG_KEYS})
        if self.fine:
            out["rwg_feat"] = feat
        if self.anchor_idx is not None:
            import torch
            from rka_surrogate.backbones import anchor_mass
            x = torch.as_tensor(out["tok_x"])[None]
            ww = torch.as_tensor(out["tok_w"])[None]
            ai = torch.as_tensor(self.anchor_idx)[None]
            av = torch.as_tensor(self.anchor_valid)[None]
            m = anchor_mass(x, ww, torch.ones_like(ww, dtype=torch.bool), ai, av)
            out.update(anchor_idx=self.anchor_idx, anchor_valid=self.anchor_valid, anchor_mass=m[0].numpy().astype(np.float32))
        return out


class _QuadMemo:
    """rka_surrogate.model.rwg_quadrature memoised on the identity of the batch tensors: the excitation chunks of one
    prediction share the geometry, its quadrature is computed once (installed only while a prediction runs)."""

    def __init__(self, fn: Callable[..., Any]):
        self.fn = fn
        self.key: Optional[tuple] = None
        self.val: Any = None

    def __call__(self, verts, tris, rwg, mask, *args, **kw):
        key = (verts, mask, tuple(tris.shape), args, tuple(sorted(kw.items())))   # tris / rwg: fresh .long() copies
        if self.key is not None and len(self.key) == len(key) and all(
                (a is b) if hasattr(a, "shape") else (a == b) for a, b in zip(self.key, key)):
            return self.val
        self.val = self.fn(verts, tris, rwg, mask, *args, **kw)
        self.key = key          # holds the tensors: their ids cannot be reused while memoised
        return self.val


class Predictor:
    """A loaded run (first ensemble member) on a device, with per-family plans and an encode memo."""

    def __init__(self, run: str, device: str):
        _surrogate_path()
        try:
            import torch
            from rka_surrogate.inference import inference_data_cfg, load_model, member_dirs
        except ImportError as exc:
            raise DemoError(f"surrogate paketi / PyTorch yüklü değil: {exc}") from exc
        if device.startswith("cuda") and not torch.cuda.is_available():
            log.warning("demo: CUDA yok, model CPU'da çalışacak")
            device = "cpu"
        self.device = device
        t0 = time.perf_counter()
        try:
            self.model, self.cfg = load_model(member_dirs(run)[0], device)
        except Exception as exc:  # noqa: BLE001
            raise DemoError(f"model yüklenemedi ({Path(run).name}): {exc}") from exc
        self.load_seconds = time.perf_counter() - t0
        self.run = run
        # decoder xattn / query: rwg_feat of all RWGs; no training queries (decoder=query decodes every RWG here and
        # takes the far field from those query currents when model.query_farfield)
        self.dcfg = inference_data_cfg(self.cfg)
        mc = self.cfg.get("model") or {}
        from rka_surrogate.inference import is_abupt
        self.abupt = is_abupt(mc)
        self.arch = "abupt" if self.abupt else "rcs"
        self.decoder = "abupt" if self.abupt else str(mc.get("decoder") or "interp")
        self.n_anchors = int(mc.get("n_anchors", 0)) if (mc.get("backbone") == "anchor" and not self.abupt) else None
        self.lock = threading.Lock()
        self.plans: dict[str, DesignPlan] = {}
        self._items: OrderedDict = OrderedDict()   # (family, params) -> item arrays
        self._h: Optional[tuple] = None  # (key, trunk embedding[, query decoding])
        self._siblings: Optional[list[Predictor]] = None    # the other members of the deep ensemble
        self._sigma_samples: OrderedDict = OrderedDict()    # confidence: cut key -> σ of every member / anchor draw

    def siblings(self) -> list["Predictor"]:
        if self._siblings is None:
            from rka_surrogate.confidence import run_members
            out = [Predictor(m, self.device) for m in run_members(self.run)[1:]]
            for p in out:
                if p.dcfg == self.dcfg and p.n_anchors == self.n_anchors:      # same features: built once
                    p.plans, p._items = self.plans, self._items
            self._siblings = out
        return self._siblings

    @contextmanager
    def sample(self, kind: str, j: int) -> Iterator[Callable[..., dict[str, Any]]]:
        """``predict`` of sample j of the spread: 0 = the shown prediction, j > 0 = ensemble member j or anchor draw j.
        The memoised encoding of the shown prediction survives; that of the sample is freed afterwards."""
        if j == 0:
            yield self.predict
        elif kind == "members":
            p = self.siblings()[j - 1]
            try:
                yield p.predict
            finally:
                p._h = None
        else:
            keep, self._h = self._h, None
            try:
                yield lambda *a, **kw: self.predict(*a, **kw, draw=j)
            finally:
                self._h = keep

    def plan(self, fam: Family) -> DesignPlan:
        p = self.plans.get(fam.id)
        if p is None:
            p = self.plans[fam.id] = DesignPlan(fam, self.dcfg, self.n_anchors)
        return p

    def clear_cache(self) -> None:
        """Forgets the cached features and the cached encode / query decoding: the next predict starts cold."""
        self._items.clear()
        self._h = None

    def item(self, fam: Family, vec: np.ndarray, v: np.ndarray) -> tuple[dict[str, Any], bool]:
        key = (fam.id, tuple(np.round(vec, 12)))
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key], True
        it = self.plan(fam).build(v)
        if self.abupt:
            it.update(abupt_item(it["rwg_feat"], self.dcfg, fam.id))
        self._items[key] = it
        while len(self._items) > 4:
            self._items.popitem(last=False)
        return it, False

    def predict(self, fam: Family, vec: np.ndarray, v: np.ndarray, freq_hz: float, exc: list[tuple[float, float, int]],
                timings: dict[str, Any], cancelled: Callable[[], bool] = lambda: False, draw: int = 0) -> dict[str, Any]:
        """exc: [(theta, phi, pol)] -- the first one gets its RWG coefficients. Returns {coef (N,), sigma (K,2)}.
        ``draw`` > 0: another anchor draw of an abupt model (spread of the prediction, see ``sample``).
        The excitations run in chunks; ``cancelled()`` is checked between them (raises Cancelled)."""
        import torch
        from rka_surrogate.data import collate, to_device
        t0 = time.perf_counter()
        it, hit = self.item(fam, vec, v)
        if draw:
            it = dict(it, **abupt_item(it["rwg_feat"], self.dcfg, fam.id, draw))
        t1 = time.perf_counter()
        timings["features_ms"] = (t1 - t0) * 1e3
        timings["features_cached"] = hit
        K = len(exc)
        timings["n_exc"] = K
        n = int(it["rwg_tri_plus"].size)
        item = dict(it, design=0, freq_idx=0, freq_hz=float(freq_hz),
                    exc_theta=np.array([e[0] for e in exc], np.float32), exc_phi=np.array([e[1] for e in exc], np.float32),
                    exc_pol=np.array([e[2] for e in exc], np.int64), exc_mask=np.ones(K, bool), exc_id=np.arange(K),
                    sigma=np.zeros((K, 2), np.float32), F_re=np.zeros((K, 2), np.float32), F_im=np.zeros((K, 2), np.float32),
                    coef_re=np.zeros((1, n), np.float32), coef_im=np.zeros((1, n), np.float32),
                    coef_mask=np.ones(1, bool))
        b = collate([item])
        if self.abupt:
            b = with_abupt_keys(b, item)
        gpu = self.device.startswith("cuda")
        # pure GPU time: CUDA events from the input upload to the last sigma read-back (no CPU feature building,
        # no lock wait, no response packing / network)
        ev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) if gpu else None
        if ev:
            ev[0].record()
        b = to_device(b, self.device)
        m = self.model
        hkey = (fam.id, tuple(np.round(vec, 12)), float(freq_hz))
        sync = (lambda: torch.cuda.synchronize()) if gpu else (lambda: None)
        chunk = K if gpu else EXC_CHUNK_CPU
        sigmas = []
        coef = None
        with torch.no_grad():
            t2 = time.perf_counter()
            if self.abupt:
                return _finish(ev, timings, t0, self._predict_abupt(m, b, hkey, K, chunk, timings, cancelled, sync, t2))
            query = m.cfg.get("decoder") == "query"
            if self._h is not None and self._h[0] == hkey:
                h = self._h[1]
                timings["encode_cached"] = True
            else:
                # query decoder: keep the per-block anchor states too (h, st); queries are decoded from them
                h = m.encode(b, keep_states=True) if query else m.encode(b)
                sync()
                self._h = (hkey, h)
                timings["encode_cached"] = False
            t3 = time.perf_counter()
            timings["encode_ms"] = (t3 - t2) * 1e3
            if query:
                # forward() re-uses the memoised trunk and the per-(design, frequency) query decoding
                m.encode = lambda _batch, keep_states=False: h if keep_states else h[0]
                orig_dq = m.decode_queries
                qmemo = self._h[2] if len(self._h) > 2 else None

                def _dq(batch, st):
                    nonlocal qmemo
                    if qmemo is None:
                        qmemo = orig_dq(batch, st)
                        self._h = (hkey, h, qmemo)
                    return qmemo
                m.decode_queries = _dq
            else:
                m.encode = lambda _batch: h          # forward() re-uses the memoised trunk embedding
            import rka_surrogate.model as model_mod
            orig_quad = model_mod.rwg_quadrature
            model_mod.rwg_quadrature = _QuadMemo(orig_quad)
            try:
                for s0 in range(0, K, chunk):
                    if s0 and cancelled():
                        raise Cancelled()
                    sl = slice(s0, min(K, s0 + chunk))
                    bc = dict(b)
                    for k in ("exc_theta", "exc_phi", "exc_pol", "exc_mask", "exc_id", "sigma", "F_re", "F_im"):
                        bc[k] = b[k][:, sl]
                    if s0:
                        for k in ("coef_re", "coef_im", "coef_mask"):
                            bc.pop(k, None)
                    o = m(bc, return_coefficients=(s0 == 0))
                    if s0 == 0:
                        coef = o["coeff"][0, 0].detach().cpu().numpy().astype(np.complex128)
                        sync()
                        timings["current_ms"] = (time.perf_counter() - t3) * 1e3
                    sigmas.append(o["sigma"][0].detach().float().cpu().numpy().astype(np.float64))
            finally:
                del m.encode
                if query:
                    del m.decode_queries
                model_mod.rwg_quadrature = orig_quad
            sync()
            timings["head_ms"] = (time.perf_counter() - t3) * 1e3
        return _finish(ev, timings, t0, {"coef": coef, "sigma": np.concatenate(sigmas, axis=0)})


    def _predict_abupt(self, m, b, hkey, K, chunk, timings, cancelled, sync, t2) -> dict[str, Any]:
        """AbuptOperator: forward() in its full mode per excitation chunk; model.encode (geometry + anchor branch) and
        model.decode_queries (all N RWGs) are memoised per (design, params, frequency) by patching the two methods
        while the chunks run (both depend on the geometry and the frequency only, never on the excitations)."""
        import rka_surrogate.model as model_mod
        from rka_surrogate.inference import model_forward
        if self._h is not None and self._h[0] == hkey:
            ctx = self._h[1]
            timings["encode_cached"] = True
        else:
            ctx = m.encode(b)
            sync()
            self._h = (hkey, ctx, None)
            timings["encode_cached"] = False
        t3 = time.perf_counter()
        timings["encode_ms"] = (t3 - t2) * 1e3
        orig_dq = m.decode_queries

        def _dq(batch, ctx_, idx=None):
            if idx is not None:                       # a subset of RWGs: not memoised
                return orig_dq(batch, ctx_, idx)
            if self._h[2] is None:
                self._h = (hkey, ctx, orig_dq(batch, ctx_))
            return self._h[2]

        m.encode = lambda _batch: ctx
        m.decode_queries = _dq
        orig_quad = model_mod.rwg_quadrature
        model_mod.rwg_quadrature = _QuadMemo(orig_quad)
        sigmas: list[np.ndarray] = []
        coef = None
        try:
            for s0 in range(0, K, chunk):
                if s0 and cancelled():
                    raise Cancelled()
                sl = slice(s0, min(K, s0 + chunk))
                bc = dict(b)
                for k in ("exc_theta", "exc_phi", "exc_pol", "exc_mask", "exc_id", "sigma", "F_re", "F_im"):
                    bc[k] = b[k][:, sl]
                if s0:
                    for k in ("coef_re", "coef_im", "coef_mask"):
                        bc.pop(k, None)
                o = model_forward(m, bc, return_coefficients=(s0 == 0))
                if s0 == 0:
                    coef = o["coeff"][0, 0].detach().cpu().numpy().astype(np.complex128)
                    sync()
                    timings["current_ms"] = (time.perf_counter() - t3) * 1e3
                sigmas.append(o["sigma"][0].detach().float().cpu().numpy().astype(np.float64))
        finally:
            del m.encode
            del m.decode_queries
            model_mod.rwg_quadrature = orig_quad
        sync()
        timings["head_ms"] = (time.perf_counter() - t3) * 1e3
        return {"coef": coef, "sigma": np.concatenate(sigmas, axis=0)}


def _finish(ev: Optional[tuple], timings: dict[str, Any], t0: float, out: dict[str, Any]) -> dict[str, Any]:
    """timings["gpu_ms"]: CUDA-event time between the two events of ``ev`` (absent on the CPU); timings["solve_ms"]:
    wall time since ``t0`` = feature building (CPU) -> σ of every excitation back on the host, i.e. the model's
    counterpart of a solver run (mesh in, far field out). No lock wait, |J| rendering data, packing or network."""
    if ev:
        ev[1].record()
        ev[1].synchronize()
        timings["gpu_ms"] = float(ev[0].elapsed_time(ev[1]))
    timings["solve_ms"] = (time.perf_counter() - t0) * 1e3
    return out


def abupt_item(rwg_feat: np.ndarray, dcfg: dict[str, Any], family_id: str, draw: int = 0) -> dict[str, np.ndarray]:
    """AB-UPT anchors / geometry points / supernode graph of a demo item, exactly as the eval-mode dataset builds them
    (rka_surrogate.inference.abupt_item_keys -> data.abupt_eval_rngs + data.abupt_sample when available): seeded by
    (data.eval_seed, "demo:<family>", 0), so every morph of a family keeps the same anchor RWGs while the radius graph
    follows the morphed midpoints."""
    from rka_surrogate.inference import abupt_item_keys
    return abupt_item_keys(rwg_feat, dcfg, f"demo:{family_id}", 0, draw)


def with_abupt_keys(batch: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    """The abupt keys of a one-item batch (collate pads them itself once the data package knows them)."""
    import torch
    from rka_surrogate.inference import ABUPT_KEYS
    for k in ABUPT_KEYS:
        if k not in batch:
            batch[k] = torch.from_numpy(np.ascontiguousarray(item[k]))[None]
    return batch


def design_split(design_id: str, split: str, val_fraction: float = 0.0) -> str:
    """The split a training run gives a design: rka_surrogate.data.design_split (a "train" design whose
    sha1(id) < val_fraction becomes "val"; same in every run / process). Kept here so that listing the validation
    designs needs neither the surrogate package nor PyTorch (the tests check that both rules agree)."""
    if split == "train" and val_fraction and float(val_fraction) > 0:
        h = int(hashlib.sha1(design_id.encode()).hexdigest()[:8], 16) / 2.0 ** 32
        if h < float(val_fraction):
            return "val"
    return split


def run_shard_files(cfg: dict[str, Any], fam: Family) -> list[str]:
    """The family's files (resolved) that the run's data.shards names; empty if none of them exists here (a copy
    of the shards on another machine / a Colab runtime that is gone)."""
    spec = (cfg.get("data") or {}).get("shards")
    if not spec:
        return []
    specs = [spec] if isinstance(spec, str) else [str(x) for x in spec]
    mine = {str(Path(f).resolve()) for f in fam.files}
    hits: list[str] = []
    for sp in specs:
        for p in sorted(glob.glob(sp)) or ([sp] if os.path.isfile(sp) else []):
            rp = str(Path(p).resolve())
            if rp in mine and rp not in hits:
                hits.append(rp)
    return hits


def val_examples(fam: Family, cfg: dict[str, Any], run: Optional[str] = None) -> dict[str, Any]:
    """Validation designs of a family for a model run: the designs of the run's training shards (data.shards; all of
    the family's files when none of them is found here) whose split, after data.val_fraction's hash carve-out, is in
    data.val_splits (default ["val"]; a stored "val" split counts as well). Frequencies: the design's own (jittered)
    frequencies, restricted to data.freq_indices if set. Without a run: the stored "val" designs of the family."""
    d = cfg.get("data") or {}
    vf = float(d.get("val_fraction") or 0.0)
    vs = [str(x) for x in (d.get("val_splits") or ["val"])]
    files = run_shard_files(cfg, fam)
    use = set(files) if files else {str(Path(f).resolve()) for f in fam.files}
    fidx = d.get("freq_indices")
    out = []
    for des in fam.designs:
        if str(Path(des["file"]).resolve()) not in use:
            continue
        split = design_split(str(des["id"]), str(des.get("split", "?")), vf)
        if split not in vs:
            continue
        freqs = [float(x) for x in (des.get("freqs") or fam.meta.freqs)]
        if fidx is not None:
            freqs = [freqs[int(i)] for i in fidx if 0 <= int(i) < len(freqs)]
        if not freqs:
            continue
        out.append({"design": des["id"], "file": Path(des["file"]).name, "split": split,
                    "stored_split": des.get("split", "?"),
                    "params": {n: float(x) for n, x in zip(fam.meta.param_names, des["params"])},
                    "frequencies_hz": freqs})
    out.sort(key=lambda e: (e["design"], e["file"]))
    return {"family": fam.id, "model": run, "val_fraction": vf, "val_splits": vs,
            "source": "run" if files else "family", "examples": out}


# ----------------------------------------------------------------------------------------------- service
class DemoService:
    """Families of the dataset folders, loaded predictors (at most 2) and the predict / morph operations."""

    def __init__(self, cache_dir: Optional[Path], device: str = "cpu"):
        self.cache_dir = cache_dir
        self.device = device
        self.lock = threading.Lock()
        self._meta: dict[str, tuple[tuple, Optional[ShardMeta]]] = {}
        self.families: dict[str, Family] = {}
        self._predictors: OrderedDict[str, Predictor] = OrderedDict()
        self._pred_lock = threading.Lock()
        self._fam_of_file: dict[str, str] = {}
        self._run_cfg: dict[str, tuple[float, dict]] = {}
        self._cals: dict[str, tuple[tuple, tuple]] = {}

    # -- discovery ---------------------------------------------------------------------------------
    def _shard_meta(self, path: str) -> Optional[ShardMeta]:
        try:
            st = os.stat(path)
        except OSError:
            return None
        key = (st.st_size, round(st.st_mtime, 3))
        c = self._meta.get(path)
        if c and c[0] == key:
            return c[1]
        try:
            m = read_shard_meta(path)
        except Exception as exc:  # noqa: BLE001 - an unreadable file is simply not offered
            log.warning("demo: %s okunamadı: %s", path, exc)
            m = None
        self._meta[path] = (key, m)
        return m

    def refresh(self, files: Sequence[dict[str, Any]], designs_of: dict[str, list[dict[str, Any]]]) -> list[Family]:
        """Group the catalogue's shard files into families (keeps already loaded families)."""
        groups: dict[str, list[ShardMeta]] = {}
        for f in sorted(files, key=lambda r: r["path"]):
            m = self._shard_meta(f["path"])
            if m is None or not morphable(m):
                continue
            k = family_key(m)
            self._fam_of_file[str(Path(m.path).resolve())] = k
            groups.setdefault(k, []).append(m)
        out = {}
        with self.lock:
            for k, metas in groups.items():
                paths = [m.path for m in metas]
                old = self.families.get(k)
                if old is not None and old.files == paths:
                    out[k] = old
                    continue
                designs = []
                for m in metas:
                    for r in designs_of.get(m.path) or []:
                        designs.append({"id": r["id"], "file": m.path, "split": r.get("split", "?"),
                                        "params": [float(r.get("params", {}).get(n, 0.0)) for n in m.param_names],
                                        "freqs": [float(x) for x in (r.get("frequencies_hz") or [])]})
                m0 = metas[0]
                name = m0.profile or Path(m0.path).stem
                if len(metas) > 1:
                    name += f" ({len(metas)} dosya)"
                out[k] = Family(id=k, name=name, family=m0.family, profile=m0.profile, files=paths, meta=m0,
                                designs=designs)
            self.families = out
        return list(out.values())

    def family(self, fid: str) -> Family:
        fam = self.families.get(fid)
        if fam is None:
            raise DemoError(f"aile bulunamadı: {fid}", 404)
        return load_family(fam, self.cache_dir)

    def run_config(self, run: str) -> dict[str, Any]:
        p = Path(run) / "config.json"
        try:
            mt = p.stat().st_mtime
        except OSError:
            return {}
        c = self._run_cfg.get(run)
        if c and c[0] == mt:
            return c[1]
        cfg = read_run_config(run)
        self._run_cfg[run] = (mt, cfg)
        return cfg

    def models_for(self, fam: Family, runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in runs:
            cfg = self.run_config(r["path"])
            how = model_match(cfg, fam, self._fam_of_file, r["path"])
            if how:
                d = cfg.get("data") or {}
                mc = cfg.get("model") or {}
                out.append({"path": r["path"], "name": r["name"], "match": how, "token_budget": d.get("token_budget"),
                            "backbone": mc.get("backbone"), "decoder": mc.get("decoder") or "interp",
                            "arch": mc.get("arch") or "rcs",
                            "val_loss": best_val_loss(r["path"]),
                            "loaded": r["path"] in self._predictors})
        rank = {"exact": 0, "family": 1, "pattern": 2}
        # best validated first (the page preselects the first one); runs without a best checkpoint last
        return sorted(out, key=lambda m: (rank[m["match"]], m["val_loss"] is None, m["val_loss"] or 0.0, m["name"]))

    def describe(self, fam: Family, runs: Sequence[dict[str, Any]], all_runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        m = fam.meta
        theta = np.unique(np.round(m.theta, 9))
        models = self.models_for(fam, runs)
        known = {x["path"] for x in models}
        return {
            "id": fam.id, "name": fam.name, "family": fam.family, "profile": fam.profile,
            "files": [{"path": p, "name": Path(p).name} for p in fam.files],
            "n_designs": len(fam.designs), "n_unknowns": m.n_rwg, "n_triangles": m.n_tri,
            "params": fam.specs(), "frequencies_hz": [float(x) for x in m.freqs],
            "phi_deg": [float(x) for x in np.unique(np.round(m.phi, 9))],
            "theta_deg": [float(x) for x in theta], "polarizations": m.pols,
            "base_mesh": f"/api/demo/families/{fam.id}/mesh.bin", "base_ready": fam.loaded,
            "models": models,
            "other_models": [{"path": r["path"], "name": r["name"], "match": None,
                              "loaded": r["path"] in self._predictors} for r in all_runs if r["path"] not in known],
        }

    # -- predictors ---------------------------------------------------------------------------------
    def predictor(self, run: str) -> Predictor:
        key = str(Path(run).resolve())
        with self._pred_lock:
            p = self._predictors.get(key)
            if p is not None:
                self._predictors.move_to_end(key)
                return p
        p = Predictor(key, self.device)          # outside the lock: loading takes a while
        with self._pred_lock:
            if key in self._predictors:
                return self._predictors[key]
            self._predictors[key] = p
            while len(self._predictors) > 2:
                self._predictors.popitem(last=False)
            return p

    def val_examples(self, fid: str, run: Optional[str]) -> dict[str, Any]:
        fam = self.families.get(fid)
        if fam is None:
            raise DemoError(f"aile bulunamadı: {fid}", 404)
        return val_examples(fam, self.run_config(run) if run else {}, run)

    def is_loaded(self, run: str) -> bool:
        return str(Path(run).resolve()) in self._predictors

    # -- operations ---------------------------------------------------------------------------------
    def morph(self, fid: str, params: dict[str, float]) -> tuple[Family, np.ndarray, np.ndarray, float]:
        fam = self.family(fid)
        vec = fam.clamp(params)
        t0 = time.perf_counter()
        v = fam.morph.deform(vec)
        return fam, vec, v, (time.perf_counter() - t0) * 1e3

    def exc_angles(self, fam: Family, phi: float) -> tuple[float, float]:
        m = fam.meta
        i = int(np.argmin(np.abs(m.phi - phi)))
        return float(m.theta[i]), float(phi)

    def pol_index(self, fam: Family, pol: str) -> int:
        if pol not in ("theta", "phi"):
            raise DemoError(f"polarizasyon 'theta' ya da 'phi' olmalı: {pol}")
        return 0 if pol == "theta" else 1

    def predict(self, fid: str, run: Optional[str], params: dict[str, float], freq_hz: float, phi: float, pol: str,
                want_rcs: bool = True, want_vertices: bool = True, reference: bool = False,
                cancelled: Callable[[], bool] = lambda: False) -> bytes:
        t_all = time.perf_counter()
        timings: dict[str, Any] = {}
        fam, vec, v, timings["morph_ms"] = self.morph(fid, params)
        m = fam.meta
        if not (0.25 * m.freqs.min() <= freq_hz <= 4.0 * m.freqs.max()):
            raise DemoError(f"frekans aile aralığının çok dışında: {freq_hz / 1e9:g} GHz")
        pi = self.pol_index(fam, pol)
        theta, phi = self.exc_angles(fam, float(phi))
        meta: dict[str, Any] = {"family": fam.id, "params": {n: float(x) for n, x in zip(m.param_names, vec)},
                                "frequency_hz": float(freq_hz), "theta_deg": theta, "phi_deg": phi, "pol": pol,
                                "n_vertices": int(v.shape[0]), "n_triangles": int(fam.tri.shape[0]),
                                "model": None, "current": None, "rcs": None, "reference": None, "diff": None}
        arrays: list[tuple[str, np.ndarray]] = []
        if want_vertices:
            arrays.append(("vertices", v.astype(np.float32).ravel()))
        if run:
            t0 = time.perf_counter()
            pred = self.predictor(run)
            timings["model_load_ms"] = (time.perf_counter() - t0) * 1e3
            cut_phi = m.phi if want_rcs else np.zeros(0)
            cut_theta = m.theta if want_rcs else np.zeros(0)
            exc = [(theta, phi, pi)] + [(float(a), float(b), pi) for a, b in zip(cut_theta, cut_phi)]
            with pred.lock:
                out = pred.predict(fam, vec, v, freq_hz, exc, timings, cancelled)
            t0 = time.perf_counter()
            mag = current_magnitude(out["coef"], v, fam.tri, fam.rwg)
            q, mx, mn = compact_current(mag)
            timings["currents_ms"] = (time.perf_counter() - t0) * 1e3
            arrays.append(("current", q))
            meta["current"] = {"max": mx, "min": mn, "unit": "A/m", "theta_deg": theta, "phi_deg": phi, "pol": pol}
            meta["model"] = {"path": pred.run, "name": Path(pred.run).name if Path(pred.run).name not in ("s0", "s1", "s2", "s3")
                             else "/".join(Path(pred.run).parts[-2:]), "device": pred.device, "decoder": pred.decoder, "arch": pred.arch}
            if want_rcs:
                s = out["sigma"][1:]
                meta["rcs"] = {"phi_deg": finite_list(cut_phi, 4), "theta_deg": finite_list(cut_theta, 4),
                               "co_dbsm": finite_list(dbsm(s[:, pi])), "cross_dbsm": finite_list(dbsm(s[:, 1 - pi])),
                               "at_phi_dbsm": finite_list(dbsm(out["sigma"][0:1, pi]))[0]}
        if reference:
            t0 = time.perf_counter()
            meta["reference"], ref_arrays, ref_sol = self._reference(fam, vec, freq_hz, phi, pi)
            arrays += ref_arrays
            timings["reference_ms"] = (time.perf_counter() - t0) * 1e3
            if run:
                meta["diff"], diff_arrays = self._difference(fam, meta["reference"], ref_sol, out["coef"], v, freq_hz, phi)
                arrays += diff_arrays
        timings["total_ms"] = (time.perf_counter() - t_all) * 1e3
        log.debug("demo predict %s rcs=%s: %s", fam.name, want_rcs,
                 " ".join(f"{k}={v:.0f}" for k, v in timings.items() if isinstance(v, float)))
        meta["timings"] = {k: (round(x, 2) if isinstance(x, float) else x) for k, x in timings.items()}
        return pack(meta, arrays)

    def benchmark(self, fid: str, run: str, params: dict[str, float], freq_hz: float, repeats: int = 3) -> dict[str, Any]:
        """Fair timing against the MoM / MLFMA solver: one (geometry, frequency) with every excitation the solver runs
        (all dataset angles x both polarisations), cold caches each repeat (features, encode and query decoding are
        rebuilt), after one unmeasured warm-up run (CUDA context, kernel selection, allocator). Measured span =
        solve_ms: feature building -> σ of all excitations on the host (the solver's mesh in -> far field out)."""
        import torch
        fam, vec, v, _ = self.morph(fid, params)
        m = fam.meta
        if not (0.25 * m.freqs.min() <= freq_hz <= 4.0 * m.freqs.max()):
            raise DemoError(f"frekans aile aralığının çok dışında: {freq_hz / 1e9:g} GHz")
        pis = sorted({self.pol_index(fam, p) for p in m.pols if p in ("theta", "phi")}) or [0, 1]
        exc = [(float(a), float(b), pi) for pi in pis for a, b in zip(m.theta, m.phi)]
        pred = self.predictor(run)
        keys = ("features_ms", "encode_ms", "head_ms", "gpu_ms", "solve_ms")
        runs: list[dict[str, float]] = []
        with pred.lock:
            pred.clear_cache()
            pred.predict(fam, vec, v, freq_hz, exc, {})          # warm-up, not measured
            for _ in range(max(1, int(repeats))):
                pred.clear_cache()
                t: dict[str, Any] = {}
                pred.predict(fam, vec, v, freq_hz, exc, t)
                runs.append({k: round(float(t[k]), 2) for k in keys if k in t})
            pred.clear_cache()
        med = {k: round(float(np.median([r[k] for r in runs])), 2) for k in keys if all(k in r for r in runs)}
        gpu = pred.device.startswith("cuda")
        name = torch.cuda.get_device_name(torch.device(pred.device)) if gpu else f"CPU ({torch.get_num_threads()} iş parçacığı)"
        return {"family": fam.id, "model": pred.run, "device": pred.device, "device_name": name,
                "frequency_hz": float(freq_hz), "n_rwg": int(m.n_rwg), "n_exc": len(exc), "repeats": len(runs),
                "runs": runs, "median": med, "per_exc_ms": round(med["solve_ms"] / len(exc), 3)}

    # -- confidence (rka_surrogate.confidence, docs/research/confidence.md) --------------------------
    CAL_MAX_DESIGNS = 60
    CAL_CURRENTS = 4            # stored currents per (design, frequency, polarisation) used for the calibration

    def _calibration_files(self, run: str) -> list[Path]:
        """<run>/confidence.json, and the copy kept here when the run folder is read-only."""
        out = [Path(run) / "confidence.json"]
        if self.cache_dir is not None:
            out.append(self.cache_dir / f"confidence_{hashlib.sha1(run.encode()).hexdigest()[:16]}.json")
        return out

    def calibration(self, fam: Family, run: str) -> tuple[str, Any]:
        """("ok", Calibration) | ("stale", None): made for other weights | ("none", None)."""
        _surrogate_path()
        from rka_surrogate import confidence as cf
        from rka_surrogate.train import find_checkpoint
        run = str(Path(run).resolve())
        files = [p for p in self._calibration_files(run) if p.is_file()]
        if not files:
            return "none", None
        members = cf.run_members(run)
        try:
            deps = files + [Path(find_checkpoint(m)) for m in members]
            sig = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in deps)
        except OSError:
            return "none", None
        key = f"{fam.id}:{run}"
        hit = self._cals.get(key)
        if hit and hit[0] == sig:
            return hit[1]
        res: tuple[str, Any] = ("none", None)
        for p in files:
            try:
                cal = cf.Calibration.load(p)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                log.warning("demo: %s okunamadı: %s", p, exc)
                continue
            if cal.info.get("family", fam.id) != fam.id or len(cal.info["param_lo"]) != len(fam.meta.param_names):
                continue
            if cal.info.get("fingerprint") != cf.fingerprint(members):
                res = ("stale", None)
                continue
            res = ("ok", cal)
            break
        self._cals[key] = (sig, res)
        return res

    def confidence_status(self, fid: str, run: str) -> dict[str, Any]:
        fam = self.families.get(fid)
        if fam is None:
            raise DemoError(f"aile bulunamadı: {fid}", 404)
        status, cal = self.calibration(fam, run)
        n = len({e["design"] for e in self.val_examples(fid, run)["examples"]})
        from rka_surrogate.confidence import MIN_DESIGNS
        info = None
        if cal is not None:
            info = {k: cal.info.get(k) for k in ("n_designs", "spread", "cross_check", "frequencies_hz")}
        return {"status": status, "n_val_designs": n, "min_designs": MIN_DESIGNS, "info": info}

    def confidence(self, fid: str, run: str, params: dict[str, float], freq_hz: float, phi: float, pol: str,
                   cancelled: Callable[[], bool] = lambda: False) -> dict[str, Any]:
        """Calibrated confidence of the σ cut and of the current at φ: error bar per angle, RMS bound, score."""
        fam, vec, v, _ = self.morph(fid, params)
        pi = self.pol_index(fam, pol)
        theta, phi = self.exc_angles(fam, float(phi))
        meta = {"family": fam.id, "params": {n: float(x) for n, x in zip(fam.meta.param_names, vec)},
                "frequency_hz": float(freq_hz), "phi_deg": phi, "pol": pol}
        status, cal = self.calibration(fam, run)
        if cal is None:
            return {**meta, "status": status, "confidence": None}
        from rka_surrogate import confidence as cf
        from rka_surrogate.metrics import dbsm as db
        t0 = time.perf_counter()
        pred = self.predictor(run)
        m, src = fam.meta, cal.info["spread"]
        cut = [(float(a), float(b), pi) for a, b in zip(m.theta, m.phi)]
        key = (fam.id, tuple(np.round(vec, 12)), float(freq_hz), pi)
        coefs = []
        with pred.lock:
            sig = pred._sigma_samples.setdefault(key, [])     # kept per finished sample: a dropped request goes on there
            pred._sigma_samples.move_to_end(key)
            while len(pred._sigma_samples) > 16:
                pred._sigma_samples.popitem(last=False)
            for j in range(src["n"]):
                if j and cancelled():
                    raise Cancelled()
                if len(sig) > j and cal.current is None:
                    continue
                with pred.sample(src["kind"], j) as predict:
                    o = predict(fam, vec, v, freq_hz, [(theta, phi, pi)] + (cut if len(sig) <= j else []), {}, cancelled)
                if len(sig) <= j:
                    sig.append(o["sigma"][1:, pi])
                coefs.append(o["coef"])
        dist = cf.train_distance(vec, cal.info["train_params"], cal.info["param_lo"], cal.info["param_hi"])
        c = cf.Curve("query", float(freq_hz), pi, m.phi, db(sig[0]), cf.spread_db(sig), dist=dist)
        out = cal.assess(c, phi, cf.current_spread(np.stack(coefs)) if coefs else None)
        out["phi_deg"] = finite_list(m.phi, 4)
        out["band_db"] = [None if x is None else round(x, 3) for x in out["band_db"]]
        return {**meta, "status": "ok", "confidence": out, "ms": round((time.perf_counter() - t0) * 1e3, 1)}

    def calibrate_steps(self, fid: str, run: str) -> Iterator[tuple[int, int]]:
        """Calibrates the confidence of a run with the predictions this page shows (same tokens, anchors and mesh
        morph) on its validation designs. Yields (done, total) after every (design, frequency), so that the caller can
        let other requests in between; the last step stores the calibration."""
        fam = self.family(fid)
        ex = self.val_examples(fid, run)["examples"]
        seen: set[str] = set()
        ex = [e for e in ex if not (e["design"] in seen or seen.add(e["design"]))]
        pred = self.predictor(run)
        from rka_surrogate import confidence as cf
        from rka_surrogate.metrics import dbsm as db
        if len(ex) < cf.MIN_DESIGNS:
            raise DemoError(f"Güven kalibrasyonu için en az {cf.MIN_DESIGNS} doğrulama tasarımı gerekir (bulunan: {len(ex)}).")
        if len(ex) > self.CAL_MAX_DESIGNS:
            ex = [ex[i] for i in np.linspace(0, len(ex) - 1, self.CAL_MAX_DESIGNS).round().astype(int)]
        members = cf.run_members(pred.run)
        mark = cf.fingerprint(members)
        src = cf.spread_source(members, pred.abupt)
        d = pred.cfg.get("data") or {}
        use = set(run_shard_files(pred.cfg, fam)) or {str(Path(f).resolve()) for f in fam.files}
        tr = [des["params"] for des in fam.designs if str(Path(des["file"]).resolve()) in use and design_split(
            str(des["id"]), str(des.get("split", "?")), float(d.get("val_fraction") or 0.0)) in (d.get("train_splits") or ["train"])]
        path_of = {(des["id"], Path(des["file"]).name): des["file"] for des in fam.designs}
        m = fam.meta
        npol, na = len(m.pols), m.phi.size
        steps = [(e, f) for e in ex for f in e["frequencies_hz"]]
        curves: list[Any] = []
        yield 0, len(steps)
        for i, (e, freq) in enumerate(steps):
            vec = np.array([e["params"][n] for n in m.param_names])
            v = fam.morph.deform(vec)
            with h5py.File(path_of[(e["design"], e["file"])], "r") as f:
                g = f["designs"][e["design"]]
                freqs = np.asarray(g.attrs["frequencies_hz"] if "frequencies_hz" in g.attrs else f.attrs["frequencies_hz"], np.float64)
                fi = int(np.argmin(np.abs(freqs - freq)))
                if "sigma_m2" not in g or not np.array_equal(np.asarray(f.attrs["phi_deg"], np.float64), m.phi):
                    yield i + 1, len(steps)
                    continue
                lab = np.asarray(g["sigma_m2"][fi], np.float64).reshape(na, npol, 2)
                ok = np.isfinite(lab).all(-1)
                if "label_mask" in g:
                    ok &= np.asarray(g["label_mask"][fi]).reshape(na, npol).astype(bool)
                cidx = np.asarray(g["coeff_exc_index"], np.int64) if "coeff_exc_index" in g and "coeff_re" in g else np.zeros(0, np.int64)
                truth = {}
                for q in range(npol):
                    for x in cf.pick_excitations(cidx, np.tile(np.arange(npol), na), q, self.CAL_CURRENTS):
                        s = int(np.flatnonzero(cidx == x)[0])
                        t = np.asarray(g["coeff_re"][fi, s]) + 1j * np.asarray(g["coeff_im"][fi, s])
                        if np.all(np.isfinite(t)) and np.linalg.norm(t) > 0:
                            truth[int(x)] = t
            sig: list[list[np.ndarray]] = [[] for _ in range(npol)]
            coef: dict[int, list[np.ndarray]] = {x: [] for x in truth}
            pis = [self.pol_index(fam, p) for p in m.pols]
            with pred.lock:
                for j in range(src["n"]):
                    with pred.sample(src["kind"], j) as predict:
                        for q, pi in enumerate(pis):
                            exc = [(float(a), float(b), pi) for a, b in zip(m.theta, m.phi)]
                            sig[q].append(predict(fam, vec, v, freq, exc, {})["sigma"][:, pi])
                        for x in truth:
                            a, q = divmod(x, npol)
                            coef[x].append(predict(fam, vec, v, freq, [(float(m.theta[a]), float(m.phi[a]), pis[q])], {})["coef"])
            dist = cf.train_distance(vec, np.array(tr), m.lo, m.hi)
            for q, pi in enumerate(pis):
                cur = [cf.CurrentSample(float(m.phi[x // npol]), float(np.linalg.norm(coef[x][0] - t) / np.linalg.norm(t)),
                                        cf.current_spread(np.stack(coef[x]))) for x, t in truth.items() if x % npol == q]
                curves.append(cf.Curve(e["design"], float(freq), pi, m.phi, db(sig[q][0]), cf.spread_db(sig[q]),
                                       db(lab[:, q, pi]), ok[:, q], dist, cur))
            yield i + 1, len(steps)
        try:
            cal = cf.Calibration.fit(curves, dict(train_params=tr, param_lo=m.lo.tolist(), param_hi=m.hi.tolist(), spread=src,
                                                  fingerprint=mark, family=fam.id, pipeline="demo", cross_check=cf.cross_check(curves)))
        except ValueError as exc:
            raise DemoError(str(exc)) from exc
        err: Optional[OSError] = None
        for p in self._calibration_files(pred.run):
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                cal.save(p)
                return
            except OSError as exc:
                err = exc
        raise DemoError(f"kalibrasyon yazılamadı: {err}")

    # the difference map needs the model on the dataset design itself, at the reference current's angle and frequency
    DIFF_MAX_DISTANCE = 1e-4
    DIFF_PHI_TOL_DEG = 0.5
    DIFF_FREQ_RTOL = 1e-6

    def _difference(self, fam: Family, ref: Optional[dict[str, Any]], ref_sol: Optional[tuple[np.ndarray, np.ndarray]],
                    coef: np.ndarray, v: np.ndarray, freq_hz: float, phi: float
                    ) -> tuple[dict[str, Any], list[tuple[str, np.ndarray]]]:
        """|J_model - J_ref| per triangle when the model ran on the reference design at its current's φ and frequency;
        otherwise ``available`` False and the ``reason`` (no_reference | geometry | phi | frequency)."""
        def no(reason: str) -> tuple[dict[str, Any], list[tuple[str, np.ndarray]]]:
            return {"available": False, "reason": reason}, []
        if ref is None or ref.get("current") is None or ref_sol is None:
            return no("no_reference")
        if ref["distance"] > self.DIFF_MAX_DISTANCE:
            return no("geometry")
        if abs(float(ref["current"]["phi_deg"]) - float(phi)) > self.DIFF_PHI_TOL_DEG:
            return no("phi")
        if abs(float(ref["frequency_hz"]) - float(freq_hz)) > self.DIFF_FREQ_RTOL * float(freq_hz):
            return no("frequency")
        mag, rel, crel = current_difference(coef, v, ref_sol[0], ref_sol[1], fam.tri, fam.rwg)
        q, mx, mn = compact_current(mag)
        return {"available": True, "reason": None, "max": mx, "min": mn, "unit": "A/m", "rel_l2": rel,
                "coef_rel_l2": crel, "phi_deg": float(ref["current"]["phi_deg"])}, [("diff_current", q)]

    def reference(self, fam: Family, vec: np.ndarray, freq_hz: float, phi: float, pi: int
                  ) -> tuple[Optional[dict[str, Any]], list[tuple[str, np.ndarray]]]:
        """True solution of the dataset design closest to ``vec``: σ cut and, if stored for the nearest φ of the same
        polarisation, |J| on that design's own vertices."""
        info, arrays, _ = self._reference(fam, vec, freq_hz, phi, pi)
        return info, arrays

    def _reference(self, fam: Family, vec: np.ndarray, freq_hz: float, phi: float, pi: int
                   ) -> tuple[Optional[dict[str, Any]], list[tuple[str, np.ndarray]], Optional[tuple[np.ndarray, np.ndarray]]]:
        """``reference`` plus the stored solution itself: (coefficients, design vertices) of the reference current."""
        d = fam.nearest(vec)
        if d is None:
            return None, [], None
        sol: Optional[tuple[np.ndarray, np.ndarray]] = None
        m = fam.meta
        npol = len(m.pols)
        arrays: list[tuple[str, np.ndarray]] = []
        with h5py.File(d["file"], "r") as f:
            g = f["designs"][d["id"]]
            freqs = np.asarray(g.attrs["frequencies_hz"], np.float64) if "frequencies_hz" in g.attrs else m.freqs
            fi = int(np.argmin(np.abs(freqs - freq_hz)))
            info: dict[str, Any] = {"design": d["id"], "file": Path(d["file"]).name, "split": d["split"],
                                    "params": {n: float(x) for n, x in zip(m.param_names, d["params"])},
                                    "distance": round(d["distance"], 4), "frequency_hz": float(freqs[fi]),
                                    "rcs": None, "current": None}
            if "sigma_m2" in g:
                s = np.asarray(g["sigma_m2"][fi], np.float64).reshape(m.phi.size, npol, 2)
                if "label_mask" in g:
                    lm = np.asarray(g["label_mask"][fi]).reshape(m.phi.size, npol).astype(bool)
                    s = np.where(lm[..., None], s, np.nan)
                info["rcs"] = {"phi_deg": finite_list(m.phi, 4), "co_dbsm": finite_list(dbsm(s[:, pi, pi])),
                               "cross_dbsm": finite_list(dbsm(s[:, pi, 1 - pi]))}
            if "coeff_exc_index" in g and "coeff_re" in g:
                cidx = np.asarray(g["coeff_exc_index"], np.int64)
                same = cidx[cidx % npol == pi]
                if same.size:
                    a = same // npol
                    j = int(np.argmin(np.abs(m.phi[a] - phi)))
                    e = int(same[j])
                    slot = int(np.flatnonzero(cidx == e)[0])
                    coef = np.asarray(g["coeff_re"][fi, slot], np.float64) + 1j * np.asarray(g["coeff_im"][fi, slot], np.float64)
                    if np.all(np.isfinite(coef)):
                        vd = np.asarray(g["vertices"], np.float64)
                        mag = current_magnitude(coef, vd, fam.tri, fam.rwg)
                        q, mx, mn = compact_current(mag)
                        arrays += [("ref_vertices", vd.astype(np.float32).ravel()), ("ref_current", q)]
                        info["current"] = {"max": mx, "min": mn, "unit": "A/m", "phi_deg": float(m.phi[e // npol]),
                                           "theta_deg": float(m.theta[e // npol]), "pol": m.pols[pi]}
                        sol = (coef, vd)
        return info, arrays, sol


_SERVICES: dict[tuple, DemoService] = {}
_SLOCK = threading.Lock()


def get_service(settings) -> DemoService:
    key = (str(settings.data_dir), settings.surrogate_device)
    with _SLOCK:
        s = _SERVICES.get(key)
        if s is None:
            s = _SERVICES[key] = DemoService(Path(settings.data_dir) / "demo_cache", settings.surrogate_device)
        return s


def morph_payload(fam: Family, vec: np.ndarray, v: np.ndarray, ms: float) -> bytes:
    meta = {"family": fam.id, "params": {n: float(x) for n, x in zip(fam.meta.param_names, vec)},
            "n_vertices": int(v.shape[0]), "n_triangles": int(fam.tri.shape[0]), "timings": {"morph_ms": round(ms, 3)}}
    return pack(meta, [("vertices", v.astype(np.float32).ravel())])
