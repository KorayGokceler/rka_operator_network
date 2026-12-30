"""The live design page for the parametric UAV, whose designs all have their own mesh (``demo.Family.kind`` "remesh").

Moving a slider cannot reuse a mesh, and the real mesh of a design (N ~ 1e6 unknowns) takes about half a minute. So there
are two paths:

* ``shape``: a coarse mesh of the loose parts, a fraction of a second, for looking only. ``check`` runs the boolean union
  of the parts afterwards (seconds) and reports parts that do not touch.
* ``compute``: a job with stages. ``mesh`` (the mesh code and settings of the data set, so the model sees what it was
  trained on; a design of the data set is read from its file instead), ``model`` (loading it, once), ``features``,
  ``geometry`` and ``currents`` (the two parts of the model that do not depend on the incident wave), then ``cut`` (RCS
  over the angles). Angle, polarisation and frequency can change while a job runs without losing its mesh.

``current`` then answers one incident wave of a finished design: the model's surface current and RCS, and for a design of
the data set the stored solver current and the difference, if that angle was solved. The last designs stay in memory.

Gmsh runs in ``uav_worker`` processes: one for shapes, one for checks and real meshes (cancelling kills it).
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import h5py
import numpy as np

from . import demo as dm
from .demo_domain import domain, refusal
from .datasets import RWG_KEYS, current_operator

log = logging.getLogger("rka.demo")

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPE_EDGE_M = 0.02          # of the finished model; 0.4 - 0.6 s per shape, 15 - 22 thousand triangles
CHECK_EDGE_M = 0.06
MESH_TIMEOUT_S = 900.0
KEEP_DESIGNS = 4             # finished designs in memory (~0.3 GB each at N = 1e6)
KEEP_STATES = 2              # of them with the model's latents on the device (~1.3 GB each)
STAGES = ("queue", "mesh", "model", "features", "geometry", "currents", "cut")

GROUPS: dict[str, tuple[str, ...]] = {
    "wing": ("span", "root_chord", "tip_chord", "break_frac", "te_sweep_deg", "twist_deg", "dihedral_deg",
             "dihedral_outer_deg", "camber", "thickness", "wing_z"),
    "winglet": ("winglet_h", "winglet_cant_deg", "winglet_taper"),
    "fuselage": ("fuse_length", "fuse_width", "fuse_height", "nose_fullness", "fuse_box"),
    "boom": ("length", "boom_d", "pylon_h"),
    "tail": ("htail_span", "htail_chord", "htail_taper", "htail_inc_deg", "vtail_h", "vtail_chord", "vtail_taper"),
    "propeller": ("prop_d", "prop_pitch_deg", "prop_angle_deg"),
    "camera": ("camera_d", "camera_x"),
}
FACTORS = ("nose_fullness", "fuse_box")      # plain numbers; the other "-" parameters are shares, shown in %

PROBLEMS = {
    "propeller hits the boom": "Pervane kuyruk borusuna değiyor",
    "tail too close to the fuselage": "Kuyruk gövdeye çok yakın",
    "taper break inside the fuselage": "Kanat kırılma yeri gövdenin içinde kalıyor",
    "wing above the fuselage": "Kanat gövdenin üstünde kalıyor",
    "propeller hits the wing": "Pervane kanada değiyor",
    "camera does not touch the fuselage": "Kamera gövdeye değmiyor",
}
APART = "Bu ölçülerle parçalar birbirine değmiyor"
NO_MESH = "Bu ölçülerle ağ kurulamadı; bir ölçüyü biraz değiştirin"
GONE = "Bu tasarım artık bellekte değil; yeniden hesaplayın"
NO_MODEL = "Bu veri seti için eğitilmiş model yok"


def problem_text(problems: Sequence[str]) -> str:
    return "Bu ölçüler birlikte olmuyor: " + "; ".join(PROBLEMS.get(p, p) for p in problems)


# ----------------------------------------------------------------------------------------------- family description
def _params(fam: dm.Family):
    from rka_py.geometry.families import params_of
    return {p.name: p for p in params_of(fam.meta.remesh["base_geometry"])}


def default_design(fam: dm.Family) -> Optional[dict[str, Any]]:
    """The validation design (any design if there is none) closest to the middle of the parameter ranges."""
    pool = [d for d in fam.designs if d["split"] == "val"] or fam.designs
    if not pool:
        return None
    m = fam.meta
    span = np.where(m.hi > m.lo, m.hi - m.lo, 1.0)
    P = np.array([d["params"] for d in pool], np.float64)
    return pool[int(np.argmin((((P - 0.5 * (m.lo + m.hi)) / span) ** 2).sum(1)))]


def _start(fam: dm.Family) -> np.ndarray:
    d = default_design(fam)
    return np.asarray(d["params"], np.float64) if d else 0.5 * (fam.meta.lo + fam.meta.hi)


def specs(fam: dm.Family) -> list[dict[str, Any]]:
    from rka_py.geometry.uav import CAMERA_MIN
    by, start, scale = _params(fam), _start(fam), fam.meta.remesh["scale"]
    group = {n: g for g, names in GROUPS.items() for n in names}
    out = []
    for i, n in enumerate(fam.meta.param_names):
        p = by.get(n)
        unit = p.unit if p else ""
        out.append({"name": n, "lo": float(fam.meta.lo[i]), "hi": float(fam.meta.hi[i]), "default": float(start[i]),
                    "unit": "factor" if n in FACTORS else unit, "description": p.description if p else "",
                    "group": group.get(n, "other"),
                    # lengths are design values; the finished model is ``scale`` times larger: that is what the page shows
                    "display_scale": scale if unit == "m" else 1.0,
                    "none_below": CAMERA_MIN if n == "camera_d" else None})
    return out


def _name(fam: dm.Family) -> str:
    f = " / ".join(f"{x / 1e9:g}" for x in fam.meta.freqs)
    return f"İHA, {f} GHz"


def describe(fam: dm.Family, models: list[dict[str, Any]]) -> dict[str, Any]:
    m, d = fam.meta, default_design(fam)
    n = [x["n_unknowns"] for x in fam.designs if x.get("n_unknowns")]
    return {
        "id": fam.id, "kind": fam.kind, "name": _name(fam), "family": fam.family, "profile": fam.profile,
        "files": [{"path": p, "name": Path(p).name} for p in fam.files],
        "n_designs": len(fam.designs), "n_unknowns": int(np.mean(n)) if n else 0, "n_triangles": 0,
        "params": specs(fam), "default_design": d["id"] if d else None,
        "frequencies_hz": [float(x) for x in m.freqs], "phi_deg": [float(x) for x in np.unique(np.round(m.phi, 9))],
        "theta_deg": [float(x) for x in np.unique(np.round(m.theta, 9))], "polarizations": m.pols,
        "base_mesh": None, "base_ready": True, "models": models,
        "other_models": [],           # a model of other data has nothing to say about this family
    }


# ----------------------------------------------------------------------------------------------- mesh worker processes
class MeshWorker:
    """One ``uav_worker`` process, started at the first request and kept warm. One request at a time."""

    def __init__(self, name: str, nice: int = 0):
        self.name, self.nice = name, nice
        self.lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None
        self._err: collections.deque[str] = collections.deque(maxlen=6)

    def _start(self) -> subprocess.Popen:
        if self.proc is None or self.proc.poll() is not None:
            env = dict(os.environ)
            env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "python")]
                                                + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
            self.proc = subprocess.Popen([sys.executable, "-m", "backend.app.uav_worker"], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(REPO_ROOT), env=env,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if self.nice and hasattr(os, "setpriority"):          # not on Windows
                try:
                    os.setpriority(os.PRIO_PROCESS, self.proc.pid, self.nice)
                except OSError:
                    pass
            threading.Thread(target=self._drain, args=(self.proc,), daemon=True).start()
        return self.proc

    def _drain(self, proc: subprocess.Popen) -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            self._err.append(line.decode(errors="replace").rstrip())

    def stop(self) -> None:
        p, self.proc = self.proc, None
        if p is not None and p.poll() is None:
            p.kill()
            p.wait()

    def warm(self) -> None:
        if self.lock.acquire(blocking=False):            # busy: it is running already
            try:
                self._start()
            finally:
                self.lock.release()

    def call(self, req: dict[str, Any], cancelled: Callable[[], bool] = lambda: False,
             timeout: float = MESH_TIMEOUT_S) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        """(header, vertices f32, triangles i32); a cancelled request ends the process. The caller holds ``lock``."""
        proc = self._start()
        done, why = threading.Event(), [""]

        def watch() -> None:
            t0 = time.monotonic()
            while not done.wait(0.05):
                if cancelled():
                    why[0] = "cancelled"
                elif time.monotonic() - t0 > timeout:
                    why[0] = "timeout"
                if why[0]:
                    proc.kill()
                    return

        w = threading.Thread(target=watch, daemon=True)
        w.start()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(req).encode() + b"\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            head = json.loads(line) if line else None
            nv, nt = (int(head.get("nv", 0)), int(head.get("nt", 0))) if head else (0, 0)
            body = proc.stdout.read(12 * (nv + nt)) if nv + nt else b""
        except (OSError, ValueError):
            head, body, nv, nt = None, b"", 0, 0
        finally:
            done.set()
            w.join()
        if why[0] == "cancelled":
            raise dm.Cancelled()
        if head is None or len(body) != 12 * (nv + nt) or head.get("kind") == "import":
            self.stop()
            log.warning("demo: ağ süreci yanıt vermedi (%s): %s", self.name, "; ".join(self._err) or (head or {}).get("error"))
            raise dm.DemoError("Ağ kurma çok uzun sürdü" if why[0] == "timeout" else "Ağ kurma süreci durdu; yeniden deneyin", 500)
        v = np.frombuffer(body, "<f4", count=3 * nv).reshape(-1, 3)
        return head, v, np.frombuffer(body, "<i4", offset=12 * nv).reshape(-1, 3)


# ----------------------------------------------------------------------------------------------- finished designs
def encode_mesh(v: np.ndarray, t: np.ndarray) -> tuple[bytes, dict[str, Any]]:
    """Display form of a mesh, gzip. 12 MB of floats and indices become ~5 MB at N = 1e6.

    vertices   u16 per coordinate over the bounding box (steps of at most 60 um for a 4 m body: 2 % of an edge), in the
               order in which the triangles use them, the low bytes of all numbers first, then the high bytes
    triangles  "new vertices so far - index" per corner (0: the next new vertex), its four bytes in four planes
    The triangles keep their order, so per-triangle currents fit."""
    v, idx = np.asarray(v, np.float64), np.asarray(t, np.int64).ravel()
    used, first, inv = np.unique(idx, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty(used.size, np.int64)
    rank[order] = np.arange(used.size)
    idx, v = rank[inv.ravel()], v[used[order]]
    top = np.concatenate([[0], np.maximum.accumulate(idx)[:-1] + 1])
    lo, hi = v.min(0), v.max(0)
    q = np.round((v - lo) / np.where(hi > lo, hi - lo, 1.0) * 65535.0).astype("<u2")
    vb = q.reshape(-1).view(np.uint8).reshape(-1, 2).T
    tb = (top - idx).astype("<u4").view(np.uint8).reshape(-1, 4).T
    head = {"n_vertices": int(v.shape[0]), "n_triangles": int(idx.size // 3), "lo": lo.tolist(), "hi": hi.tolist()}
    js = json.dumps(head).encode()
    js += b" " * (-len(js) % 4)
    raw = b"RKAM" + np.uint32(len(js)).astype("<u4").tobytes() + js + vb.tobytes() + tb.tobytes()
    return gzip.compress(raw, 1), dict(head, raw_bytes=len(raw))


def decode_mesh(buf: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of ``encode_mesh`` (tests; the page has its own)."""
    raw = gzip.decompress(buf)
    n = int(np.frombuffer(raw[4:8], "<u4")[0])
    h = json.loads(raw[8:8 + n])
    nv, nt, o = h["n_vertices"], h["n_triangles"], 8 + n
    q = np.frombuffer(raw, np.uint8, 6 * nv, o).reshape(2, -1).T.copy().view("<u2").reshape(-1, 3)
    d = np.frombuffer(raw, np.uint8, 12 * nt, o + 6 * nv).reshape(4, -1).T.copy().view("<u4").reshape(-1).astype(np.int64)
    top = np.concatenate([[0], np.cumsum(d == 0)[:-1]])
    lo, hi = np.asarray(h["lo"]), np.asarray(h["hi"])
    return lo + q / 65535.0 * (hi - lo), (top - d).reshape(-1, 3)


@dataclass
class Design:
    """A design with its real mesh: triangles, unknowns, and what was computed for it."""
    key: str
    family: str
    params: np.ndarray
    source: Optional[dict[str, Any]]         # the row of Family.designs, None for a new design
    v: np.ndarray                            # f32, as the data set stores them
    tri: np.ndarray
    rwg: Optional[dict[str, np.ndarray]] = None
    seconds: dict[str, float] = field(default_factory=dict)
    items: dict[str, dict[str, Any]] = field(default_factory=dict)   # data config -> model inputs
    cuts: dict[tuple, dict[float, tuple[float, float]]] = field(default_factory=dict)  # (run, freq, pol) -> phi -> co, cross
    runs: set[str] = field(default_factory=set)
    _op: Any = None
    _area: Optional[np.ndarray] = None
    _mesh: Optional[bytes] = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def id(self) -> Optional[str]:
        return self.source["id"] if self.source else None

    @property
    def n_unknowns(self) -> int:
        return int(self.rwg["tri_plus"].size) if self.rwg is not None else 0

    def currents(self, coef: np.ndarray) -> np.ndarray:
        """Complex surface current (Nt, 3) at the triangle centres."""
        with self.lock:
            if self._op is None:
                self._op = current_operator(self.v.astype(np.float64), self.tri.astype(np.int64), self.rwg)
        c = np.asarray(coef)
        return (self._op @ c.real.astype(np.float64) + 1j * (self._op @ c.imag.astype(np.float64))).reshape(3, -1).T

    @property
    def area(self) -> np.ndarray:
        if self._area is None:
            p = self.v.astype(np.float64)[self.tri]
            self._area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        return self._area

    def mesh_payload(self) -> bytes:
        with self.lock:
            if self._mesh is None:
                self._mesh = encode_mesh(self.v, self.tri)[0]
            return self._mesh


# ----------------------------------------------------------------------------------------------- data set designs
def design_mesh(f: h5py.File, did: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Stored (vertices f32, triangles i32, rwg) of a design: its own topology, else the one shared by the file."""
    g = f["designs"][did]
    src = g if "triangles" in g else f["topology"]
    return (np.asarray(g["vertices"], np.float32), np.asarray(src["triangles"], np.int32),
            {k: np.asarray(src["rwg"][k], np.int32) for k in RWG_KEYS})


def _solved(g: h5py.Group, nf: int, na: int, npol: int) -> np.ndarray:
    """(frequency, angle, polarisation): was this wave solved for the design?"""
    if "label_mask" in g:
        return np.asarray(g["label_mask"]).reshape(nf, na, npol).astype(bool)
    if "n_iterations" in g:
        return np.asarray(g["n_iterations"]).reshape(nf, na, npol) >= 0
    return np.isfinite(np.asarray(g["sigma_m2"], np.float64)).all(-1).reshape(nf, na, npol)


def solver_results(fam: dm.Family, d: dict[str, Any]) -> dict[str, Any]:
    """What the solver did for a design of the data set: per frequency and polarisation the solved angles, their RCS and
    whether the current is stored as well."""
    m = fam.meta
    na, npol = m.phi.size, len(m.pols)
    with h5py.File(d["file"], "r") as f:
        g = f["designs"][d["id"]]
        freqs = np.asarray(g.attrs["frequencies_hz"], np.float64) if "frequencies_hz" in g.attrs else m.freqs
        ok = _solved(g, freqs.size, na, npol)
        s = np.asarray(g["sigma_m2"], np.float64).reshape(freqs.size, na, npol, 2)
        cur = np.zeros(na * npol, bool)
        if "coeff_exc_index" in g:
            cur[np.asarray(g["coeff_exc_index"], np.int64)] = True
        cur = cur.reshape(na, npol)
        n_tri = int((g if "triangles" in g else f["topology"])["triangles"].shape[0])
    out = []
    for fi, fr in enumerate(freqs):
        pols = {}
        for pi, pol in enumerate(m.pols):
            a = np.flatnonzero(ok[fi, :, pi] & np.isfinite(s[fi, :, pi, pi]))
            pols[pol] = {"phi_deg": dm.finite_list(m.phi[a], 4), "co_dbsm": dm.finite_list(dm.dbsm(s[fi, a, pi, pi])),
                         "cross_dbsm": dm.finite_list(dm.dbsm(s[fi, a, pi, 1 - pi])), "current": cur[a, pi].tolist()}
        out.append({"frequency_hz": float(fr), "pols": pols})
    return {"design": d["id"], "split": d["split"], "n_unknowns": d.get("n_unknowns", 0), "n_triangles": n_tri,
            "params": dict(zip(m.param_names, d["params"])), "results": out}


# ----------------------------------------------------------------------------------------------- the model on one mesh
def model_item(v: np.ndarray, tri: np.ndarray, rwg: dict[str, np.ndarray], dcfg: dict[str, Any], abupt: bool,
               design_id: str) -> dict[str, Any]:
    """The arrays of the training data set for one design (data.RcsDataset), without excitations and labels.

    AB-UPT reads the per-unknown features only: the token selection, which takes longer than everything else here, is
    replaced by one empty token."""
    from rka_surrogate.data import build_design_cache
    from rka_surrogate.features import rwg_features
    out: dict[str, Any] = {f"rwg_{k}": rwg[k] for k in RWG_KEYS}
    if abupt:
        from rka_surrogate.inference import abupt_item_keys
        feat, g = rwg_features(v, tri, rwg, float(dcfg.get("sharp_deg", 30.0)))
        n = feat.shape[0]
        out.update(verts=v, tris=tri, L=float(g["L"]), center=g["center"].astype(np.float32), rwg_feat=feat,
                   tok_feat=np.zeros((1, feat.shape[1]), np.float32), tok_x=np.zeros((1, 3), np.float32),
                   tok_n=np.array([[0, 0, 1]], np.float32), tok_w=np.ones(1, np.float32), tok_rwg=np.zeros(1, np.int64),
                   tok_spacing=1.0, edge_index=np.zeros((2, 0), np.int32), interp_idx=np.zeros((n, 1), np.int32),
                   interp_w=np.ones((n, 1), np.float32))
        return dict(out, **{"abupt": abupt_item_keys(feat, dcfg, design_id, 0, 0)})
    dc = build_design_cache(v, tri, rwg, dict(dcfg, fine_features=bool(dcfg.get("fine_features"))))
    out.update(verts=dc.vertices, tris=dc.triangles, L=dc.L, center=dc.center, tok_feat=dc.tok_feat, tok_x=dc.tok_x,
               tok_n=dc.tok_n, tok_w=dc.tok_w, tok_rwg=dc.tok_ids.astype(np.int64), tok_spacing=dc.tok_spacing,
               edge_index=dc.edge_index, interp_idx=dc.interp_idx, interp_w=dc.interp_w)
    if dc.rwg_feat is not None:
        out["rwg_feat"] = dc.rwg_feat
    if dc.anchor_idx is not None:
        out.update(anchor_idx=dc.anchor_idx, anchor_valid=dc.anchor_valid, anchor_mass=dc.anchor_mass)
    return out


class ModelState:
    """A model on one design at one frequency: everything that does not depend on the incident wave, on the device."""

    def __init__(self, pred: dm.Predictor, design: Design, freq_hz: float, freq_idx: int):
        self.pred, self.design, self.freq_hz, self.freq_idx = pred, design, float(freq_hz), int(freq_idx)
        self.batch: dict[str, Any] = {}
        self.h: Any = None
        self.q: Any = None
        self.quad: Any = None
        self.query = False                       # RcsOperator with decoder = query

    def _sync(self) -> None:
        if self.pred.device.startswith("cuda"):
            import torch
            torch.cuda.synchronize()

    def prepare(self, item: dict[str, Any], stage: Callable[[str, float], None], check: Callable[[], None]) -> None:
        """Encoder and per-unknown latents. ``check`` raises if the job was cancelled."""
        import torch
        from rka_surrogate.data import collate, to_device
        m, one = self.pred.model, np.zeros((1, 2), np.float32)
        item = dict(item)
        keys = item.pop("abupt", None)
        n = self.design.n_unknowns
        full = dict(item, design=0, freq_idx=self.freq_idx, freq_hz=self.freq_hz, exc_theta=np.full(1, 90.0, np.float32),
                    exc_phi=np.zeros(1, np.float32), exc_pol=np.zeros(1, np.int64), exc_mask=np.ones(1, bool),
                    exc_id=np.zeros(1, np.int64), sigma=one, F_re=one, F_im=one)
        b = collate([full])
        if keys is not None:
            from rka_surrogate.inference import stack_abupt
            b.update(stack_abupt([keys]))
        with self.pred.lock, torch.no_grad():
            stage("geometry", 0.0)
            self.batch = to_device(b, self.pred.device)
            self.batch["coef_mask"] = torch.ones((1, 1), dtype=torch.bool, device=self.pred.device)
            if not self.pred.abupt:             # RcsOperator asks for the labels' shape instead
                z = torch.zeros((1, 1, n), device=self.pred.device)
                self.batch.update(coef_re=z, coef_im=z)
            self.query = m.cfg.get("decoder") == "query" and not self.pred.abupt
            self.h = m.encode(self.batch, keep_states=True) if self.query else m.encode(self.batch)
            self._sync()
        check()
        if self.pred.abupt:
            step = max(1, int(m.cfg["query_chunk"]))
            parts: dict[str, list[Any]] = {k: [] for k in ("u", "x", "n", "mask")}
            for a in range(0, n, step):
                stage("currents", a / n)
                check()
                with self.pred.lock, torch.no_grad():
                    idx = torch.arange(a, min(n, a + step), device=self.pred.device)[None]
                    r = m.decode_queries(self.batch, self.h, idx)
                    for k, x in parts.items():
                        x.append(r[k])
                    if a % (16 * step) == 0:    # keeps the shown progress honest on a GPU
                        self._sync()
            self.q = {k: torch.cat(x, 1) for k, x in parts.items()}
            self.h = {k: x for k, x in self.h.items() if k != "kv"}
            # the anchors' block inputs are only needed to decode further unknowns: all are decoded
            self.h["hs"] = []
        elif self.query:
            stage("currents", 0.0)
            with self.pred.lock, torch.no_grad():
                self.q = m.decode_queries(self.batch, self.h[1])

    def waves(self, exc: Sequence[tuple[float, float, int]], coefficients: bool) -> tuple[Optional[np.ndarray], np.ndarray]:
        """(coefficients (N,) of the first wave or None, sigma (K, 2) in m^2) for waves (theta, phi, pol index)."""
        import torch
        from rka_surrogate.inference import model_forward
        m, dev, k = self.pred.model, self.pred.device, len(exc)
        b = dict(self.batch,
                 exc_theta=torch.tensor([[e[0] for e in exc]], dtype=torch.float32, device=dev),
                 exc_phi=torch.tensor([[e[1] for e in exc]], dtype=torch.float32, device=dev),
                 exc_pol=torch.tensor([[e[2] for e in exc]], dtype=torch.int64, device=dev),
                 exc_mask=torch.ones((1, k), dtype=torch.bool, device=dev), exc_id=torch.arange(k, device=dev)[None],
                 **{x: torch.zeros((1, k, 2), device=dev) for x in ("sigma", "F_re", "F_im")})
        if not coefficients:
            for x in ("coef_re", "coef_im", "coef_mask"):
                b.pop(x, None)
        with self.pred.lock, torch.no_grad():
            m.encode = lambda _b, keep_states=False: self.h if (keep_states or not self.query) else self.h[0]
            if self.q is not None:
                m.decode_queries = lambda _b, _c, idx=None: self.q
            patched_quad = self.pred.abupt
            if patched_quad:
                if self.quad is None:
                    self.quad = type(m)._quad(m, self.batch, self.batch["rwg_feat"].dtype)
                m._quad = lambda _b, _d, idx=None: self.quad
            try:
                o = model_forward(m, b, return_coefficients=coefficients)
                coef = o["coeff"][0, 0].cpu().numpy().astype(np.complex64) if coefficients else None
                sigma = o["sigma"][0].float().cpu().numpy().astype(np.float64)
            finally:
                del m.encode
                if self.q is not None:
                    del m.decode_queries
                if patched_quad:
                    del m._quad
        return coef, sigma


# ----------------------------------------------------------------------------------------------- jobs
@dataclass(frozen=True)
class Want:
    """The part of a request that may change while its job runs."""
    freq_hz: float
    pol: str
    step_deg: float          # 0: no RCS cut


@dataclass
class Job:
    id: str
    key: str
    family: str
    client: str
    params: np.ndarray
    source: Optional[dict[str, Any]]
    run: Optional[str]
    want: Want
    state: str = "running"                   # running | done | failed | cancelled
    stage: str = "queue"
    fraction: float = 0.0
    error: Optional[str] = None
    ready: bool = False                      # the current can be asked for
    cut_done: int = 0
    cut_total: int = 0
    stages: dict[str, float] = field(default_factory=dict)
    t0: float = field(default_factory=time.perf_counter)
    t_stage: float = field(default_factory=time.perf_counter)
    cancel: threading.Event = field(default_factory=threading.Event)
    thread: Optional[threading.Thread] = None
    domain: Optional[dict[str, Any]] = None  # applicability of the model to this request (demo_domain)

    def enter(self, stage: str, fraction: float = 0.0) -> None:
        now = time.perf_counter()
        if stage != self.stage:
            self.stages[self.stage] = self.stages.get(self.stage, 0.0) + now - self.t_stage
            self.stage, self.t_stage = stage, now
        self.fraction = float(min(1.0, max(0.0, fraction)))

    def check(self) -> None:
        if self.cancel.is_set():
            raise dm.Cancelled()


def cut_angles(lo: float, hi: float, step: float, solved: Sequence[float]) -> list[float]:
    """Angles of an RCS cut in the order of computation: the solved ones first (they can be compared), then the grid from
    coarse to fine, so that the curve covers the whole range early."""
    n = int(round((hi - lo) / step)) if step > 0 else 0
    grid = [round(lo + i * step, 6) for i in range(n + 1)] if step > 0 else []
    order = sorted(range(len(grid)), key=lambda i: (-((i & -i).bit_length() if i else 64), i))
    return list(dict.fromkeys([round(float(x), 6) for x in solved] + [grid[i] for i in order]))


class UavDemo:
    """Shapes, meshes, jobs and finished designs of the UAV families of a ``DemoService``."""

    def __init__(self, svc: dm.DemoService):
        self.svc = svc
        self.shapes = MeshWorker("shape")
        self.meshes = MeshWorker("mesh", nice=5)
        self.lock = threading.Lock()
        self.turn = threading.Lock()                         # one job at a time
        self._building = threading.Lock()                    # one ModelState at a time
        self.designs: OrderedDict[str, Design] = OrderedDict()
        self.states: OrderedDict[tuple, ModelState] = OrderedDict()
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self._latest: dict[tuple[str, str], int] = {}
        self._shape_cache: OrderedDict[tuple, bytes] = OrderedDict()
        self._checked: OrderedDict[tuple, Optional[str]] = OrderedDict()
        self._mesh_rate = 34.0e-6                            # s per triangle of the last real mesh
        self._n = 0
        self._viewers = 0                                    # current requests in progress: the cut makes way

    def close(self) -> None:
        for j in list(self.jobs.values()):
            j.cancel.set()
        self.shapes.stop()
        self.meshes.stop()

    # -- families and parameters ----------------------------------------------------------------------
    def family(self, fid: str) -> dm.Family:
        fam = self.svc.families.get(fid)
        if fam is None or fam.kind != "remesh":
            raise dm.DemoError(f"aile bulunamadı: {fid}", 404)
        return fam

    def vector(self, fam: dm.Family, params: dict[str, float]) -> np.ndarray:
        unknown = sorted(set(params) - set(fam.meta.param_names))
        if unknown:
            raise dm.DemoError(f"bilinmeyen parametre: {', '.join(unknown)}")
        vec = np.array([float(params.get(n, x)) for n, x in zip(fam.meta.param_names, _start(fam))])
        if not np.all(np.isfinite(vec)):
            raise dm.DemoError("parametreler sonlu sayılar olmalı")
        return np.clip(vec, fam.meta.lo, fam.meta.hi)

    def source(self, fam: dm.Family, vec: np.ndarray) -> Optional[dict[str, Any]]:
        """The design of the data set with exactly these parameters."""
        d = fam.nearest(vec)
        return d if d is not None and d["distance"] < 1e-9 else None

    def _row(self, fam: dm.Family, did: str) -> dict[str, Any]:
        for d in fam.designs:
            if d["id"] == did:
                return d
        raise dm.DemoError(f"tasarım bulunamadı: {did}", 404)

    def _problems(self, fam: dm.Family, vec: np.ndarray) -> None:
        from rka_py.geometry.uav import spec_from_params
        p = spec_from_params(dict(zip(fam.meta.param_names, vec))).problems()
        if p:
            raise dm.DemoError(problem_text(p))

    def design_list(self, fid: str, run: Optional[str]) -> dict[str, Any]:
        """The designs to start from, with the split the run trained with."""
        fam = self.family(fid)
        vf = float(((self.svc.run_config(run) if run else {}).get("data") or {}).get("val_fraction") or 0.0)
        names = fam.meta.param_names
        return {"family": fid, "designs": [
            {"id": d["id"], "split": dm.design_split(d["id"], d["split"], vf), "n_unknowns": d.get("n_unknowns", 0),
             "params": dict(zip(names, d["params"]))} for d in sorted(fam.designs, key=lambda d: d["id"])]}

    def results(self, fid: str, did: str) -> dict[str, Any]:
        fam = self.family(fid)
        return solver_results(fam, self._row(fam, did))

    def random(self, fid: str, seed: Optional[int] = None) -> dict[str, float]:
        """Random parameters of the ranges that give a buildable design (about 2 of 3 draws do)."""
        fam = self.family(fid)
        rng = np.random.default_rng(seed)
        for _ in range(500):
            vec = fam.meta.lo + rng.random(fam.meta.lo.size) * (fam.meta.hi - fam.meta.lo)
            vec = np.clip([float(f"{x:.4g}") for x in vec], fam.meta.lo, fam.meta.hi)
            try:
                self._problems(fam, vec)
            except dm.DemoError:
                continue
            return dict(zip(fam.meta.param_names, vec.tolist()))
        raise dm.DemoError(NO_MESH)

    # -- shape while the sliders move ------------------------------------------------------------------
    def _request(self, fam: dm.Family, op: str, vec: np.ndarray, edge: float = 0.0) -> dict[str, Any]:
        r = fam.meta.remesh
        return {"op": op, "params": [float(x) for x in vec], "base_geometry": r["base_geometry"], "scale": r["scale"],
                "mesh_edge_m": r["mesh_edge_m"], "edge_m": edge}

    def _newest(self, worker: MeshWorker, client: str, cancelled: Callable[[], bool], timeout: float,
                call: Callable[[], Any]) -> Any:
        """``call()`` when the worker is free, unless the same client has asked for something newer meanwhile."""
        k = (worker.name, client)
        with self.lock:
            self._n += 1
            ticket = self._latest[k] = self._n
        t0 = time.monotonic()
        while not worker.lock.acquire(timeout=0.03):
            if self._latest.get(k) != ticket or cancelled() or time.monotonic() - t0 > timeout:
                raise dm.Cancelled()
        try:
            if self._latest.get(k) != ticket or cancelled():
                raise dm.Cancelled()
            return call()
        finally:
            worker.lock.release()

    def shape(self, fid: str, params: dict[str, float], client: str = "",
              cancelled: Callable[[], bool] = lambda: False) -> bytes:
        """Coarse mesh for the screen (demo.pack: vertices f32, triangles u32)."""
        t0 = time.perf_counter()
        fam = self.family(fid)
        vec = self.vector(fam, params)
        self._problems(fam, vec)
        k = (fid, tuple(vec))
        hit = self._shape_cache.get(k)
        if hit is None:
            head, v, t = self._newest(self.shapes, client, cancelled, 60.0,
                                      lambda: self.shapes.call(self._request(fam, "shape", vec, SHAPE_EDGE_M), timeout=60.0))
            if not head["ok"]:
                raise dm.DemoError(NO_MESH)
            meta = {"family": fid, "params": dict(zip(fam.meta.param_names, vec.tolist())), "n_vertices": int(v.shape[0]),
                    "n_triangles": int(t.shape[0]), "timings": {"morph_ms": round(head["seconds"] * 1e3, 1),
                                                                "total_ms": round((time.perf_counter() - t0) * 1e3, 1)}}
            hit = dm.pack(meta, [("vertices", v.ravel()), ("triangles", t.astype(np.uint32).ravel())])
            self._shape_cache[k] = hit
            while len(self._shape_cache) > 32:
                self._shape_cache.popitem(last=False)
        return hit

    def check(self, fid: str, params: dict[str, float], client: str = "",
              cancelled: Callable[[], bool] = lambda: False) -> dict[str, Any]:
        """Do the parts form one body? {"ok": True | False | None (not checked: a real mesh is being made), "error"}."""
        fam = self.family(fid)
        vec = self.vector(fam, params)
        self._problems(fam, vec)
        k = (fid, tuple(vec))
        if k not in self._checked and self.source(fam, vec) is None:
            try:
                head = self._newest(self.meshes, client, cancelled, 4.0,
                                    lambda: self.meshes.call(self._request(fam, "check", vec, CHECK_EDGE_M), timeout=60.0))[0]
            except dm.Cancelled:
                return {"ok": None, "error": None}
            self._checked[k] = None if head["ok"] else APART
            while len(self._checked) > 256:
                self._checked.popitem(last=False)
        err = self._checked.get(k)
        return {"ok": err is None, "error": err}

    # -- real mesh and model ---------------------------------------------------------------------------
    @staticmethod
    def design_key(fid: str, vec: np.ndarray) -> str:
        return hashlib.sha1(fid.encode() + np.asarray(vec, "<f8").tobytes(), usedforsecurity=False).hexdigest()[:16]

    def design(self, key: str) -> Design:
        with self.lock:
            d = self.designs.get(key)
            if d is None:
                raise dm.DemoError(GONE, 404)
            self.designs.move_to_end(key)
            return d

    def finished(self, fid: str) -> list[dict[str, Any]]:
        fam = self.family(fid)
        with self.lock:
            ds = [d for d in reversed(self.designs.values()) if d.family == fid]
        return [{"key": d.key, "design": d.id, "n_unknowns": d.n_unknowns, "runs": sorted(d.runs),
                 "params": dict(zip(fam.meta.param_names, d.params.tolist()))} for d in ds]

    def _make_design(self, fam: dm.Family, job: Job) -> Design:
        with self.lock:
            d = self.designs.get(job.key)
            if d is not None:
                self.designs.move_to_end(job.key)
                return d
        t0 = time.perf_counter()
        if job.source is not None:
            job.enter("mesh")
            with h5py.File(job.source["file"], "r") as f:
                v, tri, rwg = design_mesh(f, job.source["id"])
        else:
            n = np.mean([x["n_unknowns"] for x in fam.designs if x.get("n_unknowns")] or [1e6])
            expected = max(2.0, float(n) / 1.5 * self._mesh_rate)
            job.enter("mesh")
            req, stop = self._request(fam, "mesh", job.params), threading.Event()

            def tick() -> None:                                   # Gmsh does not report progress: time against the last mesh
                while not stop.wait(0.2):
                    job.fraction = min(0.97, (time.perf_counter() - job.t_stage) / expected)
            while not self.meshes.lock.acquire(timeout=0.05):
                job.check()
            threading.Thread(target=tick, daemon=True).start()
            try:
                head, v, tri = self.meshes.call(req, job.cancel.is_set)
            finally:
                stop.set()
                self.meshes.lock.release()
            if not head["ok"]:
                log.info("demo: ağ kurulamadı: %s", head.get("error"))
                raise dm.DemoError(APART if head.get("kind") == "apart" else NO_MESH)
            self._mesh_rate = head["seconds"] / max(1, tri.shape[0])
            rwg = None
        job.check()
        if rwg is None:
            dm._surrogate_path()
            from rka_surrogate.rwg import build_rwg_topology       # the solver's numbering and orientation
            rwg = build_rwg_topology(tri)
        d = Design(job.key, job.family, job.params, job.source, v, tri, rwg)
        d.seconds["mesh"] = time.perf_counter() - t0
        with self.lock:
            self.designs[job.key] = d
            while len(self.designs) > KEEP_DESIGNS:
                old, _ = self.designs.popitem(last=False)
                for k in [k for k in self.states if k[0] == old]:
                    del self.states[k]
        return d

    def _frequency(self, fam: dm.Family, source: Optional[dict[str, Any]], freq_hz: float) -> int:
        """Index of the data set frequency that is meant (a design may have its own, slightly shifted ones)."""
        fr = np.asarray((source or {}).get("freqs") or fam.meta.freqs, np.float64)
        return int(np.argmin(np.abs(fr - freq_hz)))

    def _state(self, fam: dm.Family, d: Design, run: str, freq_hz: float, stage: Callable[[str, float], None],
               check: Callable[[], None]) -> ModelState:
        """The model's latents of this design: kept from before, or built (once, also if two requests need them)."""
        k = (d.key, run, float(freq_hz))
        while True:
            with self.lock:
                st = self.states.get(k)
                if st is not None:
                    self.states.move_to_end(k)
                    return st
            if self._building.acquire(timeout=0.05):
                break
            check()
        try:
            return self.states.get(k) or self._build(fam, d, run, k, stage, check)
        finally:
            self._building.release()

    def _build(self, fam: dm.Family, d: Design, run: str, k: tuple, stage: Callable[[str, float], None],
               check: Callable[[], None]) -> ModelState:
        freq_hz = k[2]
        if not self.svc.is_loaded(run):
            stage("model", 0.0)
        pred = self.svc.predictor(run)
        sig = json.dumps(pred.dcfg, sort_keys=True, default=str)
        fi = self._frequency(fam, d.source, freq_hz)
        item = d.items.get(sig)
        if item is None:
            stage("features", 0.0)
            t0 = time.perf_counter()
            item = model_item(d.v, d.tri, d.rwg, pred.dcfg, pred.abupt, d.id or "design")
            d.items[sig] = item
            d.seconds["features"] = time.perf_counter() - t0
            check()
        if pred.abupt:                                            # the draw of anchors belongs to the frequency too
            from rka_surrogate.inference import abupt_item_keys
            if fi:
                item = dict(item, abupt=abupt_item_keys(item["rwg_feat"], pred.dcfg, d.id or "design", fi, 0))
        with self.lock:                                           # room on the device before the new one is built
            while len(self.states) >= KEEP_STATES:
                self.states.popitem(last=False)
        st = ModelState(pred, d, freq_hz, fi)
        st.prepare(item, stage, check)
        with self.lock:
            self.states[k] = st
        return st

    def warm(self, fid: str, run: Optional[str]) -> dict[str, Any]:
        """Starts the mesh processes and loads the model ahead of the first request."""
        self.family(fid)
        self.shapes.warm()
        self.meshes.warm()
        return {"model": {"device": self.svc.predictor(run).device} if run else None}

    def compute(self, fid: str, params: dict[str, float], run: Optional[str], freq_hz: float, pol: str,
                step_deg: float, client: str = "", allow_extrapolation: bool = False) -> Job:
        fam = self.family(fid)
        m = fam.meta
        vec = self.vector(fam, params)
        self.svc.pol_index(fam, pol)
        if not (0.25 * m.freqs.min() <= freq_hz <= 4.0 * m.freqs.max()):
            raise dm.DemoError(f"frekans aile aralığının çok dışında: {freq_hz / 1e9:g} GHz")
        if step_deg and not (0.05 <= step_deg <= 90.0):
            raise dm.DemoError("RCS kesitinin adımı 0,05° ile 90° arasında olmalı")
        src = self.source(fam, vec)
        if src is None:
            self._problems(fam, vec)
            if not run:
                raise dm.DemoError(NO_MODEL)
        if run and not dm.model_match(self.svc.run_config(run), fam, self.svc._fam_of_file, run):
            raise dm.DemoError("Bu model başka bir veri setiyle eğitildi")
        dom = domain(fam, params, freq_hz, run, vec) if run else None
        if dom is not None and dom["status"] == "outside" and not allow_extrapolation:
            raise dm.DemoError(refusal(dom))
        want, key = Want(float(freq_hz), pol, float(step_deg) if run else 0.0), self.design_key(fid, vec)
        with self.lock:
            for j in self.jobs.values():
                if j.client != client or j.state != "running":
                    continue
                if j.key == key and j.run == run and not j.cancel.is_set():
                    j.want = want                                 # the job sees it at its next step
                    j.domain = dom
                    return j
                j.cancel.set()                                    # another design: the old one is no longer wanted
            self._n += 1
            job = Job(f"u{self._n}", key, fid, client, vec, src, run, want)
            job.domain = dom
            self.jobs[job.id] = job
            for old in [k for k, j in self.jobs.items() if j.state != "running"][:-20]:
                del self.jobs[old]
        job.thread = threading.Thread(target=self._run, args=(fam, job), name=f"uav-{job.id}", daemon=True)
        job.thread.start()
        return job

    def _run(self, fam: dm.Family, job: Job) -> None:
        state, err = "done", None
        try:
            while not self.turn.acquire(timeout=0.05):
                job.check()
            try:
                d = self._make_design(fam, job)
                if not job.run:
                    job.ready = True
                else:
                    while True:
                        want = job.want
                        st = self._state(fam, d, job.run, want.freq_hz, job.enter, job.check)
                        d.runs.add(job.run)
                        job.ready = True
                        self._cut(fam, d, st, job, want)
                        with self.lock:                           # a new wish between the last look and the end
                            if job.want == want:
                                job.enter("cut", 1.0)
                                job.state = "done"
                                break
            finally:
                self.turn.release()
        except dm.Cancelled:
            state = "cancelled"
        except dm.DemoError as exc:
            state, err = "failed", str(exc)
        except Exception as exc:  # noqa: BLE001 - shown on the page
            log.exception("demo: hesap durdu")
            state = "failed"
            oom = "out of memory" in str(exc).lower()
            err = ("GPU belleği yetmedi; GPU'yu kullanan başka bir iş varsa bitmesini bekleyin" if oom
                   else f"Hesap yapılamadı: {type(exc).__name__}: {str(exc)[:200]}")
        job.stages[job.stage] = job.stages.get(job.stage, 0.0) + time.perf_counter() - job.t_stage
        job.error, job.state = err, state

    def _cut(self, fam: dm.Family, d: Design, st: ModelState, job: Job, want: Want) -> None:
        """RCS over the angles, in chunks; ends early when the job is cancelled or something else is wanted."""
        if not want.step_deg:
            return
        m, pi = fam.meta, self.svc.pol_index(fam, want.pol)
        solved: list[float] = []
        if d.source is not None:
            fi = self._frequency(fam, d.source, want.freq_hz)
            solved = solver_results(fam, d.source)["results"][fi]["pols"].get(want.pol, {}).get("phi_deg", [])
        have = d.cuts.setdefault((job.run, want.freq_hz, want.pol), {})
        angles = cut_angles(float(m.phi.min()), float(m.phi.max()), want.step_deg, solved)
        todo = [a for a in angles if a not in have]
        job.cut_total, job.cut_done = len(angles), len(angles) - len(todo)
        job.enter("cut", job.cut_done / max(1, len(angles)))
        size = 16 if st.pred.device.startswith("cuda") else 4 if d.n_unknowns < 200_000 else 1
        for a in range(0, len(todo), size):
            job.check()
            while self._viewers and not job.cancel.is_set():      # the angle on the screen goes first
                time.sleep(0.01)
            if job.want != want:
                return
            part = todo[a:a + size]
            _, s = st.waves([(self.theta(fam, x), x, pi) for x in part], False)
            co, cr = dm.dbsm(s[:, pi]), dm.dbsm(s[:, 1 - pi])
            for x, p, q in zip(part, co, cr):
                have[x] = (round(float(p), 3), round(float(q), 3))
            job.cut_done += len(part)
            job.enter("cut", job.cut_done / len(angles))

    def theta(self, fam: dm.Family, phi: float) -> float:
        return self.svc.exc_angles(fam, phi)[0]

    def job(self, jid: str) -> Job:
        j = self.jobs.get(jid)
        if j is None:
            raise dm.DemoError("Bu hesap bulunamadı; yeniden başlatın", 404)
        return j

    def status(self, j: Job) -> dict[str, Any]:
        d = self.designs.get(j.key)
        cut = None
        pts = d.cuts.get((j.run, j.want.freq_hz, j.want.pol)) if d is not None and j.run else None
        if pts:
            p = sorted(dict(pts).items())
            cut = {"phi_deg": [x for x, _ in p], "co_dbsm": [y[0] for _, y in p], "cross_dbsm": [y[1] for _, y in p],
                   "frequency_hz": j.want.freq_hz, "pol": j.want.pol, "done": j.cut_done, "total": j.cut_total}
        now = time.perf_counter()
        stages = dict(j.stages)
        if j.state == "running":
            stages[j.stage] = stages.get(j.stage, 0.0) + now - j.t_stage
        return {"id": j.id, "key": j.key, "family": j.family, "design": j.source["id"] if j.source else None, "model": j.run,
                "state": j.state, "stage": j.stage, "fraction": round(j.fraction, 4), "error": j.error, "ready": j.ready,
                "n_unknowns": d.n_unknowns if d else None, "n_triangles": int(d.tri.shape[0]) if d else None,
                "stages": {k: round(x, 2) for k, x in stages.items()}, "cut": cut, "domain": j.domain}

    def mesh(self, key: str) -> bytes:
        return self.design(key).mesh_payload()

    # -- one incident wave on a finished design ----------------------------------------------------------
    def current(self, key: str, run: Optional[str], freq_hz: float, phi: float, pol: str, reference: bool = True,
                cancelled: Callable[[], bool] = lambda: False, allow_extrapolation: bool = False) -> bytes:
        t_all = time.perf_counter()
        d = self.design(key)
        fam = self.family(d.family)
        pi = self.svc.pol_index(fam, pol)
        theta, phi = self.theta(fam, phi), float(phi)
        dom = domain(fam, {}, freq_hz, run, d.params) if run else None
        if dom is not None and dom["status"] == "outside" and not allow_extrapolation:
            raise dm.DemoError(refusal(dom))
        meta: dict[str, Any] = {"key": key, "family": fam.id, "design": d.id, "frequency_hz": float(freq_hz),
                                "theta_deg": theta, "phi_deg": phi, "pol": pol, "n_triangles": int(d.tri.shape[0]),
                                "model": None, "current": None, "sigma_dbsm": None, "reference": None, "diff": None,
                                "domain": dom}
        arrays: list[tuple[str, np.ndarray]] = []
        times: dict[str, Any] = {}
        j_model = coef = None

        def check() -> None:
            if cancelled():
                raise dm.Cancelled()

        def wave(theta_deg: float, unit: dict[str, float]) -> dict[str, Any]:
            return dict(unit, unit="A/m", theta_deg=theta_deg, phi_deg=phi, pol=pol)

        if run:
            if run not in d.runs:
                raise dm.DemoError(GONE, 404)
            st = self._state(fam, d, run, freq_hz, lambda *_: None, check)
            check()
            t0 = time.perf_counter()
            with self.lock:
                self._viewers += 1
            try:
                coef, sigma = st.waves([(theta, phi, pi)], True)
            finally:
                with self.lock:
                    self._viewers -= 1
            times["model_ms"] = (time.perf_counter() - t0) * 1e3
            j_model = d.currents(coef)
            q, mx, mn = dm.compact_current(np.sqrt((np.abs(j_model) ** 2).sum(1)))
            arrays.append(("current", q))
            meta.update(current=wave(theta, {"max": mx, "min": mn}), sigma_dbsm=dm.finite_list(dm.dbsm(sigma[:1, pi]))[0],
                        model={"path": run, "name": Path(run).name, "device": st.pred.device, "arch": st.pred.arch})
        if reference and d.source is not None:
            t0 = time.perf_counter()
            check()
            sol = self._solution(fam, d, freq_hz, phi, pi)
            if sol is not None:
                c_ref, sig = sol
                j_ref = d.currents(c_ref)
                q, mx, mn = dm.compact_current(np.sqrt((np.abs(j_ref) ** 2).sum(1)))
                arrays.append(("ref_current", q))
                meta["reference"] = {"design": d.id, "split": d.source["split"], "sigma_dbsm": sig,
                                     "current": wave(theta, {"max": mx, "min": mn})}
                if j_model is not None:
                    dm2 = (np.abs(j_model - j_ref) ** 2).sum(1)
                    den = float((d.area * (np.abs(j_ref) ** 2).sum(1)).sum())
                    q, mx, mn = dm.compact_current(np.sqrt(dm2))
                    arrays.append(("diff_current", q))
                    meta["diff"] = {"available": True, "reason": None, "max": mx, "min": mn, "unit": "A/m", "phi_deg": phi,
                                    "rel_l2": float(np.sqrt((d.area * dm2).sum() / den)) if den > 0 else None,
                                    "coef_rel_l2": float(np.linalg.norm(coef - c_ref) / max(np.linalg.norm(c_ref), 1e-300))}
            times["reference_ms"] = (time.perf_counter() - t0) * 1e3
        times["total_ms"] = (time.perf_counter() - t_all) * 1e3
        meta["timings"] = {k: round(x, 1) for k, x in times.items()}
        return dm.pack(meta, arrays)

    def _solution(self, fam: dm.Family, d: Design, freq_hz: float, phi: float, pi: int
                  ) -> Optional[tuple[np.ndarray, Optional[float]]]:
        """(coefficients, co-polar RCS in dBsm) the solver stored for this very wave, None if it was not solved."""
        m, npol = fam.meta, len(fam.meta.pols)
        ia = int(np.argmin(np.abs(m.phi - phi)))
        fi = self._frequency(fam, d.source, freq_hz)
        if abs(float(m.phi[ia]) - phi) > 1e-3:
            return None
        with h5py.File(d.source["file"], "r") as f:
            g = f["designs"][d.source["id"]]
            freqs = np.asarray(g.attrs["frequencies_hz"], np.float64) if "frequencies_hz" in g.attrs else m.freqs
            if abs(freqs[fi] - freq_hz) > 1e-6 * freq_hz or "coeff_exc_index" not in g:
                return None
            if not _solved(g, freqs.size, m.phi.size, npol)[fi, ia, pi]:
                return None
            slot = np.flatnonzero(np.asarray(g["coeff_exc_index"], np.int64) == ia * npol + pi)
            if not slot.size:
                return None
            c = np.asarray(g["coeff_re"][fi, int(slot[0])], np.float32) + 1j * np.asarray(g["coeff_im"][fi, int(slot[0])], np.float32)
            s = float(np.asarray(g["sigma_m2"][fi]).reshape(m.phi.size, npol, 2)[ia, pi, pi])
        if not np.all(np.isfinite(c)) or not np.any(c):
            return None
        return c.astype(np.complex64), dm.finite_list(dm.dbsm(np.array([s])))[0]


_LOCK = threading.Lock()


def get_uav(svc: dm.DemoService) -> UavDemo:
    with _LOCK:
        u = getattr(svc, "_uav", None)
        if u is None:
            u = svc._uav = UavDemo(svc)
        return u


def close_uav(settings) -> None:
    """Server shutdown."""
    svc = dm._SERVICES.get(dm.service_key(settings))
    if svc is not None and getattr(svc, "_uav", None) is not None:
        svc._uav.close()
