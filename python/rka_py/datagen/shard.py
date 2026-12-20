"""Surrogate-dataset shards (docs/contracts/surrogate_dataset.md): writer, merge-aware reader.

Writer (:class:`ShardWriter`)
    * one file per array task, APPEND-ONLY and RESUMABLE: ``has_design(id)`` tells whether a design is already
      complete in the file (a group without ``status`` is an interrupted write and is rewritten);
    * ``/topology`` is written once, from the first design that carries one; every later design is verified
      against it (triangles + RWG ordering identical) and, if it differs, keeps its own
      ``/designs/<id>/triangles`` + ``rwg/*`` (the contract allows both).
    * label datasets are full size, ``NaN`` (float) / ``-1`` (iterations) / ``0`` (label_mask) where an
      excitation of a frequency was not simulated.

Reader (:class:`ShardSet`)
    * ``ShardSet(paths).read_design(id)`` merges the groups of one design that live in several shards
      (selection rounds): order = (shard ``round`` attr, file name); for every (frequency, excitation) with
      ``label_mask = 1`` the LATEST group wins; coefficients are united over ``coeff_exc_index``; the design is
      ``ok`` if any group is ``ok``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import h5py
import numpy as np

from .profiles import Profile

FORMAT = "rka-surrogate"
FORMAT_VERSION = 1
GENERATOR_VERSION = "rka-datagen 0.2"
RWG_KEYS = ("edge_v0", "edge_v1", "tri_plus", "tri_minus", "vert_plus", "vert_minus")

__all__ = ["DesignRecord", "ShardWriter", "ShardSet", "MergedDesign", "RWG_KEYS", "merge_shards"]


@dataclass
class DesignRecord:
    """Everything the shard stores for one design (arrays are full size, NaN where not simulated)."""
    design_id: str
    params: np.ndarray
    split: str
    status: str = "ok"                       # "ok" | "failed"
    reason: str = ""
    round: int = 0
    n_unknowns: int = 0
    solver_method: str = ""
    mesh_quality: dict[str, Any] = field(default_factory=dict)
    vertices: Optional[np.ndarray] = None    # (Nv, 3) the mesh that was solved
    triangles: Optional[np.ndarray] = None   # (Nt, 3) solved triangles
    rwg: Optional[dict[str, np.ndarray]] = None
    sigma: Optional[np.ndarray] = None       # (Nf, Na, Np, 2) f32
    ff_re: Optional[np.ndarray] = None
    ff_im: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None        # (Nf, Na*Np) u8
    t_exc: Optional[np.ndarray] = None       # (Nf, Na*Np) f32 per-excitation solve seconds
    setup_seconds: Optional[np.ndarray] = None   # (Nf,) f32
    solve_seconds: Optional[np.ndarray] = None   # (Nf,) f64 wall of the solver runs of a frequency
    max_rel_residual: Optional[np.ndarray] = None  # (Nf,) f64
    n_iterations: Optional[np.ndarray] = None    # (Nf, Na*Np) i32, -1 = not simulated
    coeff_exc_index: Optional[np.ndarray] = None   # (Nc,) i32
    coeff_loader: Optional[Callable[[int, int], Optional[np.ndarray]]] = None  # (fi, global exc) -> complex (N,)
    extra_attrs: dict[str, Any] = field(default_factory=dict)


def _topo_equal(tri_a: np.ndarray, rwg_a: Optional[dict], tri_b: np.ndarray, rwg_b: Optional[dict]) -> bool:
    if tri_a.shape != tri_b.shape or not np.array_equal(tri_a, tri_b):
        return False
    if (rwg_a is None) != (rwg_b is None):
        return False
    if rwg_a is None:
        return True
    return all(np.array_equal(rwg_a[k], rwg_b[k]) for k in RWG_KEYS)


# A shard holds at least one design mesh once anything was written: a file this small that HDF5 cannot open was cut
# off while being created (job killed / cancelled at start) and holds no data.
TRUNCATED_MAX_BYTES = 64 * 1024


def _set_aside_truncated(path: Path) -> Optional[Path]:
    """Rename an unreadable, (nearly) empty shard to <name>.truncated-<time> so that the task starts it afresh.

    The finished solver runs of its designs stay in the work directory, so nothing is recomputed. A larger unreadable
    file is left alone (the open fails with the HDF5 error) because it may hold designs worth recovering by hand."""
    if not path.is_file() or path.stat().st_size > TRUNCATED_MAX_BYTES:
        return None
    try:
        with h5py.File(path, "r"):
            return None
    except BlockingIOError:
        return None                                  # locked by a reader: a valid file
    except OSError:
        dst = path.with_name(f"{path.name}.truncated-{time.strftime('%Y%m%dT%H%M%S')}")
        path.rename(dst)
        print(f"{path}: truncated / unreadable ({dst.stat().st_size} bytes, no data) -> moved to {dst.name}, "
              f"starting the shard afresh", flush=True)
        return dst


class ShardWriter:
    """Append-only shard file."""

    def __init__(self, path: str | Path, profile: Profile, *, round_index: int = 0, manifest_seed: int = 0,
                 param_names: Iterable[str] | None = None, param_lo=None, param_hi=None):
        from ..geometry.families import params_of

        PARAMS = params_of(profile.base_geometry)

        self.path = Path(path)
        self.profile = profile
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _set_aside_truncated(self.path)
        new = not self.path.exists()
        # a reader (status.sh / inspect) may hold the file lock for a moment: retry instead of failing the task
        for attempt in range(30):
            try:
                self.f = h5py.File(self.path, "a")
                break
            except BlockingIOError:
                if attempt == 29:
                    raise
                time.sleep(2.0)
        self._topo: Optional[tuple[np.ndarray, Optional[dict]]] = None
        if new or "format" not in self.f.attrs:
            names = list(param_names or [p.name for p in PARAMS])
            lo = np.asarray(param_lo if param_lo is not None else [p.lo for p in PARAMS], dtype=np.float64)
            hi = np.asarray(param_hi if param_hi is not None else [p.hi for p in PARAMS], dtype=np.float64)
            th, ph = profile.excitation_angles()
            a = self.f.attrs
            a["format"] = FORMAT
            a["format_version"] = FORMAT_VERSION
            a["family"] = profile.family
            a["base_geometry"] = profile.base_geometry
            a["param_names"] = np.array(names, dtype="S")
            a["param_lo"] = lo
            a["param_hi"] = hi
            a["frequencies_hz"] = np.asarray(profile.frequencies_hz, dtype=np.float64)
            a["theta_deg"] = th
            a["phi_deg"] = ph
            a["polarizations"] = np.array(profile.polarizations, dtype="S")
            a["generator_version"] = GENERATOR_VERSION
            a["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            # additive (backward compatible) attributes
            a["profile_name"] = profile.name
            a["profile_json"] = json.dumps(profile.to_dict())
            a["coeff_every"] = int(profile.coeff_every)
            a["round"] = int(round_index)
            a["seed"] = int(manifest_seed)
        else:
            if str(self.f.attrs.get("family", "")) != profile.family:
                raise ValueError(f"{self.path}: shard belongs to family {self.f.attrs.get('family')!r}")
        if "topology" in self.f:
            g = self.f["topology"]
            rwg = {k: g["rwg"][k][()] for k in RWG_KEYS} if "rwg" in g else None
            self._topo = (g["triangles"][()], rwg)

    # -- bookkeeping ---------------------------------------------------------
    def close(self) -> None:
        if self.f:
            self.f.close()

    def __enter__(self) -> "ShardWriter":
        return self

    def __exit__(self, *a: Any) -> None:
        self.close()

    def has_design(self, design_id: str) -> bool:
        g = self.f.get(f"designs/{design_id}")
        return g is not None and "status" in g.attrs

    def design_ids(self) -> list[str]:
        return list(self.f["designs"].keys()) if "designs" in self.f else []

    # -- writing ---------------------------------------------------------------
    def _write_topology(self, tri: np.ndarray, rwg: Optional[dict]) -> None:
        g = self.f.require_group("topology")
        g.create_dataset("triangles", data=np.asarray(tri, dtype=np.int32))
        if rwg is not None:
            r = g.create_group("rwg")
            for k in RWG_KEYS:
                r.create_dataset(k, data=np.asarray(rwg[k], dtype=np.int32))
        self._topo = (np.asarray(tri, dtype=np.int32), rwg)

    def write_design(self, rec: DesignRecord) -> str:
        """Write (or replace an interrupted write of) one design; returns ``"shared"`` / ``"own"`` topology."""
        name = f"designs/{rec.design_id}"
        if name in self.f:
            if "status" in self.f[name].attrs:
                raise ValueError(f"design {rec.design_id} already in {self.path} (append-only)")
            del self.f[name]                                 # interrupted earlier write
        g = self.f.create_group(name)
        g.attrs["writing"] = 1
        g.attrs["params"] = np.asarray(rec.params, dtype=np.float64)
        g.attrs["split"] = rec.split
        g.attrs["round"] = int(rec.round)
        topo = "shared"
        if rec.status == "ok":
            tri = np.asarray(rec.triangles, dtype=np.int32)
            if self._topo is None and rec.rwg is not None:
                self._write_topology(tri, rec.rwg)
            elif self._topo is None and rec.rwg is None and "topology" not in self.f:
                self._write_topology(tri, None)              # old solver without save_rwg: triangles only
            if not _topo_equal(self._topo[0], self._topo[1], tri, rec.rwg):
                topo = "own"
                g.create_dataset("triangles", data=tri)
                if rec.rwg is not None:
                    r = g.create_group("rwg")
                    for k in RWG_KEYS:
                        r.create_dataset(k, data=np.asarray(rec.rwg[k], dtype=np.int32))
            Nf, Na, Np, _ = rec.sigma.shape
            g.create_dataset("vertices", data=np.asarray(rec.vertices, dtype=np.float32))
            for nm, arr in (("sigma_m2", rec.sigma), ("far_field_re", rec.ff_re), ("far_field_im", rec.ff_im)):
                g.create_dataset(nm, data=np.asarray(arr, dtype=np.float32), compression="gzip", compression_opts=1,
                                 shuffle=True)
            g.create_dataset("label_mask", data=np.asarray(rec.mask, dtype=np.uint8), compression="gzip")
            g.create_dataset("solve_seconds_per_exc", data=np.asarray(rec.t_exc, dtype=np.float32))
            g.create_dataset("setup_seconds", data=np.asarray(rec.setup_seconds, dtype=np.float32))
            g.create_dataset("n_iterations", data=np.asarray(rec.n_iterations, dtype=np.int32))
            cidx = np.asarray(rec.coeff_exc_index if rec.coeff_exc_index is not None else [], dtype=np.int32)
            g.create_dataset("coeff_exc_index", data=cidx)
            n = int(rec.n_unknowns)
            nc = int(cidx.size)
            kw = dict(shape=(Nf, nc, n), dtype=np.float32, fillvalue=np.nan,
                      chunks=(1, 1, n) if nc and n else None)
            cre = g.create_dataset("coeff_re", **kw)
            cim = g.create_dataset("coeff_im", **kw)
            if nc and rec.coeff_loader is not None:
                for fi in range(Nf):
                    for k, e in enumerate(cidx.tolist()):
                        if not rec.mask[fi, e]:
                            continue
                        c = rec.coeff_loader(fi, e)
                        if c is None:
                            continue
                        cre[fi, k, :] = c.real.astype(np.float32)
                        cim[fi, k, :] = c.imag.astype(np.float32)
            g.attrs["n_unknowns"] = n
            g.attrs["solver_method"] = rec.solver_method
            g.attrs["solve_seconds"] = np.asarray(rec.solve_seconds, dtype=np.float64)
            g.attrs["max_rel_residual"] = np.asarray(rec.max_rel_residual, dtype=np.float64)
        g.attrs["mesh_quality"] = json.dumps(rec.mesh_quality, default=float)
        g.attrs["topology"] = topo
        if rec.reason:
            g.attrs["reason"] = rec.reason
        for k, v in rec.extra_attrs.items():
            g.attrs[k] = v
        g.attrs["status"] = rec.status
        del g.attrs["writing"]
        self.f.flush()
        return topo


# ---------------------------------------------------------------------------------------------
# reader / merger
# ---------------------------------------------------------------------------------------------
@dataclass
class MergedDesign:
    design_id: str
    params: np.ndarray
    split: str
    status: str
    n_unknowns: int = 0
    vertices: Optional[np.ndarray] = None
    triangles: Optional[np.ndarray] = None
    rwg: Optional[dict[str, np.ndarray]] = None
    sigma: Optional[np.ndarray] = None
    far_field: Optional[np.ndarray] = None          # complex64 (Nf, Na, Np, 2)
    mask: Optional[np.ndarray] = None
    t_exc: Optional[np.ndarray] = None
    setup_seconds: Optional[np.ndarray] = None
    n_iterations: Optional[np.ndarray] = None
    coeff_exc_index: Optional[np.ndarray] = None
    coeff: Optional[np.ndarray] = None              # complex64 (Nf, Nc, N), NaN where missing
    solve_seconds: Optional[np.ndarray] = None      # (Nf,) summed over groups
    max_rel_residual: Optional[np.ndarray] = None   # (Nf,) max over groups
    solver_method: str = ""
    n_groups: int = 0
    mesh_quality: dict[str, Any] = field(default_factory=dict)
    extra_attrs: dict[str, Any] = field(default_factory=dict)   # KEEP_ATTRS of the first ok group


KEEP_ATTRS = ("frequencies_hz", "coeff_offset", "peak_memory_bytes", "solver_vertex_dev_m")


class ShardSet:
    """A set of shard files of one family (glob them and pass the list)."""

    def __init__(self, paths: Iterable[str | Path]):
        self.paths = sorted(Path(p) for p in paths)
        if not self.paths:
            raise ValueError("no shard files")
        self.files = [h5py.File(p, "r") for p in self.paths]
        for f in self.files:
            if f.attrs.get("format") not in ("rka-surrogate", b"rka-surrogate"):
                raise ValueError("not a surrogate shard")
        a0 = self.files[0].attrs
        for p, f in zip(self.paths, self.files):
            for k in ("frequencies_hz", "phi_deg"):
                if not np.array_equal(np.asarray(f.attrs[k]), np.asarray(a0[k])):
                    raise ValueError(f"{p}: {k} differs from the first shard")
        # merge order: (round, file name); stable
        order = sorted(range(len(self.files)), key=lambda i: (int(self.files[i].attrs.get("round", 0)), str(self.paths[i])))
        self._order = order
        self.attrs = dict(a0)
        self.index: dict[str, list[int]] = {}
        for i in order:
            f = self.files[i]
            for did, g in (f["designs"].items() if "designs" in f else []):
                if "status" in g.attrs:
                    self.index.setdefault(did, []).append(i)

    def close(self) -> None:
        for f in self.files:
            f.close()

    def __enter__(self) -> "ShardSet":
        return self

    def __exit__(self, *a: Any) -> None:
        self.close()

    def design_ids(self) -> list[str]:
        return sorted(self.index)

    def _topology(self, f: h5py.File, g: h5py.Group):
        src = g if "triangles" in g else f["topology"]
        tri = src["triangles"][()]
        rwg = {k: src["rwg"][k][()] for k in RWG_KEYS} if "rwg" in src else None
        return tri, rwg

    def read_design(self, design_id: str, with_coeff: bool = False) -> MergedDesign:
        """Merge every group of ``design_id`` (later groups override earlier ones on labelled entries)."""
        groups = [(self.files[i], self.files[i][f"designs/{design_id}"]) for i in self.index[design_id]]
        ok = [(f, g) for f, g in groups if g.attrs["status"] in ("ok", b"ok")]
        g0 = groups[0][1]
        md = MergedDesign(design_id, np.asarray(g0.attrs["params"]), str(g0.attrs["split"]),
                          "ok" if ok else "failed", n_groups=len(groups))
        if not ok:
            return md
        f_first, g_first = ok[0]
        md.n_unknowns = int(g_first.attrs["n_unknowns"])
        md.vertices = g_first["vertices"][()]
        md.triangles, md.rwg = self._topology(f_first, g_first)
        md.mesh_quality = json.loads(str(g_first.attrs.get("mesh_quality", "{}")))
        md.extra_attrs = {k: g_first.attrs[k] for k in KEEP_ATTRS if k in g_first.attrs}
        sig = np.full(g_first["sigma_m2"].shape, np.nan, dtype=np.float32)
        ffr, ffi = sig.copy(), sig.copy()
        mask = np.zeros(g_first["label_mask"].shape, dtype=np.uint8)
        texc = np.full(mask.shape, np.nan, dtype=np.float32)
        nit = np.full(mask.shape, -1, dtype=np.int32)
        setup = np.full(mask.shape[0], np.nan, dtype=np.float32)
        wall = np.zeros(mask.shape[0])
        rmax = np.full(mask.shape[0], np.nan)
        Nf, Na, Np, _ = sig.shape
        for f, g in ok:
            m = g["label_mask"][()].astype(bool)               # (Nf, Na*Np)
            m4 = m.reshape(Nf, Na, Np)[..., None]
            for dst, name in ((sig, "sigma_m2"), (ffr, "far_field_re"), (ffi, "far_field_im")):
                src = g[name][()]
                np.copyto(dst, src, where=np.broadcast_to(m4, dst.shape))
            mask[m] = 1
            texc[m] = g["solve_seconds_per_exc"][()][m]
            nit[m] = g["n_iterations"][()][m]
            s = g["setup_seconds"][()]
            setup = np.where(np.isfinite(s), s, setup)
            wall += np.nan_to_num(np.asarray(g.attrs["solve_seconds"], dtype=float))
            rmax = np.fmax(rmax, np.asarray(g.attrs["max_rel_residual"], dtype=float))
        md.sigma, md.far_field = sig, ffr + 1j * ffi
        md.far_field = md.far_field.astype(np.complex64)
        md.mask, md.t_exc, md.setup_seconds, md.n_iterations = mask, texc, setup, nit
        md.solve_seconds, md.max_rel_residual = wall, rmax
        md.solver_method = str(g_first.attrs.get("solver_method", ""))
        cidx = sorted({int(e) for _, g in ok for e in g["coeff_exc_index"][()]})
        md.coeff_exc_index = np.asarray(cidx, dtype=np.int32)
        if with_coeff and cidx:
            co = np.full((Nf, len(cidx), md.n_unknowns), np.nan + 0j, dtype=np.complex64)
            for f, g in ok:
                for k, e in enumerate(g["coeff_exc_index"][()].tolist()):
                    j = cidx.index(int(e))
                    re, im = g["coeff_re"][:, k, :], g["coeff_im"][:, k, :]
                    have = np.isfinite(re[:, 0]) if re.shape[1] else np.zeros(Nf, bool)
                    co[have, j, :] = (re + 1j * im)[have]
            md.coeff = co
        return md


def merge_shards(paths: Iterable[str | Path], out: str | Path, profile: Profile | None = None) -> dict[str, int]:
    """Write ONE shard holding every design of ``paths`` with the merged labels (see :class:`ShardSet`)."""
    ss = ShardSet(paths)
    try:
        prof = profile or Profile.from_dict(json.loads(_s(ss.attrs["profile_json"])))
        counts = {"ok": 0, "failed": 0}
        with ShardWriter(out, prof, round_index=0) as w:
            for did in ss.design_ids():
                if w.has_design(did):
                    continue
                md = ss.read_design(did, with_coeff=True)
                if md.status != "ok":
                    w.write_design(DesignRecord(did, md.params, md.split, status="failed", reason="failed in every shard"))
                    counts["failed"] += 1
                    continue
                co, cidx = md.coeff, md.coeff_exc_index
                loader = None
                if co is not None and cidx is not None and len(cidx):
                    pos = {int(e): k for k, e in enumerate(cidx)}
                    loader = lambda fi, e, co=co, pos=pos: (None if not np.isfinite(co[fi, pos[e], 0]) else co[fi, pos[e]])  # noqa: E731
                rec = DesignRecord(did, md.params, md.split, "ok", n_unknowns=md.n_unknowns,
                                   solver_method=md.solver_method, mesh_quality=md.mesh_quality, vertices=md.vertices,
                                   triangles=md.triangles, rwg=md.rwg, sigma=md.sigma, ff_re=md.far_field.real,
                                   ff_im=md.far_field.imag, mask=md.mask, t_exc=md.t_exc, setup_seconds=md.setup_seconds,
                                   solve_seconds=md.solve_seconds, max_rel_residual=md.max_rel_residual,
                                   n_iterations=md.n_iterations, coeff_exc_index=cidx, coeff_loader=loader,
                                   extra_attrs=dict(md.extra_attrs))
                w.write_design(rec)
                counts["ok"] += 1
        return counts
    finally:
        ss.close()


def _s(x: Any) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)
