"""Reader / writer for the ``rka-result`` HDF5 format (docs/contracts/result_hdf5.md).

``ResultFile`` accesses the file lazily (datasets are read on demand).
``write_result`` produces a fully contract-compliant file; it is used by the mock
solver and by tests (the C++ core writes the same format independently).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import h5py
import numpy as np
from scipy import constants

FORMAT = "rka-result"
FORMAT_VERSION = 1
DBSM_FLOOR = -400.0
POLS = ("theta", "phi")
DEFAULT_TOL = 1e-3   # solver.tol of a job file that names none (docs/contracts/solver_cli.md)
# attributes of /meta that say where a result comes from; absent in files of older solvers
PROVENANCE_KEYS = ("git_commit", "git_dirty", "compiler", "build_flags", "created_at", "mesh_sha256", "threads", "tolerance")


def sigma_to_dbsm(sigma: Any) -> np.ndarray:
    """dBsm = 10 log10(sigma / 1 m^2), floored at -400 dBsm (sigma = 0)."""
    s = np.asarray(sigma, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(np.where(s > 0, s, 1.0))
    db = np.where(s > 0, db, DBSM_FLOOR)
    return np.maximum(db, DBSM_FLOOR)


def _py(v: Any) -> Any:
    """Convert h5py attribute values into plain Python types."""
    if isinstance(v, bytes):
        return v.decode("utf-8")
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


class ResultFile:
    """Lazy reader for a result HDF5 file. Use as a context manager or call close()."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._f = h5py.File(self.path, "r")
        fmt = _py(self._f.attrs.get("format", ""))
        if fmt != FORMAT:
            self._f.close()
            raise ValueError(f"{self.path.name}: bilinmeyen sonuç dosyası biçimi ({fmt!r})")
        self.format_version = int(_py(self._f.attrs.get("format_version", 0)))
        self.solver_version = str(_py(self._f.attrs.get("solver_version", "")))

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        if self._f:
            self._f.close()

    def __enter__(self) -> "ResultFile":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- meta ----------------------------------------------------------------
    @property
    def meta(self) -> dict[str, Any]:
        return {k: _py(v) for k, v in self._f["meta"].attrs.items()}

    @property
    def config(self) -> dict[str, Any]:
        txt = self.meta.get("config_json", "")
        return json.loads(txt) if txt else {}

    @property
    def mode(self) -> str:
        return str(self.meta["mode"])

    @property
    def frequency_hz(self) -> float:
        return float(self.meta["frequency_hz"])

    # -- mesh ----------------------------------------------------------------
    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return (np.asarray(self._f["mesh/vertices"], dtype=np.float64),
                np.asarray(self._f["mesh/triangles"], dtype=np.int32))

    @property
    def n_triangles(self) -> int:
        return int(self._f["mesh/triangles"].shape[0])

    # -- excitations ---------------------------------------------------------
    @property
    def theta_deg(self) -> np.ndarray:
        return np.asarray(self._f["excitations/theta_deg"], dtype=np.float64)

    @property
    def phi_deg(self) -> np.ndarray:
        return np.asarray(self._f["excitations/phi_deg"], dtype=np.float64)

    @property
    def polarizations(self) -> list[str]:
        ds = self._f["excitations/polarizations"]
        return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in ds[()]]

    @property
    def n_angles(self) -> int:
        return int(self._f["excitations/theta_deg"].shape[0])

    @property
    def n_excitations(self) -> int:
        return self.n_angles * len(self.polarizations)

    def excitation_info(self, index: int) -> dict[str, Any]:
        """Excitation e = i_angle * n_pol + i_pol."""
        pols = self.polarizations
        n_pol = len(pols)
        if not 0 <= index < self.n_angles * n_pol:
            raise IndexError(f"excitation {index} aralık dışı")
        ia, ip = divmod(index, n_pol)
        return {"index": index, "angle_index": ia, "theta_deg": float(self.theta_deg[ia]),
                "phi_deg": float(self.phi_deg[ia]), "polarization": pols[ip]}

    # -- rcs -----------------------------------------------------------------
    def sigma_m2(self) -> np.ndarray:
        """mono: (Na, Np, 2); bistatic: (Na, Np, No, 2)."""
        return np.asarray(self._f["rcs/sigma_m2"], dtype=np.float64)

    def far_field(self) -> np.ndarray:
        """Complex far-field F_p (same shape as sigma_m2)."""
        return (np.asarray(self._f["rcs/far_field_re"], dtype=np.float64)
                + 1j * np.asarray(self._f["rcs/far_field_im"], dtype=np.float64))

    def obs_angles(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if "rcs/obs_theta_deg" not in self._f:
            return None
        return (np.asarray(self._f["rcs/obs_theta_deg"], dtype=np.float64),
                np.asarray(self._f["rcs/obs_phi_deg"], dtype=np.float64))

    # -- convergence ---------------------------------------------------------
    def iterations(self) -> np.ndarray:
        return np.asarray(self._f["convergence/iterations"], dtype=np.int32)

    def residuals(self, index: int) -> np.ndarray:
        offs = self._f["convergence/offsets"]
        a, b = int(offs[index]), int(offs[index + 1])
        return np.asarray(self._f["convergence/residuals"][a:b], dtype=np.float64)

    def convergence(self, indices: Optional[Sequence[int]] = None) -> list[dict[str, Any]]:
        its = self.iterations()
        idx = range(len(its)) if indices is None else indices
        out = []
        for e in idx:
            info = self.excitation_info(int(e))
            out.append({"index": int(e), "theta_deg": info["theta_deg"], "phi_deg": info["phi_deg"],
                        "polarization": info["polarization"], "iterations": int(its[e]),
                        "residuals": self.residuals(int(e)).tolist()})
        return out

    @property
    def tolerance(self) -> float:
        """Relative residual the excitations had to reach: /meta ``tolerance``, else job.json ``solver.tol``."""
        v = self.meta.get("tolerance")
        if v is None:
            try:
                v = self.config.get("solver", {}).get("tol", DEFAULT_TOL)
            except (ValueError, AttributeError):
                v = DEFAULT_TOL
        return float(v)

    def convergence_status(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """(converged (Ne,) bool, last relative residual (Ne,)), or None if the file holds no residual history.

        The solver's own flag (/convergence/converged) is used when the file has it; older files are judged by
        their last residual against ``tolerance``. An excitation without any residual counts as converged."""
        if "convergence/offsets" not in self._f:
            return None
        offs = np.asarray(self._f["convergence/offsets"], dtype=np.int64)
        res = np.asarray(self._f["convergence/residuals"], dtype=np.float64)
        n = offs.size - 1
        has = offs[1:] > offs[:-1]
        last = np.full(n, np.nan)
        last[has] = res[offs[1:][has] - 1]
        if "convergence/converged" in self._f:
            ok = np.asarray(self._f["convergence/converged"]).astype(bool).ravel()
            if ok.size == n:
                return ok, last
        with np.errstate(invalid="ignore"):
            ok = ~has | (last <= self.tolerance * (1.0 + 1e-9))
        return ok, last

    def fallback_from(self) -> Optional[int]:
        """First excitation that needed the solver's second preconditioner; None if there was none (or an old file)."""
        v = self._f["convergence"].attrs.get("fallback_from_excitation") if "convergence" in self._f else None
        return None if v is None else int(v)

    def provenance(self) -> dict[str, Any]:
        """Where the result comes from; a value the file does not hold is None (shown as "unknown")."""
        m = self.meta
        out: dict[str, Any] = {"solver_version": self.solver_version or None}
        out.update({k: m.get(k) for k in PROVENANCE_KEYS})
        return out

    # -- currents ------------------------------------------------------------
    def available_currents(self) -> list[int]:
        if "currents/excitation_index" not in self._f:
            return []
        return [int(x) for x in self._f["currents/excitation_index"][()]]

    def _current_slot(self, excitation: int) -> int:
        avail = self.available_currents()
        if excitation not in avail:
            raise KeyError(excitation)
        return avail.index(excitation)

    def current_vectors(self, excitation: int) -> tuple[np.ndarray, np.ndarray]:
        """(re, im), each (Nt, 3), A/m at triangle centroids."""
        s = self._current_slot(excitation)
        return (np.asarray(self._f["currents/triangle_J_re"][s], dtype=np.float64),
                np.asarray(self._f["currents/triangle_J_im"][s], dtype=np.float64))

    def current_magnitude(self, excitation: int) -> np.ndarray:
        """|J| per triangle (phasor magnitude, sqrt(sum |J_i|^2))."""
        re, im = self.current_vectors(excitation)
        return np.sqrt(np.sum(re * re + im * im, axis=1))

    def available_coefficients(self) -> list[int]:
        """Excitation indices with stored RWG coefficients (/currents/coefficient_excitation_index; files written
        before the index existed tie the coefficients to /currents/excitation_index)."""
        if "currents/coefficients_re" not in self._f:
            return []
        for key in ("currents/coefficient_excitation_index", "currents/excitation_index"):
            if key in self._f:
                return [int(x) for x in self._f[key][()]]
        return []

    def coefficients(self, excitation: int) -> Optional[np.ndarray]:
        """Complex RWG coefficients (N,) of one excitation, or None if they were not saved."""
        avail = self.available_coefficients()
        if excitation not in avail:
            return None
        s = avail.index(excitation)
        return (np.asarray(self._f["currents/coefficients_re"][s])
                + 1j * np.asarray(self._f["currents/coefficients_im"][s]))

    def coefficient_subset(self, indices: Optional[Sequence[int]] = None) -> tuple[np.ndarray, np.ndarray]:
        """(excitation_indices (Nc,), coefficients complex (Nc, N)); ``indices`` selects stored excitations
        (default: all stored ones, in file order)."""
        avail = self.available_coefficients()
        if not avail:
            raise KeyError("coefficients were not saved (outputs.save_coefficients)")
        sel = list(avail) if indices is None else [int(i) for i in indices]
        slots = []
        for e in sel:
            if e not in avail:
                raise KeyError(e)
            slots.append(avail.index(e))
        order = np.argsort(slots)
        re = np.empty((len(sel), self._f["currents/coefficients_re"].shape[1]), dtype=np.float64)
        im = np.empty_like(re)
        for i in order:  # h5py wants increasing slot order for fancy indexing; loop is simple and robust
            re[i] = self._f["currents/coefficients_re"][slots[i]]
            im[i] = self._f["currents/coefficients_im"][slots[i]]
        return np.asarray(sel, dtype=np.int64), re + 1j * im

    # -- RWG topology --------------------------------------------------------
    RWG_KEYS = ("edge_v0", "edge_v1", "tri_plus", "tri_minus", "vert_plus", "vert_minus")

    @property
    def has_rwg(self) -> bool:
        return "mesh/rwg/edge_v0" in self._f

    def rwg(self) -> dict[str, np.ndarray]:
        """RWG topology in the solver's unknown ordering (outputs.save_rwg): int32 (N,) arrays keyed by RWG_KEYS."""
        if not self.has_rwg:
            raise KeyError("RWG topology was not saved (outputs.save_rwg)")
        return {k: np.asarray(self._f[f"mesh/rwg/{k}"], dtype=np.int32) for k in self.RWG_KEYS}


def write_result(
    path: str | Path,
    *,
    vertices: np.ndarray,
    triangles: np.ndarray,
    theta_deg: Sequence[float],
    phi_deg: Sequence[float],
    polarizations: Sequence[str],
    sigma_m2: np.ndarray,
    frequency_hz: float,
    mode: str,
    far_field: Optional[np.ndarray] = None,
    obs_theta_deg: Optional[Sequence[float]] = None,
    obs_phi_deg: Optional[Sequence[float]] = None,
    method: str = "mom",
    formulation: str = "EFIE",
    alpha: float = 0.5,
    n_unknowns: Optional[int] = None,
    solve_seconds: float = 0.0,
    total_seconds: float = 0.0,
    peak_memory_bytes: int = 0,
    config: Optional[Mapping[str, Any] | str] = None,
    residuals: Optional[Sequence[Sequence[float]]] = None,
    currents: Optional[Mapping[int, np.ndarray]] = None,
    coefficients: Optional[Mapping[int, np.ndarray]] = None,
    solver_version: str = "0.2.0",
) -> Path:
    """Write a contract-compliant result file.

    ``residuals``: one residual history per excitation (len Na*Np, excitation = i_angle*Np + i_pol).
    ``currents``: {excitation_index: complex array (Nt, 3)}; ``coefficients``: {excitation_index: complex (N,)}.
    If ``far_field`` is None a zero-phase amplitude sqrt(sigma/4pi) is stored.
    """
    path = Path(path)
    vertices = np.ascontiguousarray(vertices, dtype="<f8")
    triangles = np.ascontiguousarray(triangles, dtype="<i4")
    theta = np.asarray(theta_deg, dtype="<f8")
    phi = np.asarray(phi_deg, dtype="<f8")
    pols = [str(p) for p in polarizations]
    if mode not in ("monostatic", "bistatic"):
        raise ValueError("mode monostatic|bistatic olmalı")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("vertices (Nv,3) ve triangles (Nt,3) olmalı")
    if theta.shape != phi.shape or theta.ndim != 1:
        raise ValueError("theta_deg/phi_deg aynı uzunlukta 1-B olmalı")
    if any(p not in POLS for p in pols):
        raise ValueError("polarizations 'theta'/'phi' olmalı")
    na, npol = theta.size, len(pols)
    sigma = np.ascontiguousarray(sigma_m2, dtype="<f8")
    if mode == "monostatic":
        if sigma.shape != (na, npol, 2):
            raise ValueError(f"sigma_m2 şekli {sigma.shape}, beklenen {(na, npol, 2)}")
    else:
        if obs_theta_deg is None or obs_phi_deg is None:
            raise ValueError("bistatik için obs_theta_deg/obs_phi_deg gerekli")
        no = len(obs_theta_deg)
        if len(obs_phi_deg) != no or sigma.shape != (na, npol, no, 2):
            raise ValueError(f"sigma_m2 şekli {sigma.shape}, beklenen {(na, npol, no, 2)}")
    if far_field is None:
        far_field = np.sqrt(sigma / (4.0 * np.pi)).astype(np.complex128)
    far_field = np.asarray(far_field, dtype=np.complex128)
    if far_field.shape != sigma.shape:
        raise ValueError("far_field şekli sigma_m2 ile aynı olmalı")

    nt = triangles.shape[0]
    if n_unknowns is None:
        n_unknowns = int(round(1.5 * nt))
    if config is None:
        config_json = "{}"
    elif isinstance(config, str):
        config_json = config
    else:
        config_json = json.dumps(config)

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["format"] = FORMAT
        f.attrs["format_version"] = np.int64(FORMAT_VERSION)
        f.attrs["solver_version"] = solver_version
        m = f.create_group("meta")
        m.attrs["frequency_hz"] = np.float64(frequency_hz)
        m.attrs["wavelength_m"] = np.float64(constants.c / frequency_hz)
        m.attrs["n_unknowns"] = np.int64(n_unknowns)
        m.attrs["method"] = method
        m.attrs["formulation"] = formulation
        m.attrs["alpha"] = np.float64(alpha)
        m.attrs["solve_seconds"] = np.float64(solve_seconds)
        m.attrs["total_seconds"] = np.float64(total_seconds)
        m.attrs["peak_memory_bytes"] = np.int64(peak_memory_bytes)
        m.attrs["mode"] = mode
        m.attrs["config_json"] = config_json

        g = f.create_group("mesh")
        g.create_dataset("vertices", data=vertices)
        g.create_dataset("triangles", data=triangles)

        g = f.create_group("excitations")
        g.create_dataset("theta_deg", data=theta)
        g.create_dataset("phi_deg", data=phi)
        g.create_dataset("polarizations", data=np.array(pols, dtype=object), dtype=h5py.string_dtype("utf-8"))

        g = f.create_group("rcs")
        g.create_dataset("sigma_m2", data=sigma)
        if mode == "bistatic":
            g.create_dataset("obs_theta_deg", data=np.asarray(obs_theta_deg, dtype="<f8"))
            g.create_dataset("obs_phi_deg", data=np.asarray(obs_phi_deg, dtype="<f8"))
        g.create_dataset("far_field_re", data=np.ascontiguousarray(far_field.real, dtype="<f8"))
        g.create_dataset("far_field_im", data=np.ascontiguousarray(far_field.imag, dtype="<f8"))

        if residuals is not None:
            if len(residuals) != na * npol:
                raise ValueError("residuals uzunluğu Na*Np olmalı")
            arrs = [np.asarray(r, dtype="<f8").ravel() for r in residuals]
            offsets = np.zeros(len(arrs) + 1, dtype="<i8")
            offsets[1:] = np.cumsum([a.size for a in arrs])
            g = f.create_group("convergence")
            g.create_dataset("residuals", data=np.concatenate(arrs) if arrs else np.zeros(0, "<f8"))
            g.create_dataset("offsets", data=offsets)
            g.create_dataset("iterations", data=np.array([a.size for a in arrs], dtype="<i4"))

        if currents:
            idx = sorted(int(k) for k in currents)
            jre = np.empty((len(idx), nt, 3), dtype="<f8")
            jim = np.empty_like(jre)
            for s, k in enumerate(idx):
                j = np.asarray(currents[k], dtype=np.complex128)
                if j.shape != (nt, 3):
                    raise ValueError(f"akım şekli {j.shape}, beklenen {(nt, 3)}")
                jre[s], jim[s] = j.real, j.imag
            g = f.create_group("currents")
            g.create_dataset("excitation_index", data=np.array(idx, dtype="<i4"))
            g.create_dataset("triangle_J_re", data=jre, compression="gzip", compression_opts=1)
            g.create_dataset("triangle_J_im", data=jim, compression="gzip", compression_opts=1)
            if coefficients:
                g.create_dataset("coefficient_excitation_index", data=np.array(idx, dtype="<i4"))
                if sorted(int(k) for k in coefficients) != idx:
                    raise ValueError("coefficients, currents ile aynı uyarımları içermeli")
                cre = np.stack([np.asarray(coefficients[k]).real for k in idx]).astype("<f8")
                cim = np.stack([np.asarray(coefficients[k]).imag for k in idx]).astype("<f8")
                g.create_dataset("coefficients_re", data=cre, compression="gzip", compression_opts=1)
                g.create_dataset("coefficients_im", data=cim, compression="gzip", compression_opts=1)
    return path
