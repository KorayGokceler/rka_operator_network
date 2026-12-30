"""Results bundle of a completed job: one zip with what was computed, how, and how to check it.

``job.json`` (settings, mesh path relative), ``result.h5``, ``rcs.csv``, ``provenance.json``, ``warnings.json``,
``OKUBENI.txt`` (units, angle convention, assumptions, warnings in Turkish and English), the third-party notices and
``SHA256SUMS``.  The geometry may be confidential: ``mesh=False`` leaves out the mesh file and the mesh inside the
result.  No local path, user name or key goes into a bundle.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any, Optional

import h5py
import numpy as np

from rka_py.io import ResultFile, sigma_to_dbsm

from .results_checks import texts

__all__ = ["write_bundle"]

ROOT = Path(__file__).resolve().parents[2]
NOTICES = ROOT / "THIRD_PARTY_NOTICES.md"
ASSUMPTIONS = {
    "tr": ["Yüzey mükemmel iletkendir (PEC): boya, kaplama ve soğurucu malzeme hesaba katılmaz.",
           "Serbest uzay ve uzak alan: yer ya da deniz yüzeyi yoktur.",
           "Yalnız geometride olan ayrıntılar hesaba girer."],
    "en": ["The surface is a perfect conductor (PEC): paint, coatings and absorbers are not modelled.",
           "Free space and far field: there is no ground and no sea surface.",
           "Only what is in the geometry is computed."],
}
CONVENTIONS = """Birimler / units: frekans Hz; açılar derece; sigma_m2 m²; sigma_dbsm = 10 log10(sigma / 1 m²);
uzak alan V (gelen alan 1 V/m, E = exp(-jkr)/r · F); zaman uyumu exp(+jωt).
Açı tanımı / angles: θ +z ekseninden, φ xy düzleminde +x ekseninden ölçülür. Geliş yönü (θ, φ) dalganın geldiği
yöndür; tek durumlu RCS aynı yönde gözlenir. The incidence (θ, φ) is the direction the wave comes from."""
_PATH_KEYS = ("file", "initial_guess", "apply_operator")


def _relative(config: dict[str, Any], mesh_name: str) -> dict[str, Any]:
    """Job settings without any path of this machine."""
    out = json.loads(json.dumps(config))
    out.setdefault("mesh", {})["file"] = mesh_name
    for section in ("solver", "outputs"):
        for key in _PATH_KEYS:
            (out.get(section) or {}).pop(key, None)
    return out


def _copy_result(source: Path, target: Path, config: dict[str, Any], mesh: bool) -> None:
    """The result file written anew: an attribute overwritten in place would leave its old bytes (paths) behind."""
    with h5py.File(source, "r") as src, h5py.File(target, "w") as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        for name in src:
            if name == "meta" or (name == "mesh" and not mesh):
                continue
            src.copy(name, dst)
        meta = dst.create_group("meta")
        for key, value in src["meta"].attrs.items():
            meta.attrs[key] = json.dumps(config) if key == "config_json" else value
        for name, obj in src["meta"].items():
            src.copy(obj, meta, name)


def _write_msh_obj(path: Path, v: np.ndarray, t: np.ndarray) -> None:
    with open(path, "w", encoding="ascii") as fh:
        fh.write("".join(f"v {a:.17g} {b:.17g} {c:.17g}\n" for a, b, c in v))
        fh.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in t))


def _csv(rf: ResultFile) -> str:
    sigma = rf.sigma_m2()
    far = rf.far_field()
    status = rf.convergence_status()
    theta, phi, pols = rf.theta_deg, rf.phi_deg, rf.polarizations
    obs = rf.obs_angles() if rf.mode == "bistatic" else None
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    head = ["frequency_hz", "incidence_theta_deg", "incidence_phi_deg", "tx_pol"]
    head += ["observation_theta_deg", "observation_phi_deg"] if obs else []
    w.writerow(head + ["rx_pol", "sigma_m2", "sigma_dbsm", "far_field_re_v", "far_field_im_v", "converged"])
    for idx in np.ndindex(sigma.shape):
        ia, ip, rx = idx[0], idx[1], idx[-1]
        row = [f"{rf.frequency_hz:.10g}", f"{theta[ia]:.10g}", f"{phi[ia]:.10g}", pols[ip]]
        if obs:
            row += [f"{obs[0][idx[2]]:.10g}", f"{obs[1][idx[2]]:.10g}"]
        s = float(sigma[idx])
        ok = "" if status is None else int(bool(status[0][ia * len(pols) + ip]))
        w.writerow(row + [("theta", "phi")[rx], f"{s:.9e}", f"{float(sigma_to_dbsm(s)):.6f}" if s > 0 else "",
                          f"{far[idx].real:.9e}", f"{far[idx].imag:.9e}", ok])
    return out.getvalue()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _readme(job: dict[str, Any], mesh: bool, warnings: list[dict[str, Any]]) -> str:
    out = ["Crest Studio sonuç paketi / results bundle", "", f"İş / job: {job.get('name', '')}", "", CONVENTIONS, "",
           "Dosyalar / files: job.json (ayarlar), result.h5 (tüm sonuçlar), rcs.csv, provenance.json, warnings.json,",
           "THIRD_PARTY_NOTICES.md, SHA256SUMS (denetim / check: sha256sum -c SHA256SUMS)."]
    out += ["Yeniden çözmek için bu klasörde / to solve again, in this folder:",
            "  rka_solve --config job.json --output again.h5"] if mesh else [
        "Geometri pakete konmadı / the geometry is not in this bundle: job.json alone cannot be solved."]
    for lang, title, none in (("tr", "Varsayımlar", "Uyarı yok."), ("en", "Assumptions", "No warnings.")):
        out += ["", title] + [f"- {x}" for x in ASSUMPTIONS[lang]]
        out += ["", "Uyarılar" if lang == "tr" else "Warnings"]
        out += [f"- {x}" for w in warnings for x in [texts(w, lang)]] or [none]
    return "\n".join(out) + "\n"


def write_bundle(job: dict[str, Any], job_dir: Path, target: Path, mesh: bool = True,
                 app_version: Optional[str] = None) -> Path:
    """Write the zip of a completed job to ``target`` (``job_dir`` holds result.h5 and, if it was solved here, job.json)."""
    work = target.parent / (target.stem + ".d")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        result = job_dir / "result.h5"
        try:
            solved = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            solved = {}
        with ResultFile(result) as rf:
            config = solved or rf.config
            source = Path(str((solved.get("mesh") or {}).get("file", "")))
            mesh_name = "mesh.obj"
            if mesh:
                if source.is_file():                     # the very file the solver read, with its scale
                    mesh_name = "mesh" + source.suffix.lower()
                    shutil.copyfile(source, work / mesh_name)
                else:                                    # imported result: the mesh stored in it, already in metres
                    _write_msh_obj(work / mesh_name, *rf.mesh())
                    config = dict(config, mesh={"file": mesh_name, "scale": 1.0})
            clean = _relative(config, mesh_name)
            (work / "rcs.csv").write_text(_csv(rf), encoding="utf-8")
            provenance = {"application_version": app_version, "solver_version": rf.solver_version or None,
                          "job_created_at": job.get("created_at"), "job_finished_at": job.get("finished_at"),
                          "frequency_hz": rf.frequency_hz, "n_unknowns": rf.meta.get("n_unknowns"),
                          "method": rf.meta.get("method"), "formulation": rf.meta.get("formulation"),
                          "tolerance": rf.tolerance, "mesh_included": mesh,
                          "mesh_file_sha256": _sha256(work / mesh_name) if mesh else None,
                          "solver_build": rf.provenance()}
        _copy_result(result, work / "result.h5", clean, mesh)
        warnings = job.get("warnings") or []
        (work / "job.json").write_text(json.dumps(clean, indent=1), encoding="utf-8")
        (work / "provenance.json").write_text(json.dumps(provenance, indent=1, default=str), encoding="utf-8")
        (work / "warnings.json").write_text(json.dumps(warnings, indent=1, ensure_ascii=False), encoding="utf-8")
        (work / "OKUBENI.txt").write_text(_readme(job, mesh, warnings), encoding="utf-8")
        if NOTICES.is_file():
            shutil.copyfile(NOTICES, work / NOTICES.name)
        files = sorted(p for p in work.iterdir() if p.is_file())
        (work / "SHA256SUMS").write_text("".join(f"{_sha256(p)}  {p.name}\n" for p in files), encoding="utf-8")
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(work.iterdir()):
                z.write(p, p.name)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return target
