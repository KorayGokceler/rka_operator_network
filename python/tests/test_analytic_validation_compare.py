"""validation/compare.py, validation/synthetic.py and validation/benchmarks.py."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]  # repository root (for the ``validation`` package)
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rka_py.analytic import po_plate_bistatic, rcs_to_dbsm
from rka_py.analytic.mie import C0
from rka_py.geometry import load_mesh, mesh_stats
from validation import benchmarks, compare
from validation.synthetic import write_synthetic_mie_result

A = 1.0
F = 3.0 * C0 / (2 * np.pi * A)  # ka = 3


def test_bistatic_exact_match(tmp_path):
    p = write_synthetic_mie_result(str(tmp_path / "bi.h5"), A, F, obs_phi=[0.0, 90.0])
    res = compare.load_result(p)
    assert res["mode"] == "bistatic" and res["sigma_m2"].shape == (1, 2, 362, 2)
    assert res["polarizations"] == ["theta", "phi"]
    out = compare.compare(p, "mie", radius_m=A, out_png=str(tmp_path / "bi.png"), include_cross=True)
    assert out["rms_db"] < 1e-9 and out["max_abs_db"] < 1e-8
    assert (tmp_path / "bi.png").stat().st_size > 5000
    # HDF5 structure per docs/contracts/result_hdf5.md
    with h5py.File(p) as f:
        assert f.attrs["format"] == "rka-result" and f.attrs["format_version"] == 1
        for key in ("frequency_hz", "wavelength_m", "n_unknowns", "method", "formulation", "alpha",
                    "solve_seconds", "total_seconds", "peak_memory_bytes", "mode", "config_json"):
            assert key in f["meta"].attrs
        for ds in ("mesh/vertices", "mesh/triangles", "excitations/theta_deg", "excitations/phi_deg",
                   "excitations/polarizations", "rcs/sigma_m2", "rcs/obs_theta_deg", "rcs/obs_phi_deg",
                   "rcs/far_field_re", "rcs/far_field_im", "convergence/residuals",
                   "convergence/offsets", "convergence/iterations"):
            assert ds in f


def test_monostatic_and_noise_levels(tmp_path):
    p = write_synthetic_mie_result(
        str(tmp_path / "mono.h5"), A, F, mode="monostatic",
        excitation_theta={"start": 0, "stop": 180, "step": 30}, noise_db=0.3,
    )
    res = compare.load_result(p)
    assert res["sigma_m2"].shape == (7, 2, 2)
    out = compare.compare(p, "mie", radius_m=A)
    assert 0.02 < out["rms_db"] < 0.3 and out["max_abs_db"] <= 0.3 + 1e-9
    # a wrong radius is detected
    bad = compare.compare(p, "mie", radius_m=1.2)
    assert bad["rms_db"] > 1.0


def test_cli_exit_codes(tmp_path, capsys):
    p = write_synthetic_mie_result(str(tmp_path / "r.h5"), A, F, noise_db=0.2)
    assert compare.main([p, "--radius", "1.0", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "r_vs_mie.png").exists()
    assert compare.main([p, "--radius", "1.3"]) == 1
    assert "FAIL" in capsys.readouterr().out


def _write_po_result(path, noise_db=0.0):
    ths = np.arange(0.0, 61.0, 5.0)
    sig = np.zeros((ths.size, 2, 2))
    for ia, th in enumerate(ths):
        r = po_plate_bistatic(0.5, 0.5, 3e9, th, 0.0, th, 0.0)
        sig[ia, 0, 0] = r["sigma_theta_theta"] * 10 ** (noise_db / 10)
        sig[ia, 1, 1] = r["sigma_phi_phi"]
    with h5py.File(path, "w") as f:
        f.attrs["format"] = "rka-result"
        f.attrs["format_version"] = 1
        m = f.create_group("meta")
        m.attrs.update(frequency_hz=3e9, mode="monostatic")
        f["excitations/theta_deg"] = ths
        f["excitations/phi_deg"] = np.zeros_like(ths)
        f["excitations/polarizations"] = np.array(["theta", "phi"], dtype=h5py.string_dtype())
        f["rcs/sigma_m2"] = sig
    return path


def test_po_reference_and_csv_reference(tmp_path):
    p = _write_po_result(str(tmp_path / "po.h5"), noise_db=0.5)
    out = compare.compare(p, "po", plate=(0.5, 0.5), out_png=str(tmp_path / "po.png"))
    assert out["series"]["theta_theta"]["max_abs_db"] == pytest.approx(0.5, abs=1e-6)
    assert out["series"]["phi_phi"]["max_abs_db"] < 1e-8
    # CSV reference built from the PO curve (in dBsm), angle axis = theta
    ths = np.arange(0.0, 61.0, 1.0)
    db = [rcs_to_dbsm(po_plate_bistatic(0.5, 0.5, 3e9, t, 0.0, t, 0.0)["sigma_theta_theta"]) for t in ths]
    csv = tmp_path / "ref.csv"
    csv.write_text("angle_deg,sigma_dbsm\n" + "\n".join(f"{a},{float(d)}" for a, d in zip(ths, db)))
    p2 = _write_po_result(str(tmp_path / "po2.h5"))
    out = compare.compare(p2, "csv", csv_path=str(csv), dynamic_range_db=30.0)
    assert out["series"]["theta_theta"]["rms_db"] < 1e-6
    assert "phi_phi" in out["series"] and out["series"]["phi_phi"]["rms_db"] < 1e-6


def test_rejects_foreign_hdf5(tmp_path):
    p = tmp_path / "x.h5"
    with h5py.File(p, "w") as f:
        f.attrs["format"] = "other"
    with pytest.raises(ValueError):
        compare.load_result(str(p))


def test_benchmark_cases_build(tmp_path):
    names = set(benchmarks.CASES)
    assert {"sphere_ka1", "sphere_ka3", "sphere_ka10", "plate_po"} <= names
    assert any(n.startswith("almond") for n in names) and any(n.startswith("ogive") for n in names)
    assert "double_ogive_9ghz" in names and "cone_sphere_9ghz" in names
    for name in ("sphere_ka1", "sphere_ka3", "almond_1.19ghz", "plate_po"):
        info = benchmarks.build_case(name, str(tmp_path), 6.0 if name == "plate_po" else 10.0)
        cfg = json.loads(open(info["job"]).read())
        for key in ("mesh", "frequency_hz", "formulation", "method", "solver", "excitation", "outputs"):
            assert key in cfg
        assert cfg["mesh"]["file"].endswith("mesh.msh")
        v, t = load_mesh(cfg["mesh"]["file"])
        st = mesh_stats(v, t)
        assert st["n_edges"] == info["n_unknowns"]
        assert st["max_edge_m"] <= 1.7 * C0 / cfg["frequency_hz"] / (6.0 if name == "plate_po" else 10.0)
    assert benchmarks.CASES["sphere_ka3"].frequency_hz == pytest.approx(F)
    assert benchmarks.CASES["plate_po"].reference == "po"
