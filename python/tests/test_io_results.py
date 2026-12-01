"""Round-trip tests for rka_py.io (write_result / ResultFile / angle specs)."""
from __future__ import annotations

import h5py
import numpy as np
import pytest

from rka_py.io import ResultFile, expand_angles, incidence_grid, sigma_to_dbsm, write_result


def _mesh():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    t = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
    return v, t


def _mono(tmp_path, **kw):
    v, t = _mesh()
    theta, phi = incidence_grid([0, 10, 20], [0, 90])           # Na = 6, theta fastest
    pols = ["theta", "phi"]
    rng = np.random.default_rng(0)
    ff = rng.normal(size=(6, 2, 2)) + 1j * rng.normal(size=(6, 2, 2))
    sigma = 4 * np.pi * np.abs(ff) ** 2
    resid = [np.geomspace(1, 1e-4, 5 + i) for i in range(12)]
    cur = {0: rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3)),
           7: rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))}
    p = tmp_path / "r.h5"
    write_result(p, vertices=v, triangles=t, theta_deg=theta, phi_deg=phi, polarizations=pols, sigma_m2=sigma,
                 far_field=ff, frequency_hz=3e8, mode="monostatic", method="mom", formulation="CFIE", alpha=0.4,
                 solve_seconds=1.5, total_seconds=2.5, peak_memory_bytes=12345, config={"a": 1},
                 residuals=resid, currents=cur, **kw)
    return p, dict(v=v, t=t, theta=theta, phi=phi, ff=ff, sigma=sigma, resid=resid, cur=cur)


def test_monostatic_round_trip(tmp_path):
    p, d = _mono(tmp_path)
    with ResultFile(p) as rf:
        assert rf.format_version == 1 and rf.mode == "monostatic" and rf.frequency_hz == 3e8
        m = rf.meta
        assert m["method"] == "mom" and m["formulation"] == "CFIE" and m["alpha"] == 0.4
        assert m["peak_memory_bytes"] == 12345 and m["n_unknowns"] == 6 and abs(m["wavelength_m"] - 0.99931) < 1e-4
        assert rf.config == {"a": 1}
        v, t = rf.mesh()
        assert np.array_equal(v, d["v"]) and np.array_equal(t, d["t"]) and t.dtype == np.int32
        assert rf.polarizations == ["theta", "phi"] and rf.n_angles == 6 and rf.n_excitations == 12
        np.testing.assert_array_equal(rf.theta_deg, [0, 10, 20, 0, 10, 20])
        np.testing.assert_array_equal(rf.phi_deg, [0, 0, 0, 90, 90, 90])
        np.testing.assert_allclose(rf.sigma_m2(), d["sigma"])
        np.testing.assert_allclose(rf.far_field(), d["ff"])
        assert rf.obs_angles() is None
        assert rf.excitation_info(5) == {"index": 5, "angle_index": 2, "theta_deg": 20.0, "phi_deg": 0.0,
                                         "polarization": "phi"}
        with pytest.raises(IndexError):
            rf.excitation_info(12)
        # convergence
        np.testing.assert_array_equal(rf.iterations(), [5 + i for i in range(12)])
        np.testing.assert_allclose(rf.residuals(3), d["resid"][3])
        c = rf.convergence([3])[0]
        assert c["index"] == 3 and c["polarization"] == "phi" and c["theta_deg"] == 10.0 and c["iterations"] == 8
        assert len(rf.convergence()) == 12
        # currents
        assert rf.available_currents() == [0, 7]
        re, im = rf.current_vectors(7)
        np.testing.assert_allclose(re + 1j * im, d["cur"][7])
        np.testing.assert_allclose(rf.current_magnitude(0), np.linalg.norm(d["cur"][0], axis=1))
        assert rf.coefficients(0) is None
        with pytest.raises(KeyError):
            rf.current_magnitude(1)


def test_contract_layout(tmp_path):
    """Check the on-disk layout literally against docs/contracts/result_hdf5.md."""
    p, _ = _mono(tmp_path)
    with h5py.File(p, "r") as f:
        assert f.attrs["format"] == "rka-result" and int(f.attrs["format_version"]) == 1
        assert "solver_version" in f.attrs
        for a in ("frequency_hz", "wavelength_m", "n_unknowns", "method", "formulation", "alpha", "solve_seconds",
                  "total_seconds", "peak_memory_bytes", "mode", "config_json"):
            assert a in f["meta"].attrs, a
        assert f["mesh/vertices"].dtype == np.float64 and f["mesh/triangles"].dtype == np.int32
        assert f["rcs/sigma_m2"].shape == (6, 2, 2)
        assert f["rcs/far_field_re"].shape == f["rcs/far_field_im"].shape == (6, 2, 2)
        assert f["convergence/offsets"].shape == (13,) and f["convergence/offsets"].dtype == np.int64
        assert f["convergence/iterations"].dtype == np.int32
        assert f["convergence/residuals"].shape == (int(f["convergence/offsets"][-1]),)
        assert f["currents/excitation_index"].dtype == np.int32
        assert f["currents/triangle_J_re"].shape == (2, 4, 3)
        assert "coefficients_re" not in f["currents"]
        assert "obs_theta_deg" not in f["rcs"]


def test_bistatic_round_trip_and_coefficients(tmp_path):
    v, t = _mesh()
    obs_t = np.arange(0, 181, 30.0)
    obs_p = np.zeros_like(obs_t)
    sigma = np.random.default_rng(1).uniform(size=(1, 2, obs_t.size, 2))
    cur = {0: np.ones((4, 3)) * (1 + 2j)}
    coef = {0: np.arange(6) * (1 - 1j)}
    p = tmp_path / "b.h5"
    write_result(p, vertices=v, triangles=t, theta_deg=[0.0], phi_deg=[0.0], polarizations=["theta", "phi"],
                 sigma_m2=sigma, frequency_hz=1e9, mode="bistatic", obs_theta_deg=obs_t, obs_phi_deg=obs_p,
                 currents=cur, coefficients=coef, residuals=[[0.5, 0.1], [0.4]])
    with ResultFile(p) as rf:
        assert rf.mode == "bistatic" and rf.sigma_m2().shape == (1, 2, 7, 2)
        o = rf.obs_angles()
        np.testing.assert_array_equal(o[0], obs_t)
        np.testing.assert_allclose(np.abs(rf.far_field()) ** 2 * 4 * np.pi, sigma)   # default far field
        np.testing.assert_allclose(rf.coefficients(0), coef[0])
        assert list(rf.iterations()) == [2, 1]


def test_without_optional_groups(tmp_path):
    v, t = _mesh()
    p = tmp_path / "n.h5"
    write_result(p, vertices=v, triangles=t, theta_deg=[0.0], phi_deg=[0.0], polarizations=["phi"],
                 sigma_m2=np.ones((1, 1, 2)), frequency_hz=3e8, mode="monostatic")
    with ResultFile(p) as rf:
        assert rf.available_currents() == []
        with h5py.File(p, "r") as f:
            assert "currents" not in f and "convergence" not in f


def test_writer_validation(tmp_path):
    v, t = _mesh()
    base = dict(vertices=v, triangles=t, theta_deg=[0.0, 1.0], phi_deg=[0.0, 0.0], polarizations=["theta"],
                frequency_hz=3e8, mode="monostatic")
    with pytest.raises(ValueError):
        write_result(tmp_path / "x.h5", sigma_m2=np.ones((2, 2, 2)), **base)          # wrong Np
    with pytest.raises(ValueError):
        write_result(tmp_path / "x.h5", **{**base, "mode": "bistatic"}, sigma_m2=np.ones((2, 1, 2)))   # no obs
    with pytest.raises(ValueError):
        write_result(tmp_path / "x.h5", sigma_m2=np.ones((2, 1, 2)), residuals=[[1.0]], **base)   # wrong length
    with pytest.raises(ValueError):
        write_result(tmp_path / "x.h5", sigma_m2=np.ones((2, 1, 2)), currents={0: np.ones((3, 3))}, **base)


def test_rejects_foreign_file(tmp_path):
    p = tmp_path / "other.h5"
    with h5py.File(p, "w") as f:
        f.attrs["format"] = "something-else"
    with pytest.raises(ValueError):
        ResultFile(p)


def test_sigma_to_dbsm():
    np.testing.assert_allclose(sigma_to_dbsm([1.0, 10.0, 0.1]), [0, 10, -10])
    assert sigma_to_dbsm(0.0) == -400.0
    assert sigma_to_dbsm(1e-60) == -400.0
    assert sigma_to_dbsm([0.0, 1.0]).tolist() == [-400.0, 0.0]


def test_angle_specs():
    np.testing.assert_allclose(expand_angles(5), [5.0])
    np.testing.assert_allclose(expand_angles([1, 2, 4]), [1, 2, 4])
    np.testing.assert_allclose(expand_angles({"start": 0, "stop": 1, "step": 0.1}), np.arange(11) * 0.1)
    np.testing.assert_allclose(expand_angles({"start": 10, "stop": 0, "step": -5}), [10, 5, 0])
    assert expand_angles({"start": 0, "stop": 180, "step": 1}).size == 181
    for bad in ({"start": 0, "stop": 10, "step": -1}, [], "x"):
        with pytest.raises(ValueError):
            expand_angles(bad)
    th, ph = incidence_grid({"start": 0, "stop": 20, "step": 10}, [0, 90])
    np.testing.assert_array_equal(th, [0, 10, 20, 0, 10, 20])
    np.testing.assert_array_equal(ph, [0, 0, 0, 90, 90, 90])
