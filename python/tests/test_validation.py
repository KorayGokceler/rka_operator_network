"""FSV and the validation command (validation/run.py). The solver cases run only with RKA_SOLVER_PATH set."""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from validation import run  # noqa: E402
from validation.fsv import fsv, rating  # noqa: E402

SOLVER = os.environ.get("RKA_SOLVER_PATH")
needs_solver = pytest.mark.skipif(not (SOLVER and os.access(SOLVER, os.X_OK)), reason="RKA_SOLVER_PATH not set")


def _curve():
    x = np.linspace(0, np.pi, 91)
    return 10 * np.log10(np.cos(6 * x) ** 2 + 0.05) - 5, x


def test_fsv_identical_offset_and_symmetry():
    a, x = _curve()
    same = fsv(a, a, x)
    assert same.gdm == 0 and same.adm == 0 and same.rating == "excellent" and same.gdm_points.shape == a.shape
    assert fsv(a, a + 6, x).adm > fsv(a, a + 1, x).adm > 0
    b = np.roll(a, 4)
    assert fsv(a, b, x).gdm == pytest.approx(fsv(b, a, x).gdm, abs=1e-6) and fsv(a, b, x).gdm > 0.2
    assert [rating(v) for v in (0.05, 0.3, 1.0, 2.0)] == ["excellent", "good", "poor", "very poor"]


@pytest.mark.parametrize("a,b", [(np.zeros(31), np.zeros(31)), (np.zeros(40), np.zeros(41)), (np.full(40, np.nan), np.zeros(40))])
def test_fsv_refuses_what_it_cannot_judge(a, b):
    with pytest.raises(ValueError):
        fsv(a, b)


def test_without_a_solver_the_command_fails_clearly(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("RKA_SOLVER_PATH", raising=False)
    assert run.main(["--out", str(tmp_path / "o"), "--solver", str(tmp_path / "missing")]) == 2
    assert run.main(["--out", str(tmp_path / "o")]) == 2
    assert "no solver" in capsys.readouterr().err and not (tmp_path / "o").exists()


def _script(path: Path, body: str) -> str:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def test_a_case_that_cannot_be_computed_is_not_run(tmp_path):
    broken = _script(tmp_path / "broken", "raise SystemExit(3)\n")
    assert run.main(["--solver", broken, "--out", str(tmp_path / "o"), "--case", "sphere_ka3_monostatic"]) == 1
    report = json.loads((tmp_path / "o" / "report.json").read_text(encoding="utf-8"))
    assert report["result"] == "not run" and {c["result"] for c in report["cases"]} == {"not run"}
    assert "ÇALIŞMADI" in (tmp_path / "o" / "report.md").read_text(encoding="utf-8")


@needs_solver
def test_quick_suite_passes_with_the_solver(tmp_path):
    assert run.main(["--solver", SOLVER, "--out", str(tmp_path), "--threads", "2"]) == 0
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["result"] == "pass" and len(report["cases"]) == len(run.QUICK)
    assert all(len(s["mesh_sha256"]) == 64 for s in report["solves"]) and report["solver_version"]


@needs_solver
def test_a_solver_that_is_1_db_off_fails(tmp_path):
    wrapper = _script(tmp_path / "off", f"""import subprocess, sys
import h5py
r = subprocess.run([{SOLVER!r}] + sys.argv[1:])
if r.returncode == 0:
    with h5py.File(sys.argv[sys.argv.index("--output") + 1], "a") as f:
        f["rcs/sigma_m2"][...] = f["rcs/sigma_m2"][...] * 10 ** 0.1
raise SystemExit(r.returncode)
""")
    assert run.main(["--solver", wrapper, "--out", str(tmp_path / "o"), "--case", "sphere_ka3_monostatic"]) == 1
    report = json.loads((tmp_path / "o" / "report.json").read_text(encoding="utf-8"))
    assert report["result"] == "fail"
    assert next(c for c in report["cases"] if c["name"] == "sphere_ka3_monostatic")["result"] == "fail"
