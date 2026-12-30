"""Job files and meshes that are wrong on purpose: the solver must refuse them with one `error` event and exit code 2."""
from __future__ import annotations

import pytest

MSH22 = ("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n}\n{tag} {x} 0 0\n2 1 0 0\n3 0 1 0\n$EndNodes\n"
         "$Elements\n1\n1 2 0 {tag} 2 3\n$EndElements\n")


def refused(r) -> str:
    assert r.rc == 2, f"rc={r.rc} stderr={r.stderr[-800:]}"
    assert len(r.of("error")) == 1, r.events
    assert not r.of("done")
    assert not r.output.exists() and not r.output.with_name(r.output.name + ".tmp").exists()
    return r.of("error")[0]["message"]


@pytest.mark.parametrize("values,what", [
    ({"n": "3", "tag": "-7", "x": "0"}, "negative node tag"),
    ({"n": "4000000000", "tag": "1", "x": "0"}, "node count out of range"),
    ({"n": "3", "tag": "1", "x": "nan"}, "non-finite"),
])
def test_bad_mesh(run_solver, tmp_path, values, what):
    mesh = tmp_path / "bad.msh"
    mesh.write_text(MSH22.format(**values))
    assert what in refused(run_solver({"mesh": {"file": str(mesh)}, "frequency_hz": 3e8}))


def test_huge_angle_grid(run_solver, tmp_path):
    axis = {"start": 0, "stop": 100000, "step": 1}
    job = {"mesh": {"file": str(tmp_path / "none.msh")}, "excitation": {"theta_deg": axis, "phi_deg": axis}}
    assert "uyarım sayısı çok büyük" in refused(run_solver(job))
