"""/api/exports: PNG files of the UI written into the export folder (Colab: Drive MyDrive/rka/exports)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.routers.exports import safe_name
from backend.tests.conftest import make_settings

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


def test_png_export_names_and_errors(tmp_path):
    out = tmp_path / "drive" / "rka" / "exports"
    with TestClient(create_app(make_settings(tmp_path, export_dir=out))) as c:
        assert c.get("/api/exports").json() == {"dir": str(out)}
        r = c.post("/api/exports/png", params={"name": "demo_run1 φ=60°"}, content=PNG, headers={"Content-Type": "image/png"})
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["name"] == "demo_run1_φ=60.png" and (out / j["name"]).read_bytes() == PNG
        r2 = c.post("/api/exports/png", params={"name": "demo_run1 φ=60°.png"}, content=PNG)
        assert r2.json()["name"] == "demo_run1_φ=60-2.png"                   # never overwrites
        assert c.post("/api/exports/png", params={"name": "x"}, content=b"GIF89a").status_code == 400
        r3 = c.post("/api/exports/png", params={"name": "../../etc/passwd"}, content=PNG)
        assert r3.status_code == 200 and (out / r3.json()["name"]).is_file()  # stays in the export folder
    assert sorted(p.name for p in out.iterdir()) == sorted(["demo_run1_φ=60.png", "demo_run1_φ=60-2.png", r3.json()["name"]])


def test_safe_name():
    assert safe_name("") == "rka" and safe_name("a/b\\c.PNG") == "a_b_c" and "/" not in safe_name("../x")


def test_default_export_dir_is_under_the_data_dir(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert c.get("/api/exports").json()["dir"] == str(tmp_path / "data" / "exports")


def test_export_dir_from_the_environment(tmp_path, monkeypatch):
    from backend.app.settings import Settings
    monkeypatch.delenv("RKA_EXPORT_DIR", raising=False)
    monkeypatch.setenv("RKA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RKA_DATASET_DIRS", f"{tmp_path / 'drive' / 'rka'}:{tmp_path / 'other'}")
    assert Settings.from_env().export_dir == tmp_path / "drive" / "rka" / "exports"     # Colab: MyDrive/rka/exports
    monkeypatch.setenv("RKA_EXPORT_DIR", str(tmp_path / "x"))
    assert Settings.from_env().export_dir == tmp_path / "x"
    monkeypatch.delenv("RKA_EXPORT_DIR")
    monkeypatch.delenv("RKA_DATASET_DIRS")
    assert Settings.from_env().export_dir == tmp_path / "data" / "exports"
