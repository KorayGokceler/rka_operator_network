"""File names that arrive in requests: checkpoints to start from, the feature cache, rejected uploads."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.training import TrainingManager
from backend.tests.conftest import make_settings

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "surrogate") not in sys.path:
    sys.path.insert(0, str(ROOT / "surrogate"))


@pytest.fixture(scope="module")
def shard_dir(tmp_path_factory) -> Path:
    pytest.importorskip("torch")
    pytest.importorskip("pytorch_lightning")
    from backend.tests.test_training import make_shard
    d = tmp_path_factory.mktemp("shards")
    make_shard(d / "tiny.h5")
    return d


@pytest.fixture
def training(tmp_path, shard_dir, monkeypatch):
    """(client, model root, list of configs the training manager was asked to start)."""
    monkeypatch.setenv("RKA_TRAIN_STAGE", "never")
    started: list[dict[str, Any]] = []

    def start(self, **kw: Any) -> dict[str, Any]:
        started.append(kw["config"])
        return {"id": "x"}

    monkeypatch.setattr(TrainingManager, "start", start)
    models = tmp_path / "models"
    (models / "earlier").mkdir(parents=True)
    (models / "earlier" / "last.ckpt").write_bytes(b"not read here")
    s = make_settings(tmp_path, dataset_dirs=[shard_dir], model_dirs=[models])
    with TestClient(create_app(s)) as c:
        yield c, models, started


def _start(c: TestClient, shard_dir: Path, **flat: Any):
    cfg = c.get("/api/training/config", params={"preset": "hizli", "device": "cpu"}).json()["config"]
    for k, v in flat.items():
        section, key = k.split("__")
        cfg[section][key] = v
    return c.post("/api/training/runs", json={"preset": "hizli", "device": "cpu", "config": cfg,
                                              "shards": [str(shard_dir / "tiny.h5")]})


def test_init_from_inside_the_model_folders(training, shard_dir):
    c, models, started = training
    for value in (str(models / "earlier"), str(models / "earlier" / "last.ckpt"), "earlier"):
        r = _start(c, shard_dir, train__init_from=value)
        assert r.status_code == 200, r.text
        assert Path(started[-1]["train"]["init_from"]).resolve().parts[-1] in ("earlier", "last.ckpt")
        assert Path(started[-1]["train"]["init_from"]).is_absolute()


def test_init_from_elsewhere_is_refused(training, shard_dir, tmp_path):
    c, models, started = training
    outside = tmp_path / "outside.ckpt"
    outside.write_bytes(b"x")
    (models / "earlier" / "notes.txt").write_text("x")
    values = [str(outside), "../outside.ckpt", os.devnull, str(tmp_path), str(models / "earlier" / "notes.txt"),
              str(models / "none.ckpt")]
    if hasattr(os, "symlink") and os.name != "nt":
        (models / "link.ckpt").symlink_to(outside)
        (models / "linked_run").mkdir()
        (models / "linked_run" / "last.ckpt").symlink_to(outside)
        values += [str(models / "link.ckpt"), str(models / "linked_run")]
    for value in values:
        r = _start(c, shard_dir, train__init_from=value)
        assert r.status_code == 422 and "init_from" in r.json()["detail"], (value, r.text)
    assert not started


def test_cache_dir_only_in_cache_or_data_folder(training, shard_dir, tmp_path, monkeypatch):
    c, _, started = training
    monkeypatch.setenv("RKA_TRAIN_CACHE", str(tmp_path / "cache"))
    for bad in (str(tmp_path / "elsewhere"), str(tmp_path / "cache" / ".." / "elsewhere")):
        r = _start(c, shard_dir, data__cache_dir=bad)
        assert r.status_code == 422 and "cache_dir" in r.json()["detail"], r.text
    assert not started
    for good in (str(tmp_path / "cache" / "a"), str(tmp_path / "data" / "my_cache")):
        assert _start(c, shard_dir, data__cache_dir=good).status_code == 200
        assert started[-1]["data"]["cache_dir"] == good
    assert _start(c, shard_dir, data__cache_dir="cache/relative").status_code == 200
    assert Path(started[-1]["data"]["cache_dir"]) == tmp_path / "cache"


def _wait(c: TestClient, gid: str) -> dict[str, Any]:
    t0 = time.time()
    while (g := c.get(f"/api/geometries/{gid}").json())["status"] == "processing" and time.time() - t0 < 120:
        time.sleep(0.1)
    return g


@pytest.mark.parametrize("name", ["model.step", "model.igs"])
def test_rejected_cad_file_is_not_kept(tmp_path, name):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        r = c.post("/api/geometries/upload", files={"file": (name, b"\x80\x04this is no CAD file")},
                   data={"edge_length_m": "0.05"})
        assert r.status_code == 200, r.text
        assert _wait(c, r.json()["id"])["status"] == "failed"
        gdir = tmp_path / "data" / "geometries" / r.json()["id"]
        assert not list(gdir.glob("original.*"))


def test_cad_header_check(tmp_path):
    from backend.app.routers.geometries import looks_like_cad
    step = tmp_path / "a.step"
    step.write_bytes(b"\xef\xbb\xbf/* made by\nsomething */\nISO-10303-21;\nHEADER;\n")
    assert looks_like_cad(step)
    igs = tmp_path / "a.igs"
    igs.write_bytes(b"start of the file".ljust(72) + b"S      1\n")
    assert looks_like_cad(igs)
    step.write_bytes(b"PK\x03\x04")
    igs.write_bytes(b"PK\x03\x04")
    assert not looks_like_cad(step) and not looks_like_cad(igs)
