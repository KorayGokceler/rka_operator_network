"""Training page API: config schema / validation, autotune (CPU path), system usage, metrics readers, and real tiny
training runs (start -> metrics -> evaluation, stop, resume) on a synthetic shard."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import autotune as at
from backend.app import sysmon
from backend.app import train_config as tcfg
from backend.app import training as tr
from backend.app.main import create_app
from backend.tests.conftest import make_settings

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "surrogate") not in sys.path:
    sys.path.insert(0, str(ROOT / "surrogate"))

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_lightning")


# ------------------------------------------------------------------------------------------------ fixtures
def _rwg(t: np.ndarray) -> dict[str, np.ndarray]:
    owner: dict = {}
    for ti, tri in enumerate(t):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            owner.setdefault((min(a, b), max(a, b)), []).append((ti, int(tri[(k + 2) % 3])))
    rwg: dict[str, list] = {"edge_v0": [], "edge_v1": [], "tri_plus": [], "tri_minus": [], "vert_plus": [], "vert_minus": []}
    for (a, b) in sorted(owner):
        (tp, vp), (tm, vm) = owner[(a, b)]
        for k, x in zip(rwg, (a, b, tp, tm, vp, vm)):
            rwg[k].append(x)
    return {k: np.asarray(x, np.int32) for k, x in rwg.items()}


def make_shard(path: Path, splits=("train", "train", "train", "val", "test")) -> Path:
    """Closed icospheres (N = 120 RWG) with random labels: enough for the training code path."""
    from rka_py.datagen.profiles import get_profile
    from rka_py.datagen.shard import DesignRecord, ShardWriter
    from rka_surrogate.tools.meshgen import icosphere
    prof = get_profile("pilot", name="tiny", frequencies_hz=[2.5e9, 3.0e9], phi_step=45.0, mesh_edge_m=0.012,
                       threads=1, coeff_every=2, retries=0)
    nf, na, npol = prof.n_freq, prof.n_phi, prof.n_pol
    cidx = prof.coeff_excitations()
    with ShardWriter(path, prof) as w:
        for i, sp in enumerate(splits):
            v, t = icosphere(0.04 + 0.004 * i, 1)
            rwg = _rwg(np.asarray(t))
            n = rwg["tri_plus"].size
            rng = np.random.default_rng(i)
            shape = (nf, na, npol, 2)
            coeff = rng.normal(size=(nf, cidx.size, n)) + 1j * rng.normal(size=(nf, cidx.size, n))
            m = np.ones((nf, na * npol), np.uint8)
            w.write_design(DesignRecord(
                f"d{i:06d}", rng.uniform(-1, 1, 5), sp, "ok", n_unknowns=n, solver_method="mom",
                mesh_quality={"valid": True}, vertices=np.asarray(v), triangles=np.asarray(t, np.int32), rwg=rwg,
                sigma=rng.uniform(1e-4, 1e-2, shape).astype(np.float32), ff_re=rng.normal(size=shape).astype(np.float32),
                ff_im=rng.normal(size=shape).astype(np.float32), mask=m, t_exc=np.full(m.shape, 0.01, np.float32),
                setup_seconds=np.full(nf, 1.5, np.float32), solve_seconds=np.full(nf, 2.0),
                max_rel_residual=np.full(nf, 1e-4), n_iterations=np.full(m.shape, 12, np.int32), coeff_exc_index=cidx,
                coeff_loader=lambda fi, e, c=coeff: c[fi, int(np.where(cidx == e)[0][0])]))
    return path


@pytest.fixture(scope="module")
def shard_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("shards")
    make_shard(d / "tiny.h5")
    return d


@pytest.fixture
def tclient(tmp_path, shard_dir, monkeypatch):
    monkeypatch.setenv("RKA_TRAIN_THREADS", "1")
    monkeypatch.setenv("RKA_TRAIN_STOP_GRACE", "20")
    monkeypatch.setenv("RKA_TRAIN_STAGE", "never")
    s = make_settings(tmp_path, dataset_dirs=[shard_dir], model_dirs=[tmp_path / "models"])
    with TestClient(create_app(s)) as c:
        yield c


def tiny_config(c: TestClient, steps: int = 12, **flat: Any) -> dict[str, Any]:
    cfg = c.get("/api/training/config", params={"preset": "hizli", "device": "cpu"}).json()["config"]
    upd = {"data.token_budget": 32, "data.n_exc_per_item": 6, "data.max_coef_exc": 2, "data.batch_size": 2,
           "model.dim": 16, "model.n_blocks": 1, "model.n_heads": 2, "model.rff_dim": 8, "model.head_dim": 16,
           "model.cond_dim": 8, "model.n_anchors": 16, "train.max_steps": steps, "train.warmup_steps": 2,
           "train.log_every_n_steps": 1, "train.val_coef_exc": 2,
           "train.trainer_kwargs": {"val_check_interval": max(1, steps // 2), "check_val_every_n_epoch": None}}
    upd.update(flat)
    for k, v in upd.items():
        tcfg.set_dotted(cfg, k, v)
    return cfg


def wait_status(c: TestClient, rid: str, statuses: tuple[str, ...], timeout: float = 240.0) -> dict[str, Any]:
    t0 = time.time()
    while True:
        r = c.get(f"/api/training/runs/{rid}").json()
        if r["status"] in statuses:
            return r
        if time.time() - t0 > timeout:
            log = c.get(f"/api/training/runs/{rid}/log").json()["lines"]
            raise AssertionError(f"timeout waiting for {statuses}: {r['status']}\n" + "\n".join(log[-40:]))
        time.sleep(0.3)


# ------------------------------------------------------------------------------------------------ pure parts
def test_yaml_help_parser_reads_comments_and_continuations():
    text = "data:\n  shards: \"a#b.h5\"   # glob of shards\n  cache_dir: null  # npz cache\n" \
           "                 #   (restarts)\nmodel:\n  dim: 128\n# top comment\nseed: 0  # rng\n"
    h = tcfg.parse_yaml_help(text)
    assert h["data.shards"] == "glob of shards"
    assert h["data.cache_dir"] == "npz cache (restarts)"
    assert "model.dim" not in h and h["seed"] == "rng"


def test_presets_validate_and_schema_has_help():
    for p in tcfg.presets():
        for dev in ("cpu", "gpu"):
            for v in (p["variants"] or [None]):
                cfg = tcfg.preset_config(p["id"], dev, v)
                _, errs = tcfg.validate(cfg)
                assert errs == [], (p["id"], dev, errs)
    sch = {e["key"]: e for e in tcfg.schema(tcfg.preset_config("hizli", "cpu"))}
    assert sch["model.backbone"]["choices"] == ["galerkin", "transolver", "anchor"]
    assert sch["data.token_budget"]["help"] and sch["data.token_budget"]["nullable"]
    assert sch["data.shards"]["read_only"]
    assert all(e["help"] for k, e in sch.items() if k.startswith(("model.", "loss.", "train.")))


def test_sunum_preset_follows_the_sweep_file():
    sw = tcfg.sunum_sweep()
    if sw is None:
        pytest.skip("prime_akim.yaml not in this checkout")
    v = list(sw["variants"])[-1]
    cfg = tcfg.flatten(tcfg.preset_config("sunum", "gpu", v))
    assert cfg["loss.coef"] == 3.0 and cfg["train.monitor"] == "val/coef_rel" and cfg["model.freq_terms"] == 3
    assert cfg["data.token_budget"] == sw["variants"][v]["data.token_budget"]
    assert cfg["train.precision"] == "auto"


def test_validation_messages():
    cfg = tcfg.preset_config("hizli", "cpu")
    for k, v in {"model.dim": "abc", "model.nope": 1, "train.lr": 5.0, "model.backbone": "x", "train.max_steps": 0,
                 "train.trainer_kwargs": {"callbacks": 1}}.items():
        tcfg.set_dotted(cfg, k, v)
    _, errs = tcfg.validate(cfg)
    text = " | ".join(errs)
    for frag in ("model.dim: tam sayı", "model.nope: bilinmeyen", "train.lr: en çok", "model.backbone: şunlardan",
                 "train.max_steps: 0 olamaz", "desteklenmeyen anahtar"):
        assert frag in text, text
    ok, errs = tcfg.validate(tcfg.unflatten({"train.lr": "3e-4", "data.batch_size": 4.0, "train.trainer_kwargs": "{limit_val_batches: 2}"}))
    assert not errs and ok["train"]["lr"] == 3e-4 and ok["data"]["batch_size"] == 4
    assert ok["train"]["trainer_kwargs"] == {"limit_val_batches": 2}


def test_model_size_counts_parameters():
    m = tcfg.preset_config("hizli", "cpu")["model"]
    r = tcfg.model_size(tcfg.resolve_model(m))
    assert r["error"] is None and r["n_params"] > 10000
    from rka_surrogate.model import RcsOperator
    assert r["n_params"] == sum(p.numel() for p in RcsOperator(**tcfg.resolve_model(m)).parameters())
    bad = tcfg.model_size(dict(m, backbone="nope"))
    assert bad["n_params"] is None and bad["error"]


def test_autotune_cpu_path(tmp_path, monkeypatch):
    monkeypatch.setenv("RKA_TRAIN_THREADS", "3")
    s = make_settings(tmp_path)
    hw = {"gpus": [], "cpu_count": 4, "ram_total_bytes": 16 * at.GIB, "ram_available_bytes": 8 * at.GIB,
          "colab": False}
    flat = tcfg.flatten(tcfg.preset_config("standart", "cpu"))
    facts = {"n_rwg_max": 3000, "n_designs": 200}
    r = at.tune(flat, hw, facts, "cpu", s, time_budget_s=3600)
    v = r["values"]
    assert v["train.precision"] == "32-true" and v["data.num_workers"] == 0 and v["data.pin_memory"] is False
    assert v["data.batch_size"] == flat["data.batch_size"] and v["model.grad_checkpoint"] is False
    assert r["runtime"]["threads"] == 3 and "RKA_TRAIN_THREADS" in r["reasons"]["runtime.threads"]
    assert "train.max_steps" not in v and any("ölçülmeli" in n for n in r["notes"])      # no measured speed yet
    assert all(k in r["reasons"] for k in v)
    # a measured step time turns the time budget into steps and sets a ~10 min validation interval
    probe = {"ok": True, "batch_size": 2, "n_exc_per_item": 32, "exc_chunk": 16, "grad_checkpoint": False,
             "seconds_per_step": 0.5, "peak_bytes": at.GIB}
    r2 = at.tune(flat, hw, facts, "cpu", s, time_budget_s=2 * 3600, probe=probe)
    assert r2["method"] == "probe" and r2["values"]["train.max_steps"] == 11500       # 7200 s * 2/s * 0.8
    assert r2["values"]["train.trainer_kwargs"]["val_check_interval"] == 1050          # 600 s * 2/s * 0.9
    # little RAM -> smaller batch
    r3 = at.tune(dict(flat, **{"data.batch_size": 8}), dict(hw, ram_available_bytes=at.GIB // 2), facts, "cpu", s)
    assert r3["values"]["data.batch_size"] < 8


def test_autotune_gpu_analytic_uses_memory_and_bf16(tmp_path):
    s = make_settings(tmp_path)
    flat = tcfg.flatten(tcfg.preset_config("uzun", "gpu"))
    facts = {"n_rwg_max": 66474, "n_designs": 200}
    big = {"gpus": [{"name": "NVIDIA L4", "memory_total_bytes": 24 * at.GIB, "memory_free_bytes": 23 * at.GIB,
                     "bf16": True}], "cpu_count": 12, "ram_available_bytes": 50 * at.GIB}
    t4 = {"gpus": [{"name": "Tesla T4", "memory_total_bytes": 16 * at.GIB, "memory_free_bytes": 3 * at.GIB,
                    "bf16": False}], "cpu_count": 2, "ram_available_bytes": 10 * at.GIB}
    a, b = at.tune(flat, big, facts, "gpu", s), at.tune(flat, t4, facts, "gpu", s)
    assert a["values"]["train.precision"] == "bf16-mixed" and b["values"]["train.precision"] == "16-mixed"
    assert a["values"]["data.batch_size"] >= b["values"]["data.batch_size"]
    assert a["values"]["data.num_workers"] >= 1 and b["values"]["data.num_workers"] == 0      # 2 cores: none spare
    assert a["estimate"]["peak_bytes"] <= 0.6 * 23 * at.GIB
    anchored = tcfg.flatten(tcfg.preset_config("anchored", "gpu"))
    assert at.tune(anchored, big, facts, "gpu", s)["values"]["data.batch_size"] == 1


def test_staging_plan_copies_only_changed(tmp_path, monkeypatch):
    monkeypatch.setenv("RKA_TRAIN_STAGE", "always")
    monkeypatch.setenv("RKA_TRAIN_STAGE_DIR", str(tmp_path / "local"))
    src = tmp_path / "drive" / "a.h5"
    src.parent.mkdir()
    src.write_bytes(b"x" * 1000)
    s = make_settings(tmp_path)
    p = at.staging_plan([str(src)], s)
    assert p["needed"] and p["bytes_to_copy"] == 1000 and p["files"][0]["copy"]
    dst = Path(p["files"][0]["dst"])
    at.copy_with_progress(src, dst)
    p2 = at.staging_plan([str(src)], s)
    assert p2["bytes_to_copy"] == 0 and not p2["files"][0]["copy"] and p2["ok"]


def test_metrics_readers(tmp_path):
    mj = tmp_path / "metrics.jsonl"
    rows = [{"event": "start", "t": 0, "step": 0, "total_steps": 100, "monitor": "val/coef_rel"},
            {"split": "train", "t": 1, "step": 10, "lr": 1e-3, "metrics": {"train/total": 3.0, "train/sigma": 1.0}},
            {"split": "train", "t": 2, "step": 20, "lr": 1e-3, "metrics": {"train/total": 2.0, "train/sigma": 0.5}},
            {"split": "val", "t": 3, "step": 20, "metrics": {"val/loss": 2.5, "val/coef_rel": 0.4, "val_raw/rms_db": 3}},
            {"event": "start", "t": 4, "step": 10},                                   # resumed from step 10
            {"split": "train", "t": 5, "step": 20, "lr": 1e-3, "metrics": {"train/total": 1.9}}]
    mj.write_text("\n".join(json.dumps(r) for r in rows) + "\n{broken")
    c = tr.read_metrics_jsonl(mj)
    assert [r["step"] for r in c.train] == [10, 20] and c.train[-1]["metrics"]["total"] == 1.9 and c.val == []
    csv_p = tmp_path / "metrics.csv"
    csv_p.write_text("epoch,step,train/total_step,train/total_epoch,val/loss,lr-AdamW\n0,9,2.0,,,0.001\n0,19,,1.5,1.2,\n")
    c2 = tr.read_lightning_csv(csv_p)
    assert c2.train[0]["metrics"] == {"total": 2.0} and c2.val[0]["metrics"] == {"loss": 1.2} and c2.lr == [(9, 0.001)]


def test_nvidia_smi_parser_and_usage_without_gpu(client):
    g = sysmon.parse_nvidia_smi("0, NVIDIA L4, 87, 10240, 23034, 61, 55.12, 72.00\n1, Tesla T4, [N/A], 1, 15360, 40, [N/A], 70\n")
    assert g[0]["util_percent"] == 87 and g[0]["memory_used_bytes"] == 10240 * 2 ** 20 and g[0]["power_w"] == 55.12
    assert g[1]["util_percent"] is None and g[1]["power_w"] is None
    r = client.get("/api/system/usage").json()
    assert 0 <= r["cpu_percent"] <= 100 and r["memory"]["total_bytes"] > 0 and isinstance(r["gpus"], list)
    assert r["cpu_count"] >= 1 and len(r["per_core_percent"]) in (0, r["cpu_count"]) and isinstance(r["history"], list)


# ------------------------------------------------------------------------------------------------ API with real runs
def test_options_config_and_errors(tclient, shard_dir):
    o = tclient.get("/api/training/options").json()
    assert any(f["name"] == "tiny.h5" for f in o["files"]) or o["catalog"]["scanning"]
    assert {p["id"] for p in o["presets"]} >= {"hizli", "standart", "uzun"}
    assert o["hardware"]["cpu_count"] >= 1
    c = tclient.get("/api/training/config", params={"preset": "standart", "device": "cpu"}).json()
    assert c["config"]["loss"]["coef"] == 3.0 and any(e["key"] == "model.dim" for e in c["schema"])
    ms = tclient.post("/api/training/model-size", json={"model": c["config"]["model"]}).json()
    assert ms["n_params"] > 0
    shard = str(shard_dir / "tiny.h5")
    bad = tiny_config(tclient, **{"model.dim": 15})
    r = tclient.post("/api/training/runs", json={"shards": [shard], "preset": "hizli", "device": "cpu", "config": bad})
    assert r.status_code == 422 and "model.dim" in r.json()["detail"]
    r = tclient.post("/api/training/runs", json={"shards": ["/etc/passwd"], "preset": "hizli", "device": "cpu"})
    assert r.status_code == 403
    r = tclient.post("/api/training/autotune", json={"shards": [shard], "preset": "hizli", "device": "cpu"})
    assert r.status_code == 200 and r.json()["tuned"]["values"]["train.precision"] == "32-true"


def test_probe_cpu_measures_step_time(tclient, shard_dir):
    cfg = tiny_config(tclient)
    r = tclient.post("/api/training/autotune", json={"shards": [str(shard_dir / "tiny.h5")], "preset": "hizli",
                                                     "device": "cpu", "config": cfg, "probe": True, "time_budget_h": 0.5})
    assert r.status_code == 200, r.text
    pid_ = r.json()["probe_id"]
    t0 = time.time()
    while True:
        s = tclient.get(f"/api/training/autotune/{pid_}").json()
        if s["status"] != "running":
            break
        assert time.time() - t0 < 180
        time.sleep(0.3)
    assert s["status"] == "done", s
    assert s["result"]["seconds_per_step"] > 0 and s["progress"]
    tuned = s["tuned"]
    assert tuned["method"] == "probe" and tuned["values"]["train.max_steps"] >= 100


def test_train_metrics_eval_and_model_list(tclient, shard_dir):
    shard = str(shard_dir / "tiny.h5")
    cfg = tiny_config(tclient, steps=12)
    r = tclient.post("/api/training/runs", json={"name": "t1", "shards": [shard], "preset": "hizli", "device": "cpu",
                                                 "config": cfg, "eval_max_exc": 2,
                                                 "autotune": {"values": {"data.batch_size": 2}, "reasons": {}}})
    assert r.status_code == 200, r.text
    run = r.json()
    assert run["status"] in tr.ACTIVE and run["can_stop"]
    rid = run["id"]
    # dataset.json: original shard paths + family keys (the Demo tab matches runs to shard families by it)
    from backend.app.demo import family_key, read_shard_meta
    dsj = json.loads((Path(run["path"]) / "dataset.json").read_text())
    meta = read_shard_meta(shard)
    assert meta is not None
    assert dsj["files"] == [str(Path(shard).resolve())] and dsj["family_keys"] == [family_key(meta)] and dsj["profile"] == meta.profile
    assert tclient.post("/api/training/runs", json={"name": "t1b", "shards": [shard], "preset": "hizli",
                                                    "device": "cpu", "config": cfg}).status_code == 409   # one at a time
    done = wait_status(tclient, rid, ("finished", "failed"))
    log = "\n".join(tclient.get(f"/api/training/runs/{rid}/log").json()["lines"])
    assert done["status"] == "finished", (done, log[-3000:])
    m = tclient.get(f"/api/training/runs/{rid}/metrics").json()
    assert m["source"] == "metrics.jsonl" and m["train"]["step"] and max(m["train"]["step"]) == 12
    assert {"total", "sigma", "F", "coef", "sector"} <= set(m["train"]["series"])
    assert {"loss", "sigma", "F", "sector"} <= set(m["val"]["series"]) and m["lr"]["value"]
    s = m["run"]
    assert s["step"] == 12 and s["total_steps"] == 12 and s["best"] and s["has_checkpoint"]
    ev = s["eval"]
    assert ev and ev.get("finished") and "val" in ev["splits"] and "test" in ev["splits"], ev
    assert np.isfinite(ev["splits"]["test"]["coef_rel_l2"]) and np.isfinite(ev["splits"]["test"]["rms_db"])
    rc = tclient.get(f"/api/training/runs/{rid}/config").json()
    assert rc["config"]["model"]["dim"] == 16 and any(d["key"] == "model.dim" for d in rc["diff"])
    assert rc["autotune"]["values"]["data.batch_size"] == 2
    runs = tclient.get("/api/training/runs").json()["runs"]
    assert any(x["id"] == rid for x in runs)
    models = tclient.get("/api/datasets").json()["models"]
    assert any(Path(x["path"]).name == "t1" for x in models)          # appears in the model lists at once


def test_stop_then_resume(tclient, shard_dir):
    shard = str(shard_dir / "tiny.h5")
    cfg = tiny_config(tclient, steps=100000, **{"train.trainer_kwargs": {"val_check_interval": 1000000,
                                                                         "check_val_every_n_epoch": None}})
    r = tclient.post("/api/training/runs", json={"name": "t2", "shards": [shard], "preset": "hizli", "device": "cpu",
                                                 "config": cfg, "eval_currents": False})
    assert r.status_code == 200, r.text
    rid = r.json()["id"]
    wait_status(tclient, rid, ("training",))
    t0 = time.time()
    while tclient.get(f"/api/training/runs/{rid}").json()["step"] < 3:
        assert time.time() - t0 < 120
        time.sleep(0.3)
    s = tclient.post(f"/api/training/runs/{rid}/stop").json()
    assert s["status"] in ("stopping", "stopped")
    done = wait_status(tclient, rid, ("stopped", "failed", "finished"), timeout=120)
    assert done["status"] == "stopped", done
    assert "last.ckpt" in done["checkpoints"] and done["can_resume"]
    step0 = done["step"]
    r = tclient.post(f"/api/training/runs/{rid}/resume", json={"max_steps": step0 + 6})
    assert r.status_code == 200, r.text
    fin = wait_status(tclient, rid, ("finished", "failed"))
    assert fin["status"] == "finished" and fin["step"] == step0 + 6, fin


def test_resumed_run_hides_the_previous_error(tmp_path):
    """While a resumed worker stages / prepares, progress.json still carries the error of the stopped attempt
    (e.g. SIGTERMException); the UI shows only the running worker's own status."""
    import json
    import os
    from types import SimpleNamespace

    from app.training import TrainingManager
    run = tmp_path / "run"
    run.mkdir()
    (run / "ui_job.json").write_text(json.dumps({"pid": os.getpid(), "created": 0}))
    (run / "status.json").write_text(json.dumps({"status": "staging", "copied_bytes": 1}))
    (run / "progress.json").write_text(json.dumps({"status": "failed", "error": "SIGTERMException: "}))
    m = TrainingManager.__new__(TrainingManager)
    m.host, m._procs = None, {}
    m._alive = lambda run, job: True
    out = m.status_of(run)
    assert out["status"] == "staging" and out["error"] is None
    m._alive = lambda run, job: False                         # a dead worker: the last error is shown
    (run / "status.json").write_text(json.dumps({"status": "failed"}))
    assert m.status_of(run)["error"] == "SIGTERMException: "


def test_anchored_training_from_ui(tclient, shard_dir):
    """The UI preset trains both paths, reloads the checkpoint and evaluates unseen designs."""
    configs = {}
    for variant in ("Anchored", "XAttn", "Interp"):
        q = {"preset": "anchored", "variant": variant, "device": "cpu"}
        resp = tclient.get("/api/training/config", params=q)
        assert resp.status_code == 200, resp.text
        cfg = resp.json()["config"]
        assert cfg["model"]["decoder"] == variant.lower()
        configs[variant] = cfg
    assert configs["Anchored"]["data"] == configs["XAttn"]["data"] == configs["Interp"]["data"]
    cfg = configs["Anchored"]
    cfg["data"].update(token_budget=32, val_fraction=0, prepare_workers=0)
    cfg["model"].update(n_anchors=16, dec_chunk=40)
    cfg["train"].update(max_steps=5, warmup_steps=1, rwg_queries=30, full_field_every=2,
                        log_every_n_steps=1, trainer_kwargs={"val_check_interval": 5, "check_val_every_n_epoch": None})
    r = tclient.post("/api/training/runs", json={"name": "anchored-test", "preset": "anchored", "variant": "Anchored",
                      "device": "cpu", "shards": [str(shard_dir / "tiny.h5")], "config": cfg, "eval_max_exc": 2})
    assert r.status_code == 200, r.text
    rid = r.json()["id"]
    row = wait_status(tclient, rid, ("finished", "failed", "stopped"))
    assert row["status"] == "finished", tclient.get(f"/api/training/runs/{rid}/log").json()["lines"][-35:]
    assert row["best"] and row["has_checkpoint"]
    assert np.isfinite(row["eval"]["splits"]["test"]["coef_rel_l2"])
    assert np.isfinite(row["eval"]["splits"]["test"]["rms_db"])
    series = tclient.get(f"/api/training/runs/{rid}/metrics").json()["train"]["series"]
    assert max(series["query_step"]) > 0
    assert "query_rel" in series and "coef_rel" in series


def test_partial_current_labels(tmp_path):
    import h5py
    from rka_surrogate.data import RcsDataset, collate

    path = make_shard(tmp_path / "partial.h5", splits=("train",))
    with h5py.File(path, "r+") as f:
        g = f["designs/d000000"]
        g.attrs["coeff_freqs_exported"] = [0]
        g["coeff_re"][0, 0, 0] = np.nan
    ds = RcsDataset(str(path), dict(token_budget=32, max_coef_exc=8, n_exc_per_item=10),
                    splits=["train"], mode="train", with_coefficients=True)
    samples = {ds[i]["freq_idx"]: ds[i] for i in range(len(ds))}
    assert samples[1]["coef_mask"].size == 0
    assert (~samples[0]["coef_mask"]).sum() == 1
    b = collate([samples[0], samples[1]])
    assert b["coef_mask"].sum() == samples[0]["coef_mask"].sum() > 0
    assert torch.isfinite(b["coef_re"]).all()
