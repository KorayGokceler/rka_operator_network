"""Training-config schema / validation / model size / memory estimate of the AB-UPT architecture (model.arch=abupt)
and its sunum variants akim_abupt / akim_abupt_q."""
from __future__ import annotations

import pytest

from backend.app import autotune as at
from backend.app import train_config as tcfg

GIB = 2 ** 30


def _sunum():
    sw = tcfg.sunum_sweep()
    if sw is None:
        pytest.skip("prime_akim.yaml not in this checkout")
    return sw


def test_sunum_preset_shows_and_validates_the_abupt_variants():
    sw = _sunum()
    assert {"akim_abupt", "akim_abupt_q"} <= set(sw["variants"])
    sunum = next(p for p in tcfg.presets() if p["id"] == "sunum")
    assert {"akim_T4096", "akim_T8192", "akim_query", "akim_abupt", "akim_abupt_q"} <= set(sunum["variants"])
    assert sunum["variants"][0] == "akim_T4096"                  # the default variant is unchanged
    for v, nq in (("akim_abupt", 0), ("akim_abupt_q", 16384)):
        for dev in ("cpu", "gpu"):
            cfg = tcfg.preset_config("sunum", dev, v)
            _, errs = tcfg.validate(cfg)
            assert errs == [], (v, dev, errs)
            f = tcfg.flatten(cfg)
            assert f["model.arch"] == "abupt" and f["model.dim"] == 192 and f["model.n_heads"] == 3
            assert f["model.n_blocks"] == 12 and f["data.n_anchor"] == 16384 and f["data.n_query"] == nq
            assert f["data.batch_size"] == 1 and f["train.optimizer"] == "lion" and f["train.lr"] == 5e-5
            assert f["train.weight_decay"] == 0.05 and f["train.warmup_steps"] == 5000 == 0.05 * f["train.max_steps"]
            assert f["train.min_lr_ratio"] * f["train.lr"] == pytest.approx(1e-6)          # cosine to 1e-6
            assert f["train.gradient_clip_val"] == 1.0 and f["train.ema_decay"] == 0.9999
            assert f["train.monitor"] == "val/coef_rel" and f["train.val_coef"] and f["train.ff_every"] == 0


def test_abupt_keys_have_types_choices_and_help():
    cfg = tcfg.preset_config("hizli", "cpu")
    f = tcfg.flatten(cfg)
    assert f["train.optimizer"] == "adamw" and f["train.ff_every"] == 0 and f["data.n_anchor"] == 16384
    assert "model.arch" not in f                               # no default handed to the model
    sch = {e["key"]: e for e in tcfg.schema(cfg)}
    assert sch["model.arch"]["choices"] == ["rcs", "abupt"]
    assert sch["train.optimizer"]["choices"] == ["adamw", "lion"]
    assert sch["data.abupt"]["read_only"]
    for k, t in (("data.n_anchor", "int"), ("data.geo_points", "int"), ("data.geo_supernodes", "int"),
                 ("data.geo_max_degree", "int"), ("data.eval_seed", "int"), ("train.ff_every", "int"),
                 ("model.mlp_ratio", "int"), ("model.geo_blocks", "int"), ("model.geo_max_degree", "int"),
                 ("train.optimizer", "str"), ("model.arch", "str"), ("data.geo_radius", "any")):
        assert sch[k]["type"] == t, k
        assert sch[k]["help"], k
    assert sch["train.ff_every"]["min"] == 0 and sch["data.n_anchor"]["min"] == 1


def test_abupt_validation_messages():
    cfg = tcfg.preset_config("hizli", "cpu")
    for k, v in {"model.arch": "abupt", "data.n_anchor": 0, "data.geo_points": 100, "data.geo_supernodes": 200,
                 "data.geo_radius": "x", "train.optimizer": "sgd", "train.ff_every": -1}.items():
        tcfg.set_dotted(cfg, k, v)
    _, errs = tcfg.validate(cfg)
    text = " | ".join(errs)
    for frag in ("data.n_anchor: en az", "çapa RWG", "data.geo_supernodes data.geo_points", "data.geo_radius: 'auto'",
                 "train.optimizer: şunlardan", "train.ff_every: en az"):
        assert frag in text, text
    # far-field steps only for abupt; memory sanity check of batch x (anchors + queries)
    cfg = tcfg.preset_config("hizli", "cpu")
    tcfg.set_dotted(cfg, "train.ff_every", 5)
    _, errs = tcfg.validate(cfg)
    assert any("train.ff_every yalnız model.arch abupt" in e for e in errs), errs
    cfg = tcfg.preset_config("sunum", "gpu", "akim_abupt") if tcfg.sunum_sweep() else tcfg.preset_config("hizli", "gpu")
    for k, v in {"model.arch": "abupt", "data.batch_size": 64, "data.n_anchor": 1 << 20, "data.n_query": 1 << 20}.items():
        tcfg.set_dotted(cfg, k, v)
    _, errs = tcfg.validate(cfg)
    assert any("ara bellek" in e for e in errs), errs
    # valid abupt settings; a numeric radius as text is normalised; the decoder / backbone rule does not apply
    cfg = tcfg.preset_config("hizli", "cpu")
    for k, v in {"model.arch": "abupt", "model.decoder": "query", "model.backbone": "galerkin",
                 "data.geo_radius": "0,05", "train.ff_every": 10, "train.optimizer": "lion"}.items():
        tcfg.set_dotted(cfg, k, v)
    ok, errs = tcfg.validate(cfg)
    assert errs == [], errs
    assert ok["data"]["geo_radius"] == pytest.approx(0.05) and ok["train"]["optimizer"] == "lion"
    # a model-only check (the /model-size endpoint): no data keys, no cross-key errors
    _, errs = tcfg.validate({"model": {"arch": "abupt", "dim": 192, "n_heads": 3}})
    assert errs == [], errs


def test_model_size_uses_build_model():
    m = tcfg.preset_config("hizli", "cpu")["model"]
    r = tcfg.model_size(tcfg.resolve_model(dict(m, arch="rcs")))
    assert r["error"] is None
    from rka_surrogate.model import RcsOperator
    assert r["n_params"] == sum(p.numel() for p in RcsOperator(**tcfg.resolve_model(m)).parameters())
    sw = tcfg.sunum_sweep()
    cfg = tcfg.preset_config("sunum", "gpu", "akim_abupt") if sw and "akim_abupt" in sw["variants"] else None
    if cfg is None:
        pytest.skip("no akim_abupt variant")
    try:
        from rka_surrogate.abupt import AbuptOperator  # noqa: F401
        from rka_surrogate.model import build_model  # noqa: F401
    except ImportError:
        r = tcfg.model_size(tcfg.resolve_model(cfg["model"]))
        assert r["n_params"] is None and "abupt" in r["error"]           # a clear message, no crash
        return
    r = tcfg.model_size(tcfg.resolve_model(cfg["model"]))
    assert r["error"] is None and 3e6 < r["n_params"] < 3e7, r              # ViT-tiny trunk + head (paper: 6.7-8.8M)


def test_abupt_memory_estimate_and_batch():
    sw = _sunum()
    if "akim_abupt" not in sw["variants"]:
        pytest.skip("no akim_abupt variant")
    f = tcfg.flatten(tcfg.preset_config("sunum", "gpu", "akim_abupt"))
    fq = tcfg.flatten(tcfg.preset_config("sunum", "gpu", "akim_abupt_q"))
    N = 66500
    e = at.estimate_step_bytes(dict(f, **{"train.precision": "bf16-mixed"}), 1, 32, 16, False, N, True, 8_000_000)
    eq = at.estimate_step_bytes(dict(fq, **{"train.precision": "bf16-mixed"}), 1, 32, 16, False, N, True, 8_000_000)
    assert 0.5 * GIB < e < eq < 12 * GIB                         # fits a 16-24 GB GPU (paper: ~4 GB on DrivAerML)
    ff = at.estimate_step_bytes(dict(f, **{"train.precision": "bf16-mixed", "train.ff_every": 10}), 1, 32, 16, False, N,
                                True, 8_000_000)
    assert ff > e
    hw = {"gpus": [{"index": 0, "name": "NVIDIA L4", "memory_total_bytes": 24 * GIB, "memory_free_bytes": 23 * GIB,
                    "bf16": True}], "cpu_count": 8, "ram_available_bytes": 32 * GIB}

    class S:
        data_dir = "/tmp"

    r = at.tune(f, hw, {"n_rwg_max": N}, "gpu", S())
    assert r["values"]["data.batch_size"] == 1 and r["values"]["model.grad_checkpoint"] is False, r["reasons"]
    assert not r["notes"] or all("bellek çok dar" not in n for n in r["notes"])
    # the other architectures still plan larger batches
    rh = at.tune(tcfg.flatten(tcfg.preset_config("hizli", "gpu")), hw, {"n_rwg_max": 480}, "gpu", S())
    assert rh["values"]["data.batch_size"] > 1


def test_iha_1m_preset():
    p = next(p for p in tcfg.presets() if p["id"] == "iha_1m")
    assert p["variants"][0] == "iha_8m"
    n = {}
    for v in p["variants"]:
        for dev in ("cpu", "gpu"):
            cfg = tcfg.preset_config("iha_1m", dev, v)
            assert tcfg.validate(cfg)[1] == [], (v, dev)
        assert cfg["model"]["arch"] == "abupt" and cfg["data"]["val_fraction"] == 0.0
        assert cfg["train"]["trainer_kwargs"]["val_check_interval"] == 4000
        n[v] = tcfg.model_size(cfg["model"])["n_params"]
    assert 8.0e6 < n["iha_8m"] < 8.3e6 and n["iha_8m_16k"] == n["iha_8m"] and 2.4e6 < n["iha_3m"] < 2.8e6
    with pytest.raises(ValueError, match="İHA"):
        tcfg.preset_config("iha_1m", "gpu", "yok")
    # an A100: batch 1 without recomputation, validation about every half hour
    hw = {"gpus": [{"index": 0, "name": "NVIDIA A100", "memory_total_bytes": 40 * GIB, "memory_free_bytes": 39 * GIB,
                    "bf16": True}], "cpu_count": 12, "ram_available_bytes": 78 * GIB}

    class S:
        data_dir = "/tmp"

    f = tcfg.flatten(tcfg.preset_config("iha_1m", "gpu"))
    probe = {"ok": True, "batch_size": 1, "n_exc_per_item": 8, "exc_chunk": 16, "grad_checkpoint": False,
             "seconds_per_step": 0.4, "peak_bytes": 12 * GIB, "free_bytes": 39 * GIB, "budget_bytes": 29 * GIB}
    r = at.tune(f, hw, {"n_rwg_max": 1_494_384, "n_designs": 224}, "gpu", S(), time_budget_s=6 * 3600, probe=probe)
    assert r["values"]["data.num_workers"] == 4 and r["values"]["data.batch_size"] == 1
    assert 3500 <= r["values"]["train.trainer_kwargs"]["val_check_interval"] <= 4500
    r = at.tune(f, hw, {"n_rwg_max": 1_494_384, "n_designs": 224}, "gpu", S())
    assert r["values"]["model.grad_checkpoint"] is False, r["reasons"]
