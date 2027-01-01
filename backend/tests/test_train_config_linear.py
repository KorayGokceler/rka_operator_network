"""Training-config schema / validation of the linear excitation head (model.head=linear)."""
from __future__ import annotations

from backend.app import autotune as at
from backend.app import train_config as tcfg


def _validate(**kv):
    cfg = tcfg.preset_config("hizli", "cpu")
    for k, v in kv.items():
        tcfg.set_dotted(cfg, k.replace("__", "."), v)
    return cfg, *tcfg.validate(cfg)


def test_linear_head_is_a_choice_and_film_stays_the_default():
    cfg, ok, errs = _validate()
    sch = {e["key"]: e for e in tcfg.schema(cfg)}
    assert errs == [] and ok["model"]["head"] == "film"
    assert sch["model.head"]["choices"] == ["film", "linear"]
    assert all(sch[f"model.{k}"]["help"] for k in ("head", "lin_dim", "lin_blocks", "lin_heads", "lin_rank"))
    _, ok, errs = _validate(model__head="linear", model__po_residual=False)
    assert errs == [] and ok["model"]["head"] == "linear"


def test_linear_head_errors():
    for bad in (dict(model__decoder="xattn"), dict(model__head_mix_layers=1), dict(model__lin_dim=30)):
        errs = _validate(model__head="linear", **bad)[2]
        assert any("linear" in e or "lin_dim" in e for e in errs), (bad, errs)
    assert any("model.head" in e for e in _validate(model__head="mlp")[2])


def test_linear_head_with_queries():
    errs = _validate(model__head="linear", model__decoder="query", model__backbone="anchor")[2]
    assert errs == []
    errs = _validate(model__head="linear", model__decoder="query", model__backbone="galerkin")[2]
    assert any("anchor" in e for e in errs)


def test_uav_preset_of_our_own_model():
    p = next(p for p in tcfg.presets() if p["id"] == "iha_1m_dogrusal")
    assert p["variants"] == ["dogrusal", "dogrusal_12", "dogrusal_kucuk"] and not p["hidden"]
    n = {}
    for v in p["variants"]:
        for dev in ("cpu", "gpu"):
            cfg = tcfg.preset_config(p["id"], dev, v)
            assert tcfg.validate(cfg)[1] == [], (v, dev)
        m, d = cfg["model"], cfg["data"]
        assert (m["arch"], m["head"], m["decoder"], m["backbone"]) == ("rcs", "linear", "query", "anchor")
        assert m["po_residual"] is False and m["grad_checkpoint"] is True
        assert d["token_budget"] == 65536 and d["n_query"] == 16384 and m["n_anchors"] == 16384
        assert all(cfg["loss"][k] == 0.0 for k in ("sigma", "F", "sector", "rank"))      # currents only in training
        n[v] = tcfg.model_size(m)["n_params"]
    assert n["dogrusal_kucuk"] < 5e6 < n["dogrusal"] < 8e6 < 11e6 < n["dogrusal_12"] < 13e6
    # a 40 GB GPU takes it at batch 1; the estimate is +-2x
    gib = 2 ** 30
    hw = {"gpus": [{"index": 0, "name": "NVIDIA A100", "memory_total_bytes": 40 * gib, "memory_free_bytes": 39 * gib,
                    "bf16": True}], "cpu_count": 12, "ram_available_bytes": 78 * gib}

    class S:
        data_dir = "/tmp"

    f = tcfg.flatten(tcfg.preset_config(p["id"], "gpu"))
    r = at.tune(f, hw, {"n_rwg_max": 1_067_000, "n_designs": 224}, "gpu", S(), n_params=n["dogrusal"])
    get = lambda k: r["values"].get(k, f[k])                                   # noqa: E731
    assert get("data.batch_size") == 1 and get("data.n_exc_per_item") == 8 and get("model.grad_checkpoint") is True
    b = at.estimate_step_bytes(f, 1, 8, 8, True, 1_067_000, True, n["dogrusal"])
    assert 8 * gib < b < 28 * gib
