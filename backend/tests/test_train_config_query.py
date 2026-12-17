"""Training-config schema / validation of the AB-UPT query decoder (model.decoder=query) and its sunum variant."""
from __future__ import annotations

import pytest

from backend.app import train_config as tcfg


def test_query_keys_validate_and_have_help():
    cfg = tcfg.preset_config("hizli", "cpu")
    for k, v in {"model.backbone": "anchor", "model.decoder": "query", "data.n_query": 2048, "model.query_chunk": 4096,
                 "model.query_farfield": False, "loss.coef_tok": 0.5, "data.query": True}.items():
        tcfg.set_dotted(cfg, k, v)
    ok, errs = tcfg.validate(cfg)
    assert errs == [], errs
    assert ok["model"]["decoder"] == "query" and ok["data"]["n_query"] == 2048 and ok["loss"]["coef_tok"] == 0.5
    sch = {e["key"]: e for e in tcfg.schema(cfg)}
    assert "query" in sch["model.decoder"]["choices"]
    for k in ("data.n_query", "model.query_chunk", "model.query_farfield", "loss.coef_tok", "data.query"):
        assert sch[k]["help"], k
    assert sch["data.query"]["read_only"]                  # derived from model.decoder
    assert sch["loss.coef_tok"]["type"] == "float" and sch["data.n_query"]["type"] == "int"
    assert sch["model.query_farfield"]["type"] == "bool"


def test_query_key_errors():
    cfg = tcfg.preset_config("hizli", "cpu")
    for k, v in {"model.backbone": "galerkin", "model.decoder": "query", "data.n_query": -1, "model.query_chunk": 0,
                 "loss.coef_tok": -0.1, "model.query_farfield": "x"}.items():
        tcfg.set_dotted(cfg, k, v)
    _, errs = tcfg.validate(cfg)
    text = " | ".join(errs)
    for frag in ("data.n_query: en az", "model.query_chunk: en az", "loss.coef_tok: en az", "model.query_farfield: evet",
                 "backbone anchor"):
        assert frag in text, text


def test_sunum_query_variant():
    sw = tcfg.sunum_sweep()
    if sw is None:
        pytest.skip("prime_akim.yaml not in this checkout")
    assert "akim_query" in sw["variants"]
    sunum = next(p for p in tcfg.presets() if p["id"] == "sunum")
    assert {"akim_T4096", "akim_T8192", "akim_query"} <= set(sunum["variants"])
    for dev in ("cpu", "gpu"):
        cfg = tcfg.preset_config("sunum", dev, "akim_query")
        _, errs = tcfg.validate(cfg)
        assert errs == [], (dev, errs)
        f = tcfg.flatten(cfg)
        assert f["model.decoder"] == "query" and f["model.backbone"] == "anchor"
        assert f["data.token_budget"] == 4096 and f["data.n_query"] == 4096
        assert f["loss.coef"] == 3.0 and f["train.monitor"] == "val/coef_rel" and f["train.val_coef"]
