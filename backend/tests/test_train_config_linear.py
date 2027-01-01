"""Training-config schema / validation of the linear excitation head (model.head=linear)."""
from __future__ import annotations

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
