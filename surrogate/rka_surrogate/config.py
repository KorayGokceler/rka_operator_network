"""YAML config with dotted --override (same usage as rf_cavity_neural_operator@48c60b6 src/config.py)."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


class ConfigDict(dict):
    """Dict with attribute access (cfg.model.dim)."""

    def __getattr__(self, key):
        try:
            v = self[key]
        except KeyError:
            raise AttributeError(key) from None
        if isinstance(v, dict) and not isinstance(v, ConfigDict):
            v = ConfigDict(v)
            self[key] = v
        return v

    def __setattr__(self, key, val):
        self[key] = val


def parse_overrides(items) -> dict:
    """['model.dim=64', 'data.shards=[a,b]'] -> {'model.dim': 64, ...} (values parsed as YAML)."""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"override must be key=value: {it!r}")
        k, v = it.split("=", 1)
        val = yaml.safe_load(v)
        if isinstance(val, str):          # YAML 1.1 reads "3e-4" as a string
            try:
                val = float(val)
            except ValueError:
                pass
        out[k.strip()] = val
    return out


def load_config(path=None, overrides=None) -> ConfigDict:
    p = Path(path) if path else DEFAULT_CONFIG
    if not p.exists():
        raise FileNotFoundError(p)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    for dotted, val in (overrides or {}).items():
        d = cfg
        keys = dotted.split(".")
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = val
    return ConfigDict(cfg)


ARCHS = ("rcs", "abupt")
FARFIELD_TERMS = ("sigma", "F", "sector", "rank")       # loss terms that need the far field (every RWG)


def resolve_derived(cfg: dict) -> dict:
    """Settings implied by others (in place, returns cfg): model.decoder=xattn needs data.fine_features;
    model.decoder=query (AB-UPT query decoder, anchor backbone only) needs data.fine_features (evaluation decodes every
    RWG) and data.query (the training dataset ships random query RWGs, data.n_query per item); with the loss weights
    sigma, F, sector and rank all 0 also data.compact (training items hold only the token and query RWGs; no far field);
    data.anchors=auto -> model.n_anchors for the anchor backbone (else off).

    model.arch=abupt (AbuptOperator, paper-faithful AB-UPT): data.abupt (the dataset ships random anchor / geometry
    point / supernode indices and the labels at the anchors), data.fine_features (every RWG's features: anchors,
    queries and the full decoding read them), data.query off (the RcsOperator query-decoder batch keys are not used;
    AB-UPT queries come from data.n_query in the abupt batch) and data.anchors off (no FPS anchor precompute);
    model.decoder / model.backbone are not used by that architecture."""
    m = cfg.get("model") or {}
    arch = m.get("arch", "rcs") or "rcs"
    if arch not in ARCHS:
        raise ValueError(f"model.arch must be one of {ARCHS}, got {arch!r}")
    if arch == "abupt":
        d = cfg.setdefault("data", {})
        d.update(abupt=True, fine_features=True, query=False, anchors=None)
        # training steps read only their anchors, queries and geometry points; a full step (ff_every) reads every RWG
        d["compact"] = not int((cfg.get("train") or {}).get("ff_every", 0) or 0)
        return cfg
    if (cfg.get("data") or {}).get("abupt"):          # derived key of an abupt config reused with another arch
        cfg["data"]["abupt"] = False
    dec = m.get("decoder", "interp")
    if dec == "xattn":
        cfg.setdefault("data", {})["fine_features"] = True
    elif dec == "query":
        if m.get("backbone", "galerkin") != "anchor":
            raise ValueError(f"model.decoder=query needs model.backbone=anchor (got {m.get('backbone', 'galerkin')!r})")
        d = cfg.setdefault("data", {})
        d["fine_features"] = True
        d["query"] = True
        # no loss term on the far field: a training step uses its tokens and queries only, never the whole surface
        ls = cfg.get("loss") or {}
        d["compact"] = int(d.get("n_query") or 0) > 0 and "sigma" in ls and \
            not any(float(ls.get(k) or 0.0) for k in FARFIELD_TERMS)
    d = cfg.get("data") or {}
    if d.get("anchors") == "auto":      # precompute exactly the anchors the model uses (anchor backbone only)
        m = cfg.get("model") or {}
        d["anchors"] = int(m.get("n_anchors", 256)) if m.get("backbone") == "anchor" else None
    return cfg


def to_plain(cfg) -> dict:
    return deepcopy({k: (to_plain(v) if isinstance(v, dict) else v) for k, v in dict(cfg).items()})
