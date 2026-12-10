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
        out[k.strip()] = yaml.safe_load(v)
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


def to_plain(cfg) -> dict:
    return deepcopy({k: (to_plain(v) if isinstance(v, dict) else v) for k, v in dict(cfg).items()})
