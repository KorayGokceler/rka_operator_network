"""Surrogate training configuration for the web UI: presets, the editable key schema (types, choices, help text taken
from the YAML comments of surrogate/configs/*.yaml), validation with Turkish messages, and the model size.

A config is the nested dict ``rka_surrogate.train.train_one`` takes (sections data / model / loss / train / metrics +
seed / exp_name / log_dir). The UI works with flat dotted keys ("model.dim"); ``flatten`` / ``unflatten`` convert.
"""
from __future__ import annotations

import copy
import json
import re
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from . import REPO_ROOT

SURROGATE_DIR = REPO_ROOT / "surrogate"
CONFIG_DIR = SURROGATE_DIR / "configs"
SUNUM_SWEEP = CONFIG_DIR / "sweeps" / "prime_akim.yaml"
SECTIONS = ("data", "model", "loss", "train", "metrics")
SECTION_TITLES = {"general": "Genel", "data": "Veri", "model": "Model", "loss": "Kayıp fonksiyonu", "train": "Eğitim",
                  "metrics": "Metrikler"}
READ_ONLY = {"data.shards", "exp_name", "log_dir"}            # set by the backend (shard selection, run directory)
DICT_KEYS = {"train.trainer_kwargs"}                          # edited as one YAML mapping

CHOICES: dict[str, list[Any]] = {
    "model.backbone": ["galerkin", "transolver", "anchor"],
    "model.decoder": ["interp", "xattn", "anchored"],
    "train.schedule": ["cosine", "wsd", "onecycle", "constant"],
    "train.monitor": ["val/loss", "val/coef_rel"],
    "train.precision": ["auto", "32-true", "16-mixed", "bf16-mixed"],
    "train.accelerator": ["auto", "cpu", "gpu"],
    "train.matmul_precision": ["highest", "high", "medium"],
    "data.token_method": ["auto", "fps", "voxel"],
}
# keys the YAML files do not carry (or carry as null): type, nullability, help
EXTRA_KEYS: dict[str, dict[str, Any]] = {
    "data.train_freq_indices": {"type": "list", "nullable": True, "default": None,
                                "help": "frequency indices used for TRAINING only (null = all); val / test keep data.freq_indices"},
    "data.freq_indices": {"type": "list", "nullable": True, "default": None, "help": "frequency indices of the shards used (null = all)"},
    "data.val_fraction": {"type": "float", "default": 0.0,
                          "help": "fraction of the train designs moved to val (hash of the design id; 0 = shard splits only)"},
    "data.design_ids": {"type": "list", "nullable": True, "default": None, "help": "only these design ids (null = all)"},
    "data.preload": {"type": "bool", "default": True, "help": "compute the per-design features before training starts"},
    "data.prepare_workers": {"type": "int", "nullable": True, "default": None,
                             "help": "processes that build the per-design features in parallel (null = CPU count - 1; 0 = serial)"},
    "data.pin_memory": {"type": "bool", "default": False, "help": "DataLoader pin_memory (GPU: asynchronous host -> device copies)"},
    "data.prefetch_factor": {"type": "int", "nullable": True, "default": None, "help": "batches prefetched per DataLoader worker"},
    "data.anchors": {"type": "any", "nullable": True, "default": None,
                     "help": "auto: precompute the model's FPS anchors once per design (anchor backbone; GPU speed)"},
    "data.token_budget": {"type": "int", "nullable": True},
    "data.cache_dir": {"type": "str", "nullable": True},
    "model.fine_chunk": {"type": "int", "nullable": True},
    "model.freq_terms": {"type": "int", "default": 6,
                         "help": "sin/cos(2^i/2 log kL) terms of the frequency embedding (3: smoother between trained kL)"},
    "model.fused_head": {"type": "bool", "default": False, "help": "GPU efficiency: fused FiLM + head matmul (exact algebra)"},
    "model.fused_mp": {"type": "bool", "default": False, "help": "GPU efficiency: fused local message passing (exact algebra)"},
    "model.compile": {"type": "bool", "default": False, "help": "torch.compile hot parts (~1-3 min compile; try once, keep if faster)"},
    "train.rwg_queries": {"type": "int", "default": 0,
                          "help": "Akım adımında tasarım başına örneklenen RWG sayısı. 0 tüm ağı kullanır."},
    "train.full_field_every": {"type": "int", "default": 1,
                               "help": "Her kaç adımda tam uzak alan hesaplanır? 1 her adımda hesaplar."},
    "train.edge_fraction": {"type": "float", "default": 0.0,
                            "help": "Keskin kenarlardan örnekleme payı. Kayıp seçim olasılığına göre düzeltilir."},
    "train.current_only_steps": {"type": "int", "default": 0,
                                 "help": "Başlangıçta yalnızca akım katsayılarıyla eğitilecek adım sayısı."},
    "train.schedule": {"type": "str", "default": "cosine"},
    "train.min_lr_ratio": {"type": "float", "default": 0.01},
    "train.decay_frac": {"type": "float", "default": 0.2},
    "train.ema_decay": {"type": "float", "default": 0.0},
    "train.ema_val_raw": {"type": "bool", "default": True},
    "train.val_coef": {"type": "bool", "default": False},
    "train.val_coef_exc": {"type": "int", "default": 16},
    "train.monitor": {"type": "str", "default": "val/loss"},
    "train.matmul_precision": {"type": "str", "nullable": True, "default": None,
                               "help": "high: TF32 matmuls on Ampere+ for the fp32 parts (null = torch default)"},
    "train.progress_bar": {"type": "bool", "default": True, "help": "Lightning progress bar in the log (off in the UI)"},
    "train.check_val_every_n_epoch": {"type": "int", "nullable": True},
    "train.ckpt_every_min": {"type": "float", "default": 15,
                             "help": "also write last.ckpt every N minutes of training, independent of validation "
                                     "('Devam ettir' resumes from it; 0 = only at validation)"},
    "train.metrics_jsonl": {"type": "bool", "default": True, "help": "write <run>/metrics.jsonl (loss curves of the web UI)"},
    "train.trainer_kwargs": {"type": "dict", "default": {},
                             "help": "further pytorch_lightning.Trainer options, e.g. {val_check_interval: 500, "
                                     "check_val_every_n_epoch: null, limit_val_batches: 24}"},
}
# help of keys without a YAML comment
FALLBACK_HELP = {
    "exp_name": "çalışma adı (arayüzde eğitim adından gelir)", "log_dir": "çalışma klasörünün üst klasörü (model klasörü)",
    "seed": "rastgelelik tohumu (ağırlık başlatma, örnekleme)",
    "data.batch_size": "adım başına (tasarım, frekans) öğesi sayısı", "data.label_seed": "kısmi etiket seçiminin tohumu",
    "data.train_splits": "eğitimde kullanılan bölümler", "data.val_splits": "doğrulama bölümleri",
    "data.val_fraction": "doğrulamaya ayrılan eğitim tasarımı oranı (shard'larda val yoksa)",
    "data.prepare_workers": "öznitelik hazırlığında paralel süreç sayısı (boş = çekirdek − 1; 0 = sıralı)",
    "data.test_splits": "test bölümleri (yalnız son değerlendirme)",
    "model.dim": "gövde genişliği (token gömme boyutu)", "model.n_heads": "dikkat başı sayısı (dim'i tam bölmeli)",
    "model.rff_dim": "rastgele Fourier öznitelik boyutu", "model.head_dim": "uyarım başlığının gizli genişliği",
    "model.head_layers": "uyarım başlığının katman sayısı", "model.cond_dim": "uyarım koşullama (FiLM) boyutu",
    "model.dec_heads": "xattn çözücüsünün baş sayısı", "model.head_mix_heads": "başlık karıştırma baş sayısı",
    "model.head_mix_slices": "başlık karıştırma dilim sayısı",
    "loss.sigma": "σ (dB) kayıp ağırlığı", "loss.F": "uzak alan F (karmaşık) kayıp ağırlığı",
    "loss.coef": "RWG katsayısı (yüzey akımı) kayıp ağırlığı", "loss.sector": "burun sektörü ortalaması kayıp ağırlığı",
    "loss.lobe_weight": "lob ağırlığı (güçlü saçılma yönleri daha ağır)",
    "loss.sector_deg": "burun sektörünün yarı açısı (°)", "loss.nose_theta_deg": "burun yönü θ (°)",
    "loss.rank_margin_db": "sıralama kaybı marjı (dB)", "loss.rank_temp_db": "sıralama kaybı sıcaklığı (dB)",
    "train.accelerator": "cpu | gpu | auto", "train.gradient_clip_val": "gradyan normu kırpma",
    "train.log_every_n_steps": "kaç adımda bir metrik yazılır", "train.lr": "en yüksek öğrenme oranı (AdamW)",
    "train.max_epochs": "en çok epoch (adım sınırı genelde önce gelir)", "train.max_steps": "eğitim adımı sayısı (-1: sınırsız)",
    "train.warmup_steps": "öğrenme oranı ısınma adımları", "train.weight_decay": "AdamW ağırlık sönümü",
}
TRAINER_KWARGS = {"val_check_interval", "check_val_every_n_epoch", "limit_val_batches", "limit_train_batches",
                  "accumulate_grad_batches", "deterministic", "benchmark", "num_sanity_val_steps"}
# (low, high) inclusive; None = open
RANGES: dict[str, tuple[Optional[float], Optional[float]]] = {
    "seed": (0, None),
    "data.batch_size": (1, 1024), "data.n_exc_per_item": (1, 100000), "data.max_coef_exc": (0, 100000),
    "data.token_budget": (8, None), "data.num_workers": (0, 64), "data.prefetch_factor": (1, 64), "data.knn": (1, 64),
    "data.interp_k": (1, 64), "data.label_fraction": (1e-6, 1.0), "data.val_fraction": (0.0, 0.9), "data.prepare_workers": (0, 256), "data.label_block": (1, None), "data.sharp_deg": (0, 180),
    "model.dim": (8, 4096), "model.n_blocks": (1, 64), "model.n_heads": (1, 64), "model.dropout": (0.0, 0.95),
    "model.rff_dim": (1, 4096), "model.head_dim": (4, 8192), "model.head_layers": (1, 16), "model.cond_dim": (1, 4096),
    "model.freq_terms": (1, 32), "model.exc_chunk": (1, 4096), "model.rule_points": (1, 64), "model.n_slices": (1, 4096),
    "model.n_anchors": (1, 1 << 20), "model.head_mix_layers": (0, 16), "model.enrich_waves": (0, 64),
    "model.dec_dim": (1, 4096), "model.dec_heads": (1, 64), "model.dec_head_dim": (1, 4096), "model.dec_chunk": (1, None),
    "model.fine_chunk": (1, None),
    "loss.sigma": (0, None), "loss.F": (0, None), "loss.coef": (0, None), "loss.sector": (0, None), "loss.rank": (0, None),
    "loss.lobe_weight": (0, None), "loss.floor_db": (1, 300), "loss.sector_deg": (0, 180),
    "train.max_epochs": (1, None), "train.max_steps": (-1, 10 ** 9), "train.lr": (1e-8, 1.0), "train.weight_decay": (0, 10),
    "train.warmup_steps": (0, None), "train.min_lr_ratio": (0, 1), "train.decay_frac": (0, 1), "train.ema_decay": (0, 0.99999),
    "train.val_coef_exc": (1, 100000), "train.gradient_clip_val": (0, None), "train.log_every_n_steps": (1, None),
    "train.check_val_every_n_epoch": (1, None), "train.patience": (0, None), "train.ensemble": (1, 1),
    "train.ckpt_every_min": (0, None),
    "train.rwg_queries": (0, None), "train.edge_fraction": (0.0, 0.95),
    "train.current_only_steps": (0, None), "train.full_field_every": (1, None),
}


# ================================================================================================ YAML help text
_KEY_LINE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*):(.*)$")


def _split_comment(rest: str) -> tuple[str, str]:
    """'  32    # labelled excitations' -> ('32', 'labelled excitations'); a '#' inside quotes is not a comment."""
    q = None
    for i, ch in enumerate(rest):
        if ch in "\"'":
            q = None if q == ch else (q or ch)
        elif ch == "#" and q is None and (i == 0 or rest[i - 1].isspace()):
            return rest[:i].strip(), rest[i + 1:].strip()
    return rest.strip(), ""


def parse_yaml_help(text: str) -> dict[str, str]:
    """Dotted key -> its trailing comment (+ indented comment-only continuation lines) in a config YAML."""
    out: dict[str, str] = {}
    section: Optional[str] = None
    last: Optional[str] = None
    for line in text.splitlines():
        if not line.strip():
            last = None
            continue
        s = line.lstrip()
        if s.startswith("#"):
            if last and line[0].isspace():
                c = s.lstrip("#").strip()
                if c:
                    out[last] = (out.get(last, "") + " " + c).strip()
            continue
        m = _KEY_LINE.match(line)
        if not m:
            continue
        indent, key, rest = m.groups()
        value, comment = _split_comment(rest)
        if not indent:
            if value == "":
                section, last = key, None
                continue
            section, dotted = None, key
        else:
            dotted = f"{section}.{key}" if section else key
        last = dotted
        if comment:
            out[dotted] = comment
    return out


def config_files() -> list[str]:
    return sorted(p.name for p in CONFIG_DIR.glob("*.yaml"))


@lru_cache(maxsize=16)
def _load_yaml(path: str, _mtime: float) -> dict[str, Any]:
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def load_yaml(path: Path) -> dict[str, Any]:
    return copy.deepcopy(_load_yaml(str(path), path.stat().st_mtime))


@lru_cache(maxsize=4)
def _help_all(_sig: tuple) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in ["base.yaml"] + [n for n in config_files() if n != "base.yaml"]:
        for k, v in parse_yaml_help((CONFIG_DIR / name).read_text(encoding="utf-8")).items():
            out.setdefault(k, v)
    return out


def help_texts() -> dict[str, str]:
    sig = tuple((p.name, p.stat().st_mtime) for p in sorted(CONFIG_DIR.glob("*.yaml")))
    return _help_all(sig)


# ================================================================================================ flat <-> nested
def flatten(cfg: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and key not in DICT_KEYS:
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def set_dotted(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    d = cfg
    keys = dotted.split(".")
    for k in keys[:-1]:
        nxt = d.get(k)
        if not isinstance(nxt, dict):
            nxt = d[k] = {}
        d = nxt
    d[keys[-1]] = value


def unflatten(flat: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in flat.items():
        set_dotted(out, k, copy.deepcopy(v))
    return out


def diff(cfg: dict[str, Any], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    a, b = flatten(cfg), flatten(baseline)
    out = []
    for k in sorted(set(a) | set(b)):
        if k in READ_ONLY:
            continue
        if _canon(a.get(k)) != _canon(b.get(k)):
            out.append({"key": k, "value": a.get(k), "baseline": b.get(k)})
    return out


def _canon(v: Any) -> str:
    """Comparable form of a config value: 1 == 1.0 and tuples == lists (YAML / validation may change the type)."""
    def norm(x: Any) -> Any:
        if isinstance(x, bool) or x is None or isinstance(x, str):
            return x
        if isinstance(x, (int, float)):
            return float(x)
        if isinstance(x, dict):
            return {str(k): norm(y) for k, y in x.items()}
        if isinstance(x, (list, tuple)):
            return [norm(y) for y in x]
        return str(x)
    return json.dumps(norm(v), sort_keys=True)


# ================================================================================================ presets
def sunum_sweep() -> Optional[dict[str, Any]]:
    """The presentation sweep file (base + common + variants), or None when it is not in this checkout."""
    if not SUNUM_SWEEP.is_file():
        return None
    sw = load_yaml(SUNUM_SWEEP)
    if not isinstance(sw.get("variants"), dict):
        return None
    return sw


def anchored_sweep():
    return load_yaml(CONFIG_DIR / "sweeps" / "anchored_rwg.yaml")


def presets() -> list[dict[str, Any]]:
    out = [
        {"id": "anchored", "label": "RWG · Codex", "variants": list(anchored_sweep()["variants"]),
         "description": "Anchored, yerel geometriyi ve global anchor bilgisini birleştirir. "
                        "XAttn ve Interp aynı token bütçesiyle karşılaştırılabilir. Akım etiketi yoksa tam alan kullanılır."},
        {"id": "hizli", "label": "Hızlı (demo)", "variants": [],
         "description": "Küçük model, birkaç dakika: eğrilerin nasıl aktığını göstermek için."},
        {"id": "standart", "label": "Standart (akım odaklı)", "variants": [],
         "description": "Anchor omurga, loss.coef 3, öğe başına 8 katsayılı uyarım, EMA 0.999, en iyi kayıt val/coef_rel ile; "
                        "T 2048 (CPU) / 4096 (GPU)."},
        {"id": "uzun", "label": "Uzun", "variants": [],
         "description": "Standart ayarlar, daha uzun eğitim; T 2048 (CPU) / 8192 (GPU)."},
    ]
    sw = sunum_sweep()
    if sw is not None:
        out.insert(0, {"id": "sunum", "label": "Sunum (PRIME, akım odaklı)", "variants": list(sw["variants"]),
                       "description": "surrogate/configs/sweeps/prime_akim.yaml: gpu24.yaml + akım odaklı ayarlar "
                                      "(loss.coef 3, 8 katsayılı uyarım, freq_terms 3, EMA 0.999, val/coef_rel)."})
    return out


def preset_overrides(preset: str, device: str, variant: Optional[str] = None) -> tuple[str, dict[str, Any]]:
    """(base yaml file name, dotted overrides) of a preset on "cpu" or "gpu".

    sunum    : prime_akim.yaml (common + variant: T4096 / T8192) on gpu24.yaml
    hizli    : small model, a few minutes (demo): T 256 (CPU) / 1024 (GPU)
    standart : current-oriented (the sunum settings without the sweep file): anchor, loss.coef 3, max_coef_exc 8,
               EMA 0.999, val/coef_rel, freq_terms 3; T 2048 (CPU) / 4096 (GPU)
    uzun     : standart, longer; T 2048 (CPU) / 8192 (GPU)
    Validation runs every val_check_interval optimiser steps (last.ckpt is written at every validation)."""
    gpu = device == "gpu"
    base = "gpu24.yaml" if gpu else "base.yaml"
    common: dict[str, Any] = {
        "model.backbone": "anchor", "model.freq_terms": 3, "loss.coef": 3.0, "train.schedule": "cosine",
        "train.val_coef": True, "train.monitor": "val/coef_rel", "train.progress_bar": False, "train.max_epochs": 100000,
        "train.accelerator": "gpu" if gpu else "cpu", "train.precision": "auto" if gpu else "32-true",
        "data.num_workers": 2 if gpu else 0, "data.pin_memory": gpu,
        "data.val_fraction": 0.1,     # TRUBA shards have no val split: hold out ~10 % of the train designs
    }
    if gpu:
        common.update({"data.prefetch_factor": 4, "data.anchors": "auto", "train.matmul_precision": "high"})
    if preset == "anchored":
        sw = anchored_sweep()
        choice = variant or "Anchored"
        if choice not in sw["variants"]:
            raise ValueError(f"Bilinmeyen RWG modeli: {choice}")
        o = {**common, **sw["common"], **sw["variants"][choice]}
        if not gpu:
            o.update({"data.token_budget": 256, "data.n_exc_per_item": 8, "data.max_coef_exc": 4,
                      "model.n_anchors": 64, "model.dim": 64, "model.head_dim": 64, "model.n_blocks": 2,
                      "model.grad_checkpoint": False, "model.rff_dim": 32, "model.dec_dim": 32,
                      "model.dec_head_dim": 32, "train.rwg_queries": 512, "train.val_coef_exc": 4,
                      "train.max_steps": 300, "train.warmup_steps": 15, "train.log_every_n_steps": 5})
        o["train.trainer_kwargs"] = {"val_check_interval": 1000 if gpu else 100, "check_val_every_n_epoch": None}
        return Path(sw["base"]).name, o
    if preset == "sunum":
        sw = sunum_sweep()
        if sw is None:
            raise ValueError("Sunum hazır ayarı bu sürümde yok (surrogate/configs/sweeps/prime_akim.yaml).")
        variants = list(sw["variants"])
        v = variant or variants[0]
        if v not in sw["variants"]:
            raise ValueError(f"Sunum hazır ayarının '{v}' değişkeni yok ({', '.join(variants)}).")
        base = Path(str(sw.get("base") or "../base.yaml")).name
        o = dict(sw.get("common") or {})
        o.update(sw["variants"][v] or {})
        o.setdefault("data.val_fraction", 0.1)
        o.update({"train.precision": "auto" if gpu else "32-true", "train.accelerator": "gpu" if gpu else "cpu",
                  "train.progress_bar": False})
        if not gpu:
            o.update({"data.num_workers": 0, "data.pin_memory": False, "model.grad_checkpoint": False})
        # validate on a step schedule (~every 10 min on a large GPU; autotune refines it from the measured step time)
        o["train.trainer_kwargs"] = {"val_check_interval": 2000, "check_val_every_n_epoch": None}
        return base, o
    if preset == "hizli":
        p = {"data.token_budget": 1024 if gpu else 256, "data.n_exc_per_item": 32 if gpu else 16,
             "data.batch_size": 4 if gpu else 2, "data.max_coef_exc": 8 if gpu else 4,
             "model.dim": 96 if gpu else 64, "model.n_blocks": 3 if gpu else 2, "model.rff_dim": 48 if gpu else 32,
             "model.head_dim": 96 if gpu else 64, "model.cond_dim": 48 if gpu else 32, "model.n_anchors": 256 if gpu else 64,
             "model.grad_checkpoint": False,
             "train.max_steps": 1500 if gpu else 300, "train.warmup_steps": 50 if gpu else 20, "train.lr": 2e-3,
             "train.ema_decay": 0.995 if gpu else 0.99, "train.val_coef_exc": 4 if gpu else 2,
             "train.log_every_n_steps": 10 if gpu else 5,
             "train.trainer_kwargs": {"val_check_interval": 250 if gpu else 100, "check_val_every_n_epoch": None,
                                      "limit_val_batches": 60 if gpu else 12}}
    elif preset == "standart":
        p = {"data.token_budget": 4096 if gpu else 2048, "data.n_exc_per_item": 32, "data.batch_size": 2,
             "data.max_coef_exc": 8, "model.n_anchors": 1024 if gpu else 256, "model.grad_checkpoint": gpu,
             "train.max_steps": 20000 if gpu else 3000, "train.warmup_steps": 500 if gpu else 200, "train.lr": 1e-3,
             "train.ema_decay": 0.999, "train.val_coef_exc": 8, "train.log_every_n_steps": 20 if gpu else 10,
             "train.trainer_kwargs": {"val_check_interval": 2000 if gpu else 500, "check_val_every_n_epoch": None}}
    elif preset == "uzun":
        p = {"data.token_budget": 8192 if gpu else 2048, "data.n_exc_per_item": 32, "data.batch_size": 2,
             "data.max_coef_exc": 8, "model.n_anchors": 1024 if gpu else 256, "model.grad_checkpoint": gpu,
             "train.max_steps": 60000 if gpu else 10000, "train.warmup_steps": 500, "train.lr": 1e-3,
             "train.ema_decay": 0.999, "train.val_coef_exc": 8, "train.log_every_n_steps": 50 if gpu else 10,
             "train.trainer_kwargs": {"val_check_interval": 2000 if gpu else 1000, "check_val_every_n_epoch": None}}
    else:
        raise ValueError(f"bilinmeyen hazır ayar: {preset}")
    return base, {**common, **p}


def preset_config(preset: str, device: str, variant: Optional[str] = None) -> dict[str, Any]:
    """Full nested config of a preset (its base YAML + overrides); data.shards / cache_dir are set at start."""
    base, ov = preset_overrides(preset, device, variant)
    cfg = load_yaml(CONFIG_DIR / base)
    for k, v in ov.items():
        set_dotted(cfg, k, copy.deepcopy(v))
    for k, meta in EXTRA_KEYS.items():       # every editable key present (with its documented default)
        if "default" in meta and k not in flatten(cfg):
            set_dotted(cfg, k, copy.deepcopy(meta["default"]))
    for k, v in _surrogate_defaults().items():
        if k not in flatten(cfg):
            set_dotted(cfg, k, copy.deepcopy(v))
    cfg.setdefault("seed", 0)
    return cfg


@lru_cache(maxsize=1)
def _surrogate_defaults_cached() -> tuple:
    """DEFAULT_MODEL of the surrogate package (keys missing in the YAML files): needs torch -> best effort."""
    try:
        if str(SURROGATE_DIR) not in sys.path:
            sys.path.append(str(SURROGATE_DIR))
        from rka_surrogate.model import DEFAULT_MODEL  # type: ignore[import-not-found]
        return tuple((f"model.{k}", v) for k, v in DEFAULT_MODEL.items())
    except Exception:  # noqa: BLE001 - torch missing: the YAML keys are enough
        return ()


def _surrogate_defaults() -> dict[str, Any]:
    return dict(_surrogate_defaults_cached())


# ================================================================================================ schema
def _type_of(v: Any) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    if isinstance(v, list):
        return "list"
    if isinstance(v, dict):
        return "dict"
    return "any"


def schema(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """One entry per editable key of ``cfg`` (+ every known key): section, type, nullable, choices, range, help."""
    flat = flatten(cfg)
    known = known_keys()
    helps = help_texts()
    out = []
    for k in sorted(set(flat) | set(known), key=_order_key):
        meta = known.get(k, {})
        t = meta.get("type") or _type_of(flat.get(k))
        sec = k.split(".", 1)[0] if "." in k else "general"
        rng = RANGES.get(k)
        out.append({"key": k, "section": sec if sec in SECTIONS else "general", "type": t,
                    "nullable": bool(meta.get("nullable")) or flat.get(k) is None, "choices": CHOICES.get(k),
                    "min": rng[0] if rng else None, "max": rng[1] if rng else None, "read_only": k in READ_ONLY,
                    "help": helps.get(k) or meta.get("help") or FALLBACK_HELP.get(k, "")})
    return out


_SEC_ORDER = {"general": 0, "data": 1, "model": 2, "loss": 3, "train": 4, "metrics": 5}


def _order_key(k: str) -> tuple:
    sec = k.split(".", 1)[0] if "." in k else "general"
    return (_SEC_ORDER.get(sec, 9), k)


@lru_cache(maxsize=4)
def _known_cached(_sig: tuple) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in config_files():
        for k, v in flatten(load_yaml(CONFIG_DIR / name)).items():
            if k not in out or out[k].get("type") == "any":
                out[k] = {"type": _type_of(v), "nullable": v is None}
    for k, v in _surrogate_defaults().items():
        out.setdefault(k, {"type": _type_of(v), "nullable": v is None})
    for k, meta in EXTRA_KEYS.items():
        cur = out.setdefault(k, {})
        cur.update({kk: vv for kk, vv in meta.items() if kk in ("type", "nullable", "help")})
    for k in list(out):           # numbers written as integers in one file and floats in another
        if out[k].get("type") == "int" and k in RANGES and isinstance(RANGES[k][1], float):
            out[k]["type"] = "float"
    for k in ("loss.sigma", "loss.F", "loss.coef", "loss.sector", "loss.rank", "loss.lobe_weight", "loss.floor_db",
              "loss.sector_deg", "loss.nose_theta_deg", "loss.nose_phi_deg", "loss.f_eps", "loss.rank_temp_db",
              "loss.rank_margin_db", "train.lr", "train.weight_decay", "train.gradient_clip_val", "data.sharp_deg",
              "data.label_fraction", "model.dropout", "model.enrich_max", "metrics.thresh_dbsm", "train.ema_decay",
              "train.min_lr_ratio", "train.decay_frac"):
        if k in out:
            out[k]["type"] = "float"
    return out


def known_keys() -> dict[str, dict[str, Any]]:
    sig = tuple((p.name, p.stat().st_mtime) for p in sorted(CONFIG_DIR.glob("*.yaml")))
    return _known_cached(sig)


# ================================================================================================ validation
def _coerce(key: str, v: Any, meta: dict[str, Any], errors: list[str]) -> Any:
    import yaml
    t = meta.get("type", "any")
    if v is None:
        if meta.get("nullable") or t == "any":
            return None
        errors.append(f"{key}: boş bırakılamaz")
        return v
    if t == "bool":
        if isinstance(v, bool):
            return v
        errors.append(f"{key}: evet/hayır (true/false) olmalı")
        return v
    if t == "int":
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not v.is_integer()):
            if isinstance(v, str) and re.fullmatch(r"\s*-?\d+\s*", v):
                return int(v)
            errors.append(f"{key}: tam sayı olmalı")
            return v
        return int(v)
    if t == "float":
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            try:
                return float(str(v).replace(",", "."))
            except ValueError:
                errors.append(f"{key}: sayı olmalı")
                return v
        return float(v)
    if t == "str":
        if not isinstance(v, str):
            errors.append(f"{key}: metin olmalı")
        return v
    if t in ("list", "dict"):
        if isinstance(v, str):
            try:
                v = yaml.safe_load(v) if v.strip() else ([] if t == "list" else {})
            except yaml.YAMLError:
                errors.append(f"{key}: {'liste' if t == 'list' else 'eşleme'} okunamadı")
                return v
            if v is None and meta.get("nullable"):
                return None
        if t == "list" and not isinstance(v, list):
            errors.append(f"{key}: liste olmalı (ör. [0, 1, 2])")
        if t == "dict" and not isinstance(v, dict):
            errors.append(f"{key}: eşleme olmalı (ör. {{val_check_interval: 500}})")
        return v
    return v


def validate(cfg: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """(normalised copy of cfg, Turkish error messages). Unknown keys, types, choices, ranges, cross-key rules."""
    errors: list[str] = []
    known = known_keys()
    flat = flatten(cfg)
    out: dict[str, Any] = {}
    for k, v in flat.items():
        if k not in known and k not in READ_ONLY and k not in ("seed",):
            errors.append(f"{k}: bilinmeyen ayar")
            continue
        meta = known.get(k, {"type": "any"})
        v = _coerce(k, v, meta, errors)
        ch = CHOICES.get(k)
        if ch is not None and v is not None and v not in ch:
            errors.append(f"{k}: şunlardan biri olmalı: {', '.join(map(str, ch))}")
        rng = RANGES.get(k)
        if rng and isinstance(v, (int, float)) and not isinstance(v, bool):
            lo, hi = rng
            if lo is not None and v < lo:
                errors.append(f"{k}: en az {lo:g} olmalı")
            if hi is not None and v > hi:
                errors.append(f"{k}: en çok {hi:g} olmalı")
        out[k] = v
    tk = out.get("train.trainer_kwargs")
    if isinstance(tk, dict):
        bad = [x for x in tk if x not in TRAINER_KWARGS]
        if bad:
            errors.append(f"train.trainer_kwargs: desteklenmeyen anahtar(lar): {', '.join(bad)} "
                          f"(izin verilen: {', '.join(sorted(TRAINER_KWARGS))})")
    if out.get("train.max_steps") == 0:
        errors.append("train.max_steps: 0 olamaz (sınırsız için -1)")
    d, h = out.get("model.dim"), out.get("model.n_heads")
    if isinstance(d, int) and isinstance(h, int) and h > 0 and d % h:
        errors.append(f"model.dim ({d}) model.n_heads ({h}) ile tam bölünmeli")
    if str(out.get("train.monitor", "")).startswith("val/coef") and not out.get("train.val_coef"):
        errors.append("train.monitor val/coef_rel için train.val_coef açık olmalı")
    if out.get("model.decoder") in ("anchored", "xattn"):
        if out.get("model.phase_extraction") is False:
            errors.append("Öğrenilen çözücü için model.phase_extraction açık olmalı")
        du, heads = out.get("model.dec_dim"), out.get("model.dec_heads")
        if isinstance(du, int) and isinstance(heads, int) and heads > 0:
            if du % heads:
                errors.append("model.dec_dim, model.dec_heads ile tam bölünmeli")
            elif out["model.decoder"] == "anchored" and out.get("model.rope", True) and du // heads < 6:
                errors.append("Anchored ve RoPE için çözücüde baş başına en az 6 kanal gerekir")
        if out["model.decoder"] == "anchored" and out.get("model.backbone") != "anchor":
            errors.append("Anchored çözücü için model.backbone = anchor seçin")
    tfi = out.get("data.train_freq_indices")
    if isinstance(tfi, list) and (not tfi or not all(isinstance(i, int) and i >= 0 for i in tfi)):
        errors.append("data.train_freq_indices: negatif olmayan tam sayılardan oluşan boş olmayan bir liste olmalı")
    if out.get("data.max_coef_exc") is not None and out.get("data.n_exc_per_item") is not None \
            and isinstance(out["data.max_coef_exc"], int) and isinstance(out["data.n_exc_per_item"], int) \
            and out["data.max_coef_exc"] > out["data.n_exc_per_item"]:
        errors.append("data.max_coef_exc data.n_exc_per_item değerinden büyük olamaz")
    return unflatten(out), errors


def resolve_model(model_cfg: dict[str, Any]) -> dict[str, Any]:
    """model.* as RcsOperator takes them (torch.compile never in the size check)."""
    return dict(model_cfg or {}, compile=False)


# ================================================================================================ model size
_MS_LOCK = threading.Lock()
_MS_CACHE: dict[str, dict[str, Any]] = {}


def model_size(model_cfg: dict[str, Any], decoder_fine: bool = False) -> dict[str, Any]:
    """Parameter count of RcsOperator(**model_cfg) (built on the meta device: no memory, no GPU) + the memory of the
    training state (fp32 weights, gradients, AdamW moments, EMA copy)."""
    key = json.dumps(model_cfg, sort_keys=True, default=str)
    with _MS_LOCK:
        if key in _MS_CACHE:
            return _MS_CACHE[key]
    try:
        if str(SURROGATE_DIR) not in sys.path:
            sys.path.append(str(SURROGATE_DIR))
        import torch
        from rka_surrogate.model import RcsOperator  # type: ignore[import-not-found]
        kw = dict(model_cfg)
        kw["compile"] = False
        with _MS_LOCK:
            try:
                with torch.device("meta"):
                    m = RcsOperator(**kw)
            except Exception:  # noqa: BLE001 - an init that needs real tensors: build on the CPU
                m = RcsOperator(**kw)
        n = int(sum(p.numel() for p in m.parameters()))
        res = {"n_params": n, "weights_bytes": 4 * n, "train_state_bytes": 4 * n * 5, "error": None}
    except Exception as exc:  # noqa: BLE001 - invalid combination of model.* values
        res = {"n_params": None, "weights_bytes": None, "train_state_bytes": None,
               "error": f"Model kurulamadı: {type(exc).__name__}: {exc}"[:400]}
    with _MS_LOCK:
        if len(_MS_CACHE) > 256:
            _MS_CACHE.clear()
        _MS_CACHE[key] = res
    return res
