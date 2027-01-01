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
IHA_SWEEP = CONFIG_DIR / "sweeps" / "uav_1m.yaml"
IHA_LIN_SWEEP = CONFIG_DIR / "sweeps" / "uav_1m_linear.yaml"
SECTIONS = ("data", "model", "loss", "train", "metrics")
SECTION_TITLES = {"general": "Genel", "data": "Veri", "model": "Model", "loss": "Kayıp fonksiyonu", "train": "Eğitim",
                  "metrics": "Metrikler"}
READ_ONLY = {"data.shards", "exp_name", "log_dir",            # set by the backend (shard selection, run directory)
             "data.query",                                     # derived from model.decoder (config.resolve_derived)
             "data.abupt",                                     # derived from model.arch (config.resolve_derived)
             "data.compact",                                   # derived from model.arch and train.ff_every
             "data.eval_labelled_only"}                        # set for the validation set (train.build_datasets)
DICT_KEYS = {"train.trainer_kwargs"}                          # edited as one YAML mapping

CHOICES: dict[str, list[Any]] = {
    "model.arch": ["rcs", "abupt"],
    "train.optimizer": ["adamw", "lion"],
    "model.backbone": ["galerkin", "transolver", "anchor"],
    "model.decoder": ["interp", "xattn", "query"],
    "model.head": ["film", "linear"],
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
    "data.max_cache_gb": {"type": "float", "nullable": True, "default": None,
                          "help": "RAM (GB) for the per-design features; designs that do not fit are read back from "
                                  "data.cache_dir (null = no limit while all fit in 70 % of the free memory)"},
    "data.pin_memory": {"type": "bool", "default": False, "help": "DataLoader pin_memory (GPU: asynchronous host -> device copies)"},
    "data.val_batch_size": {"type": "int", "default": 1,
                            "help": "validation only: items per forward (each item is a full excitation sweep)"},
    "data.val_num_workers": {"type": "int", "nullable": True, "default": None,
                             "help": "validation loader processes (null = min(num_workers, 2)); read ahead while the "
                                     "GPU decodes"},
    "model.eval_elements": {"type": "any", "default": "auto",
                            "help": "decode chunk budget without gradients (validation / inference), in elements; "
                                    "auto = larger chunks on a large GPU (80 GB: 2^27), 2^24 on the CPU"},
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
    "model.attn_flash": {"type": "bool", "default": False, "help": "GPU efficiency: anchor attention without a mask (exact algebra)"},
    "model.compile": {"type": "bool", "default": False, "help": "torch.compile hot parts (~1-3 min compile; try once, keep if faster)"},
    # AB-UPT query decoder (model.decoder=query). The model.query_* keys carry no "default" here: they come from the
    # model package defaults (a preset must not hand them to a model version that does not know them).
    "data.n_query": {"type": "int", "default": 4096,
                     "help": "model.decoder=query: random query RWGs per training item (pointwise current loss; "
                             "evaluation decodes every RWG)"},
    "data.query": {"type": "bool", "help": "ship random query RWGs in training (set automatically by model.decoder=query)"},
    "model.query_chunk": {"type": "int", "help": "model.decoder=query: RWG queries per chunk when every RWG is decoded "
                                                 "(memory; does not change the result)"},
    "model.query_farfield": {"type": "bool", "help": "model.decoder=query: evaluation / inference far field from the "
                                                     "query currents of all RWGs (false: token interpolation)"},
    # AB-UPT architecture (model.arch=abupt, AbuptOperator). model.arch and the AbuptOperator-only model keys carry no
    # "default" (a preset must not hand them to a model version that does not know them); the data / train keys do
    # (the dataset and the training loop ignore them for model.arch=rcs).
    "model.arch": {"type": "str", "nullable": True,
                   "help": "network: rcs (RcsOperator, default) | abupt (paper-faithful AB-UPT: geometry branch with "
                           "supernode pooling + anchor attention over uniform random anchor RWGs, every RWG decoded as "
                           "a query at inference; model.backbone / model.decoder are not used)"},
    "model.mlp_ratio": {"type": "int", "help": "model.arch=abupt: hidden width of the Transformer MLPs / model.dim (4)"},
    "model.geo_blocks": {"type": "int", "help": "model.arch=abupt: self-attention blocks of the geometry branch (1)"},
    "model.geo_max_degree": {"type": "int",
                             "help": "model.arch=abupt: neighbours per supernode in the supernode pooling (32)"},
    "data.compact": {"type": "bool", "help": "training: send only the RWGs used by the step to the GPU (set automatically: "
                     "abupt without train.ff_every; decoder query without a far-field loss)"},
    "data.eval_labelled_only": {"type": "bool", "help": "validation: only the labelled excitations (set automatically)"},
    "data.abupt": {"type": "bool", "help": "ship AB-UPT anchors / geometry points / supernodes (set automatically by "
                                           "model.arch=abupt)"},
    "data.n_anchor": {"type": "int", "default": 16384,
                      "help": "model.arch=abupt: uniform random anchor RWGs per item (resampled every training step; "
                              "deterministic at evaluation); the loss is computed on them"},
    "data.geo_points": {"type": "int", "default": 65536,
                        "help": "model.arch=abupt: random RWG midpoints of the geometry branch per item"},
    "data.geo_supernodes": {"type": "int", "default": 16384,
                            "help": "model.arch=abupt: supernodes (a random subset of the geometry points) per item"},
    "data.geo_radius": {"type": "any", "default": "auto",
                        "help": "model.arch=abupt: supernode pooling radius in normalised units ((x - centre) / L); "
                                "auto = 2.5 x sqrt(surface area / geo_points) per design"},
    "data.geo_max_degree": {"type": "int", "default": 32,
                            "help": "model.arch=abupt: at most this many geometry points per supernode (nearest first)"},
    "data.eval_seed": {"type": "int", "default": 0,
                       "help": "model.arch=abupt: seed of the evaluation anchors / geometry points (same every epoch)"},
    "train.optimizer": {"type": "str", "default": "adamw",
                        "help": "adamw | lion (AB-UPT paper: Lion lr 5e-5, weight decay 0.05; sign updates: ~10x "
                                "smaller lr and ~10x larger weight decay than AdamW)"},
    "train.init_from": {"type": "str", "nullable": True, "default": None,
                        "help": "fine-tuning: start from the weights of this checkpoint or run folder (its best "
                                "checkpoint); optimiser and learning-rate schedule start fresh"},
    "train.ff_every": {"type": "int", "default": 0,
                       "help": "model.arch=abupt: every k-th step decodes all RWGs and adds the far-field losses "
                               "(sigma / F / sector); 0 = pointwise current loss only (paper)"},
    "loss.coef_tok": {"type": "float", "default": 0.0,
                      "help": "model.decoder=query: weight of the same current loss at the token RWGs (0 = off)"},
    "train.schedule": {"type": "str", "default": "cosine"},
    "train.min_lr_ratio": {"type": "float", "default": 0.01},
    "train.decay_frac": {"type": "float", "default": 0.2},
    "train.ema_decay": {"type": "float", "default": 0.0},
    "train.ema_val_raw": {"type": "bool", "default": False,
                          "help": "also validate the raw (non-EMA) weights for comparison: doubles the validation time"},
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
    "data.val_fraction": "doğrulamaya ayrılan eğitim tasarımı oranı (veri setinde doğrulama bölümü yoksa)",
    "data.prepare_workers": "öznitelik hazırlığında paralel süreç sayısı (boş = çekirdek − 1; 0 = sıralı)",
    "data.test_splits": "test bölümleri (yalnız son değerlendirme)",
    "model.dim": "gövde genişliği (token gömme boyutu)", "model.n_heads": "dikkat başı sayısı (dim'i tam bölmeli)",
    "model.rff_dim": "rastgele Fourier öznitelik boyutu", "model.head_dim": "uyarım başlığının gizli genişliği",
    "model.head_layers": "uyarım başlığının katman sayısı", "model.cond_dim": "uyarım koşullama (FiLM) boyutu",
    "model.dec_heads": "xattn çözücüsünün baş sayısı", "model.head_mix_heads": "başlık karıştırma baş sayısı",
    "model.head_mix_slices": "başlık karıştırma dilim sayısı",
    "model.lin_heads": "doğrusal başlığın baş sayısı (lin_dim'i tam bölmeli)",
    "loss.sigma": "σ (dB) kayıp ağırlığı", "loss.F": "uzak alan F (karmaşık) kayıp ağırlığı",
    "loss.coef": "RWG katsayısı (yüzey akımı) kayıp ağırlığı", "loss.sector": "burun sektörü ortalaması kayıp ağırlığı",
    "loss.lobe_weight": "lob ağırlığı (güçlü saçılma yönleri daha ağır)",
    "loss.sector_deg": "burun sektörünün yarı açısı (°)", "loss.nose_theta_deg": "burun yönü θ (°)",
    "loss.rank_margin_db": "sıralama kaybı marjı (dB)", "loss.rank_temp_db": "sıralama kaybı sıcaklığı (dB)",
    "train.accelerator": "cpu | gpu | auto", "train.gradient_clip_val": "gradyan normu kırpma",
    "train.log_every_n_steps": "kaç adımda bir metrik yazılır", "train.lr": "en yüksek öğrenme oranı (AdamW)",
    "train.max_epochs": "en çok epoch (adım sınırı genelde önce gelir)", "train.max_steps": "eğitim adımı sayısı (-1: sınırsız)",
    "train.warmup_steps": "öğrenme oranı ısınma adımları", "train.weight_decay": "ağırlık sönümü (AdamW / Lion)",
}
TRAINER_KWARGS = {"val_check_interval", "check_val_every_n_epoch", "limit_val_batches", "limit_train_batches",
                  "accumulate_grad_batches", "deterministic", "benchmark", "num_sanity_val_steps"}
# (low, high) inclusive; None = open
RANGES: dict[str, tuple[Optional[float], Optional[float]]] = {
    "seed": (0, None),
    "data.batch_size": (1, 1024), "data.n_exc_per_item": (1, 100000), "data.max_coef_exc": (0, 100000),
    "data.token_budget": (8, None), "data.num_workers": (0, 64), "data.val_batch_size": (1, 64),
    "data.val_num_workers": (0, 64), "data.prefetch_factor": (1, 64), "data.knn": (1, 64),
    "data.interp_k": (1, 64), "data.label_fraction": (1e-6, 1.0), "data.val_fraction": (0.0, 0.9), "data.prepare_workers": (0, 256), "data.label_block": (1, None), "data.sharp_deg": (0, 180),
    "model.dim": (8, 4096), "model.n_blocks": (1, 64), "model.n_heads": (1, 64), "model.dropout": (0.0, 0.95),
    "model.rff_dim": (1, 4096), "model.head_dim": (4, 8192), "model.head_layers": (1, 16), "model.cond_dim": (1, 4096),
    "model.freq_terms": (1, 32), "model.exc_chunk": (1, 4096), "model.rule_points": (1, 64), "model.n_slices": (1, 4096),
    "model.n_anchors": (1, 1 << 20), "model.head_mix_layers": (0, 16), "model.enrich_waves": (0, 64),
    "model.lin_dim": (1, 4096), "model.lin_blocks": (1, 16), "model.lin_heads": (1, 64), "model.lin_rank": (1, 4096),
    "model.dec_dim": (1, 4096), "model.dec_heads": (1, 64), "model.dec_head_dim": (1, 4096), "model.dec_chunk": (1, None),
    "model.fine_chunk": (1, None), "data.n_query": (0, None), "model.query_chunk": (1, None),
    "data.n_anchor": (1, None), "data.geo_points": (1, None), "data.geo_supernodes": (1, None),
    "data.geo_max_degree": (1, 1024), "data.eval_seed": (0, None), "train.ff_every": (0, None),
    "model.mlp_ratio": (1, 64), "model.geo_blocks": (1, 16), "model.geo_max_degree": (1, 1024),
    "loss.sigma": (0, None), "loss.F": (0, None), "loss.coef": (0, None), "loss.sector": (0, None), "loss.rank": (0, None),
    "loss.coef_tok": (0, None),
    "loss.lobe_weight": (0, None), "loss.floor_db": (1, 300), "loss.sector_deg": (0, 180),
    "train.max_epochs": (1, None), "train.max_steps": (-1, 10 ** 9), "train.lr": (1e-8, 1.0), "train.weight_decay": (0, 10),
    "train.warmup_steps": (0, None), "train.min_lr_ratio": (0, 1), "train.decay_frac": (0, 1), "train.ema_decay": (0, 0.99999),
    "train.val_coef_exc": (1, 100000), "train.gradient_clip_val": (0, None), "train.log_every_n_steps": (1, None),
    "train.check_val_every_n_epoch": (1, None), "train.patience": (0, None), "train.ensemble": (1, 1),
    "train.ckpt_every_min": (0, None),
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


def iha_sweep() -> Optional[dict[str, Any]]:
    """The UAV sweep file (N ~ 1 million), or None when it is not in this checkout."""
    return load_yaml(IHA_SWEEP) if IHA_SWEEP.is_file() else None


def iha_linear_sweep() -> Optional[dict[str, Any]]:
    """The UAV sweep file of our own model (anchors, random queries, linear head), or None when it is not in this checkout."""
    return load_yaml(IHA_LIN_SWEEP) if IHA_LIN_SWEEP.is_file() else None


def presets() -> list[dict[str, Any]]:
    """Presets of the interface. ``hidden`` ones belong to earlier studies: they stay valid so that their runs can be
    resumed and copied, but the new-run form does not offer them."""
    out: list[dict[str, Any]] = [
        {"id": "onerilen", "label": "Önerilen", "variants": [], "hidden": False,
         "description": "Model boyutu ve örnekleme, seçtiğiniz veri setine ve bu bilgisayarın donanımına göre ayarlanır."},
        {"id": "hizli", "label": "Hızlı deneme", "variants": [], "hidden": False,
         "description": "Küçük model, birkaç dakika. Veri setinin sorunsuz okunduğunu ve eğitimin yürüdüğünü görmek için."},
        {"id": "iha_1m_dogrusal", "label": "İHA, 1 milyon", "variants": list((iha_linear_sweep() or {}).get("variants") or []),
         "hidden": iha_linear_sweep() is None,
         "description": "Yaklaşık 1 milyon bilinmeyenli İHA veri seti için. Akım her bilinmeyende doğrudan tahmin edilir. "
                        "En az 40 GB bellekli GPU gerekir."},
        {"id": "standart", "label": "Standart", "variants": [], "hidden": True, "description": ""},
        {"id": "uzun", "label": "Uzun", "variants": [], "hidden": True, "description": ""},
    ]
    for pid, label, sw in (("sunum", "PRIME", sunum_sweep()), ("iha_1m", "İHA", iha_sweep())):
        if sw is not None:
            out.append({"id": pid, "label": label, "variants": list(sw["variants"]), "hidden": True, "description": ""})
    return out


def fit_to_data(cfg: dict[str, Any], baseline: dict[str, Any], facts: dict[str, Any],
                hw: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Fit the "onerilen" preset to a data set and a GPU: (config, values, reasons).

    Only keys that still have their preset value are touched, so what the user typed stays. The tokens per square
    wavelength decide how well the current is resolved, so the token count follows the number of unknowns N
    (configs/gpu24_1m.yaml: 65,536 tokens at N = 1M, as dense as 4,096 at 66k)."""
    flat, base = flatten(cfg), flatten(baseline)
    vals: dict[str, Any] = {}
    why: dict[str, str] = {}

    def put(key: str, value: Any, reason: str) -> None:
        if key in base and _canon(flat.get(key)) == _canon(base.get(key)):
            vals[key], why[key] = value, reason

    if (facts.get("splits") or {}).get("val"):
        put("data.val_fraction", 0.0, "veri setinin kendi doğrulama tasarımları var")
    gpus = hw.get("gpus") or []
    N = int(facts.get("n_rwg_max") or 0)
    if N and gpus and flat.get("train.accelerator") == "gpu":
        gib = float(gpus[0].get("memory_total_bytes") or 0) / 2 ** 30
        cap = 65536 if gib >= 20 else 32768 if gib >= 11 else 8192
        tokens = min(cap, max(8192, 1024 * round(0.0655 * N / 1024)))
        reason = f"{N} bilinmeyen, {gib:.0f} GiB GPU belleği"
        put("data.token_budget", tokens, reason)
        put("model.n_anchors", 2048 if tokens > 16384 else 1024, reason)
        if N > 500_000:
            put("data.n_exc_per_item", 16, reason)
            put("data.batch_size", 1, reason)
    out = copy.deepcopy(cfg)
    for k, v in vals.items():
        set_dotted(out, k, v)
    return out, vals, why


def preset_overrides(preset: str, device: str, variant: Optional[str] = None) -> tuple[str, dict[str, Any]]:
    """(base yaml file name, dotted overrides) of a preset on "cpu" or "gpu".

    onerilen : the standart settings; on a GPU tokens and anchors are then fitted to the data (fit_to_data)
    sunum    : prime_akim.yaml (common + variant: T4096 / T8192) on gpu24.yaml
    iha_1m   : uav_1m.yaml (common + variant) on gpu24.yaml
    iha_1m_dogrusal : uav_1m_linear.yaml (common + variant) on gpu24_1m.yaml: our own model with the linear head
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
        "data.val_fraction": 0.1,     # hold out ~10 % of the train designs (fit_to_data: 0 if the data has a val split)
    }
    if gpu:
        common.update({"data.prefetch_factor": 4, "data.anchors": "auto", "train.matmul_precision": "high"})
    if preset in ("sunum", "iha_1m", "iha_1m_dogrusal"):
        name, path, sw = {"sunum": ("Sunum", SUNUM_SWEEP, sunum_sweep()), "iha_1m": ("İHA", IHA_SWEEP, iha_sweep()),
                          "iha_1m_dogrusal": ("İHA", IHA_LIN_SWEEP, iha_linear_sweep())}[preset]
        if sw is None:
            raise ValueError(f"{name} hazır ayarı bu sürümde yok (surrogate/configs/sweeps/{path.name}).")
        variants = list(sw["variants"])
        v = variant or variants[0]
        if v not in sw["variants"]:
            raise ValueError(f"{name} hazır ayarının '{v}' değişkeni yok ({', '.join(variants)}).")
        base = Path(str(sw.get("base") or "../base.yaml")).name
        o = dict(sw.get("common") or {})
        o.update(sw["variants"][v] or {})
        o.setdefault("data.val_fraction", 0.1)
        o.update({"train.precision": "auto" if gpu else "32-true", "train.accelerator": "gpu" if gpu else "cpu",
                  "train.progress_bar": False})
        if not gpu:
            o.update({"data.num_workers": 0, "data.pin_memory": False, "model.grad_checkpoint": False})
        # validate on a step schedule (~every 10 min on a large GPU; autotune refines it from the measured step time)
        o.setdefault("train.trainer_kwargs", {"val_check_interval": 2000, "check_val_every_n_epoch": None})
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
    elif preset in ("standart", "onerilen"):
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
    for k in ("loss.sigma", "loss.F", "loss.coef", "loss.coef_tok", "loss.sector", "loss.rank", "loss.lobe_weight", "loss.floor_db",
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
    arch = out.get("model.arch") or "rcs"
    if arch == "abupt":
        errors += _abupt_errors(out)
    elif out.get("model.decoder") == "query" and out.get("model.backbone", "galerkin") != "anchor":
        errors.append("model.decoder query yalnız model.backbone anchor ile çalışır")
    if out.get("model.head") == "linear":
        ld, lh = out.get("model.lin_dim"), out.get("model.lin_heads")
        if arch == "abupt" or out.get("model.decoder") == "xattn" or out.get("model.head_mix_layers") \
                or out.get("model.enrich_waves"):
            errors.append("model.head linear yalnız model.arch rcs ve model.decoder interp ya da query ile, head_mix_layers ve "
                          "enrich_waves 0 iken çalışır")
        if isinstance(ld, int) and isinstance(lh, int) and lh > 0 and ld % lh:
            errors.append(f"model.lin_dim ({ld}) model.lin_heads ({lh}) ile tam bölünmeli")
    if arch != "abupt" and isinstance(out.get("train.ff_every"), int) and out["train.ff_every"] > 0:
        errors.append("train.ff_every yalnız model.arch abupt ile kullanılır (diğer modeller her adımda uzak alanı hesaplar)")
    gr = out.get("data.geo_radius")
    if gr is not None and gr != "auto":
        try:
            g = float(str(gr).replace(",", ".")) if not isinstance(gr, bool) else -1.0
        except ValueError:
            g = -1.0
        if not (g > 0 and g == g and g != float("inf")):
            errors.append("data.geo_radius: 'auto' ya da pozitif bir sayı olmalı")
        else:
            out["data.geo_radius"] = g
    if str(out.get("train.monitor", "")).startswith("val/coef") and not out.get("train.val_coef"):
        errors.append("train.monitor val/coef_rel için train.val_coef açık olmalı")
    tfi = out.get("data.train_freq_indices")
    if isinstance(tfi, list) and (not tfi or not all(isinstance(i, int) and i >= 0 for i in tfi)):
        errors.append("data.train_freq_indices: negatif olmayan tam sayılardan oluşan boş olmayan bir liste olmalı")
    if out.get("data.max_coef_exc") is not None and out.get("data.n_exc_per_item") is not None \
            and isinstance(out["data.max_coef_exc"], int) and isinstance(out["data.n_exc_per_item"], int) \
            and out["data.max_coef_exc"] > out["data.n_exc_per_item"]:
        errors.append("data.max_coef_exc data.n_exc_per_item değerinden büyük olamaz")
    return unflatten(out), errors


ABUPT_ACT_LIMIT = 80 * 2 ** 30      # bytes: above this the anchor/query activations fit on no single GPU


def abupt_activation_bytes(flat: dict[str, Any]) -> int:
    """Rough activation memory of one AB-UPT training step (attention via SDPA: memory O(tokens), not O(tokens^2)):
    batch x (anchors + queries) x dim x n_blocks x ~20 bytes (pre-norms, q/k/v, MLP hidden in bf16, kept for the
    backward pass) + the excitation head rows (Kc excitations x tokens x head_dim x head_layers)."""
    B = int(flat.get("data.batch_size") or 1)
    A = int(flat.get("data.n_anchor") or 16384)
    Q = int(flat.get("data.n_query") or 0)
    dim, nb = int(flat.get("model.dim") or 192), int(flat.get("model.n_blocks") or 12)
    hd, hl = int(flat.get("model.head_dim") or 128), int(flat.get("model.head_layers") or 2)
    kc = int(flat.get("data.max_coef_exc") or 2)
    S, K = int(flat.get("data.geo_supernodes") or 16384), int(flat.get("data.geo_max_degree") or 32)
    trunk = (A + Q) * dim * nb * 20
    head = kc * (A + Q) * hd * hl * 2 * 4
    geo = S * K * dim * 2 * 3 + S * dim * 20
    return int(B * (trunk + head + geo))


def _abupt_errors(out: dict[str, Any]) -> list[str]:
    """Cross-key rules of model.arch=abupt (keys that are absent, e.g. a model-only check, are not checked)."""
    errs: list[str] = []
    na = out.get("data.n_anchor")
    if "data.n_anchor" in out and not (isinstance(na, int) and na >= 1):
        errs.append("data.n_anchor: model.arch abupt için en az 1 çapa RWG gerekli")
    gp, gs = out.get("data.geo_points"), out.get("data.geo_supernodes")
    if isinstance(gp, int) and isinstance(gs, int) and gs > gp:
        errs.append("data.geo_supernodes data.geo_points değerinden büyük olamaz (süper düğümler geometri noktalarından seçilir)")
    if "data.n_anchor" in out and isinstance(na, int) and na >= 1:
        try:
            act = abupt_activation_bytes(out)
        except (TypeError, ValueError):
            act = 0
        if act > ABUPT_ACT_LIMIT:
            errs.append(f"model.arch abupt: data.batch_size × (data.n_anchor + data.n_query) çok büyük — adım başına "
                        f"~{act / 2 ** 30:.0f} GiB ara bellek tahmini (sınır {ABUPT_ACT_LIMIT / 2 ** 30:.0f} GiB); "
                        "batch, çapa ya da sorgu sayısını küçültün")
    return errs


def resolve_model(model_cfg: dict[str, Any]) -> dict[str, Any]:
    """model.* as RcsOperator takes them (torch.compile never in the size check)."""
    return dict(model_cfg or {}, compile=False)


# ================================================================================================ model size
_MS_LOCK = threading.Lock()
_MS_CACHE: dict[str, dict[str, Any]] = {}


def _build_model(model_cfg: dict[str, Any]) -> Any:
    """rka_surrogate.model.build_model (model.arch rcs -> RcsOperator, abupt -> AbuptOperator); fallback for a model
    package without it: RcsOperator without the arch key."""
    import rka_surrogate.model as model_mod  # type: ignore[import-not-found]
    fn = getattr(model_mod, "build_model", None)
    if fn is not None:
        return fn(dict(model_cfg))
    kw = dict(model_cfg)
    arch = kw.pop("arch", "rcs") or "rcs"
    if arch != "rcs":
        raise ValueError(f"model.arch={arch!r} bu sürümde yok (rka_surrogate.model.build_model eksik)")
    return model_mod.RcsOperator(**kw)


def model_size(model_cfg: dict[str, Any], decoder_fine: bool = False) -> dict[str, Any]:
    """Parameter count of the network of model_cfg (rka_surrogate.model.build_model; built on the meta device: no
    memory, no GPU) + the memory of the training state (fp32 weights, gradients, AdamW moments, EMA copy; Lion keeps
    one moment less, so this is an upper bound)."""
    key = json.dumps(model_cfg, sort_keys=True, default=str)
    with _MS_LOCK:
        if key in _MS_CACHE:
            return _MS_CACHE[key]
    try:
        if str(SURROGATE_DIR) not in sys.path:
            sys.path.append(str(SURROGATE_DIR))
        import torch
        kw = dict(model_cfg)
        kw["compile"] = False
        with _MS_LOCK:
            try:
                with torch.device("meta"):
                    m = _build_model(kw)
            except Exception:  # noqa: BLE001 - an init that needs real tensors: build on the CPU
                m = _build_model(kw)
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
