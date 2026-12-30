"""Model card of a training run.

    python -m rka_surrogate.card --run DIR [--eval eval.json] [--ood ood.json] [--shards "data/*.h5"] [--out DIR]

Writes MODEL_CARD.json (read by the application: trained range and measured test error) and MODEL_CARD.md (Turkish,
for the customer).  The errors come from ``rka_surrogate.evaluate --out`` on the test (and out-of-distribution)
designs; the validation designs chose the checkpoint and are therefore not reported.  What was not measured or not
recorded says so ("ölçülmedi" / "kaydedilmemiş"); nothing is estimated.  The checkpoint is only hashed, never loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

__all__ = ["file_info", "git_info", "build_card", "render", "main"]

MISSING, NOT_MEASURED = "kaydedilmemiş", "ölçülmedi"
# larger data files are identified by size only when training starts (hashing them would take minutes)
HASH_LIMIT_BYTES = 2 << 30

INTENDED_USE = ("Parametrik bir tasarım ailesi içinde, PEC yüzeyin serbest uzayda tek durumlu RCS'ini hızlı tahmin etmek: "
                "tasarım seçeneklerini sıralamak ve çözücüyle doğrulanacak adayları seçmek.")
FORBIDDEN_USES = [
    "Çözücü doğrulaması olmadan tasarım kararı, kabul testi ya da teslim edilecek RCS değeri.",
    "Eğitim aralığı (frekans, parametre, açı) dışındaki ya da başka aileden geometriler.",
    "Malzeme, kaplama, yer/deniz yüzeyi ya da yakın alan etkisi gerektiren sorular.",
]


def file_info(path: str | Path, limit: Optional[int] = HASH_LIMIT_BYTES) -> dict[str, Any]:
    """Name, size and SHA-256 of a file (no hash above ``limit`` bytes)."""
    size = os.path.getsize(path)
    digest = None
    if limit is None or size <= limit:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        digest = h.hexdigest()
    return {"name": os.path.basename(path), "bytes": size, "sha256": digest}


def git_info() -> dict[str, Any]:
    """Commit of the code that runs now; None outside a git checkout."""
    def git(*args: str) -> Optional[str]:
        try:
            r = subprocess.run(["git", "-C", str(Path(__file__).parent), *args], capture_output=True, text=True, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=no") if commit else None
    return {"git_commit": commit, "git_dirty": None if dirty is None else bool(dirty)}


def _json(path: str | Path) -> Optional[Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _metrics(eval_path: Optional[str], run: str, checkpoint_sha256: str, split: str) -> Optional[dict[str, Any]]:
    """The entry of an evaluate report that belongs to this run, on the named split only."""
    if not eval_path:
        return None
    entries = _json(eval_path)
    if not isinstance(entries, list):
        raise ValueError(f"{eval_path}: not an evaluate report")
    name = os.path.basename(os.path.abspath(run))
    mine = [e for e in entries if os.path.basename(str(e.get("run", "")).rstrip("/")) == name]
    if len(mine) != 1:
        raise ValueError(f"{eval_path}: no single entry for the run {name!r}")
    e = mine[0]
    if e.get("splits") is not None and list(e["splits"]) != [split]:
        raise ValueError(f"{eval_path}: measured on the splits {e['splits']}, expected ['{split}']")
    if e.get("checkpoint_sha256") and e["checkpoint_sha256"] != checkpoint_sha256:
        raise ValueError(f"{eval_path}: measured on other weights than the checkpoint of this run")
    keys = {"rms_db": "rms_db", "sector_err_db": "sector_db", "spearman": "spearman", "abs_err_db_p95": "p95_db",
            "abs_err_db_max": "max_db", "rms_db_worst_item": "worst_item_rms_db", "n_test_designs": "n_designs",
            "n_entries": "n_values"}
    out = {new: e[old] for old, new in keys.items() if isinstance(e.get(old), (int, float)) and math.isfinite(e[old])}
    out["splits_recorded"] = e.get("splits") is not None
    out["weights_recorded"] = bool(e.get("checkpoint_sha256"))
    return out


def build_card(run: str, eval_path: Optional[str] = None, ood_path: Optional[str] = None,
               shards: Optional[str] = None) -> dict[str, Any]:
    from rka_py.datagen.sheet import read_sheet

    from .data import read_shard_info
    from .splits import find_leaks, split_table
    from .train import find_checkpoint

    checkpoint = find_checkpoint(run)
    meta = _json(Path(run) / "run_meta.json") or _json(Path(run).parent / "run_meta.json") or {}
    cfg = meta.get("config") or _json(Path(run) / "config.json") or {}
    data_cfg, prov = cfg.get("data") or {}, meta.get("provenance") or {}
    spec = shards or data_cfg.get("shards")
    if not spec:
        raise ValueError("the run does not say which data it was trained on: give --shards")
    rows = split_table(spec, data_cfg.get("val_fraction") or 0.0)
    files = sorted({r["file"] for r in rows})
    train_splits = list(data_cfg.get("train_splits") or ["train"])
    splits: dict[str, list[str]] = {}
    for r in rows:
        splits.setdefault(r["split"], []).append(r["id"])

    # trained range: the sampling box of the data files, the frequencies the training designs were solved at
    infos = [read_shard_info(f) for f in files]
    names = infos[0].param_names
    box = {n: [min(float(i.param_lo[k]) for i in infos), max(float(i.param_hi[k]) for i in infos)]
           for k, n in enumerate(names)
           if all(i.param_names == names and i.param_lo is not None and i.param_hi is not None for i in infos)}
    freq_idx = data_cfg.get("train_freq_indices") or data_cfg.get("freq_indices")
    freqs: list[float] = []
    for i in infos:
        freqs += [float(f) for k, f in enumerate(i.freqs) if freq_idx is None or k in freq_idx]
    train_params = [r["params"] for r in rows if r["split"] in train_splits and r["params"] is not None]
    sampled = {}
    if train_params and all(p.size == len(names) for p in train_params):
        x = np.stack(train_params)
        sampled = {n: [float(x[:, k].min()), float(x[:, k].max())] for k, n in enumerate(names)}
    sheets = [read_sheet(f) for f in files]
    residuals = [s["residual"]["max"] for s in sheets if s["residual"]]

    ck = file_info(checkpoint, limit=None)
    metrics = {}
    for key, path, split in (("test", eval_path, "test"), ("ood", ood_path, "ood")):
        m = _metrics(path, run, ck["sha256"], split)
        if m:
            metrics[key] = m
    leaks = find_leaks(rows)
    return {
        "schema": "rka-model-card", "version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"name": os.path.basename(os.path.abspath(run)), "arch": (cfg.get("model") or {}).get("arch"),
                  "checkpoint": ck, "n_parameters": meta.get("n_params"), "seed": prov.get("seed", cfg.get("seed")),
                  "git_commit": prov.get("git_commit"), "git_dirty": prov.get("git_dirty"), "versions": prov.get("versions")},
        "intended_use": INTENDED_USE, "forbidden_uses": FORBIDDEN_USES,
        "domain": {"family": sorted({i.family for i in infos}), "frequency_hz": [min(freqs), max(freqs)], "parameters": box,
                   "parameters_sampled": sampled,
                   "theta_deg": [float(min(i.theta.min() for i in infos)), float(max(i.theta.max() for i in infos))],
                   "phi_deg": [float(min(i.phi.min() for i in infos)), float(max(i.phi.max() for i in infos))],
                   "polarizations": infos[0].pols},
        "data": {"files": [dict(file_info(f, limit=None), geometry=s["geometry"]) for f, s in zip(files, sheets)],
                 "train_splits": train_splits, "splits": splits, "leak_check": {"leaks": leaks},
                 "label_max_rel_residual": max(residuals) if residuals else None,
                 "label_discretisation_error": None},
        "metrics": metrics,
        "code_licence": None,
    }


def _v(x: Any, unit: str = "", digits: int = 3, missing: str = MISSING) -> str:
    if x is None or x == "" or x == {}:
        return missing
    return f"{x:.{digits}g}{unit}" if isinstance(x, float) else f"{x}{unit}"


def render(card: dict[str, Any]) -> str:
    m, d, data = card["model"], card["domain"], card["data"]
    versions = ", ".join(f"{k} {v}" for k, v in (m.get("versions") or {}).items()) or MISSING
    out = [f"# Model kartı: {m['name']}", "", f"Oluşturma: {card['generated_at']}", "",
           "## Amaç", "", card["intended_use"], "", "## Kullanılmaması gereken yerler", ""]
    out += [f"- {x}" for x in card["forbidden_uses"]]
    out += ["", "## Geçerlilik aralığı", "",
            f"- Aile: {', '.join(d['family'])}",
            f"- Frekans: {d['frequency_hz'][0] / 1e9:g} – {d['frequency_hz'][1] / 1e9:g} GHz",
            f"- Açılar: θ {d['theta_deg'][0]:g} … {d['theta_deg'][1]:g}°, φ {d['phi_deg'][0]:g} … {d['phi_deg'][1]:g}°; "
            f"polarizasyon: {', '.join(d['polarizations'])}",
            "- Yüzey PEC, serbest uzay."]
    if d["parameters"]:
        out += ["", "| Parametre | Alt | Üst |", "|---|---|---|"]
        out += [f"| {n} | {lo:g} | {hi:g} |" for n, (lo, hi) in d["parameters"].items()]
    out += ["", "## Ölçülen hata", "",
            "Eğitimde ve model seçiminde kullanılmayan tasarımlarda, −80 dBsm üzerindeki eş polarizasyon değerlerinde. "
            "Doğrulama (val) sonuçları model seçiminde kullanıldığı için verilmez.", "",
            "| Ölçü | Test | Dağılım dışı (OOD) |", "|---|---|---|"]
    for label, key in (("Tasarım sayısı", "n_designs"), ("RMS hata (dB)", "rms_db"), ("%95 hata (dB)", "p95_db"),
                       ("En büyük tek hata (dB)", "max_db"), ("En kötü tasarım-frekans RMS (dB)", "worst_item_rms_db"),
                       ("Burun sektörü ortalama hatası (dB)", "sector_db"), ("Sıralama uyumu (Spearman)", "spearman")):
        out.append(f"| {label} | " + " | ".join(_v((card["metrics"].get(s) or {}).get(key), missing=NOT_MEASURED)
                                                for s in ("test", "ood")) + " |")
    for s, label in (("test", "Test"), ("ood", "OOD")):
        e = card["metrics"].get(s)
        if e and not (e["splits_recorded"] and e["weights_recorded"]):
            out += ["", f"Not ({label}): değerlendirme dosyası hangi bölümde ya da hangi ağırlıklarla ölçüldüğünü kaydetmemiş."]
    n = {k: len(v) for k, v in data["splits"].items()}
    out += ["", "## Veri", "",
            f"- Bölümler (tasarım sayısı): " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())),
            "- Bölümler arası sızıntı denetimi: " + ("aynı tasarım iki bölümde yok" if not data["leak_check"]["leaks"]
                                                    else f"UYARI: {len(data['leak_check']['leaks'])} tasarım iki bölümde"),
            "- Etiketlerin en büyük bağıl artığı: " + _v(data["label_max_rel_residual"], digits=2),
            f"- Etiketlerin ayrıklaştırma (ağ) hatası: {NOT_MEASURED}", "",
            "| Dosya | SHA-256 | Geometri lisansı |", "|---|---|---|"]
    out += [f"| {f['name']} | `{f['sha256']}` | {f['geometry']['licence']} |" for f in data["files"]]
    out += ["", "Tasarım kimlikleri bölümlere göre `MODEL_CARD.json` dosyasındadır.", "",
            "## İzlenebilirlik", "",
            f"- Mimari: {_v(m['arch'])}; parametre sayısı: {_v(m['n_parameters'])}; tohum: {_v(m['seed'])}",
            f"- Ağırlık dosyası: {m['checkpoint']['name']}, SHA-256 `{m['checkpoint']['sha256']}`",
            f"- Kod: {_v(m['git_commit'])}" + (" (kaydedilmemiş değişikliklerle)" if m["git_dirty"] else ""),
            f"- Kütüphaneler: {versions}",
            "- Kodun lisansı: belirlenmedi.",
            "", "Bu kart bir sertifika ya da uygunluk beyanı değildir."]
    return "\n".join(out) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory (one model; for an ensemble one member)")
    ap.add_argument("--eval", default=None, help="evaluate --out report on the test designs")
    ap.add_argument("--ood", default=None, help="evaluate --test-splits ood --out report")
    ap.add_argument("--shards", default=None, help="data files, if not those of the run's config")
    ap.add_argument("--out", default=None, help="folder of the two files (default: the run directory)")
    args = ap.parse_args(argv)
    try:
        card = build_card(args.run, args.eval, args.ood, args.shards)
    except (ValueError, OSError) as exc:
        ap.exit(2, f"card: {exc}\n")
    out = Path(args.out or args.run)
    out.mkdir(parents=True, exist_ok=True)
    (out / "MODEL_CARD.json").write_text(json.dumps(card, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    (out / "MODEL_CARD.md").write_text(render(card), encoding="utf-8")
    print(out / "MODEL_CARD.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
