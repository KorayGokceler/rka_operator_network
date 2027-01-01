"""Hardware-aware run settings for the training page ("Donanım ve otomatik ayarlar").

* ``detect_hardware``: GPUs (name, memory total / free, bf16), CPU count, RAM, Colab, local disk for the feature cache
  and the shard staging folder.
* ``staging_plan``: shards on Google Drive (FUSE: slow random reads) are copied to local disk before training; only
  missing / changed files (size + mtime) are copied.
* ``tune``: batch size, excitations per item, exc_chunk, grad_checkpoint, precision, DataLoader workers, threads,
  cache dir, max_steps from a time budget, validation interval -- every value with a one-line Turkish reason. Without a
  probe the GPU memory is an analytic estimate (+-2x, so only ~60 % of the free memory is planned); with a probe
  (``ProbeManager`` -> ``python -m backend.app.autotune_worker``) the batch is the largest that fits in 75 % of the free
  memory in real forward + backward + AdamW steps on real training items, and the step time is measured.
The model size (model.dim, n_blocks, ...) is never changed.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from . import REPO_ROOT
from .storage import read_json, write_json_atomic
from .targets.procs import spawn

log = logging.getLogger("rka.autotune")

GIB = 2 ** 30
# names of the GPUs before Ampere (compute capability < 8.0): no bf16 units, PyTorch only emulates it
NO_BF16 = re.compile(r"\b(T4G?|T\d00|T[12][02]00|[KMP]\d+|V100S?|GTX?|MX ?\d+|TITAN|RTX 20[5678]0|QUADRO|"
                     r"RTX [34568]000(?! ADA| SFF))\b")
PROBE_BUDGET = 0.75            # fraction of the free GPU memory a probed configuration may reserve
ANALYTIC_BUDGET = 0.60         # the analytic estimate is +-2x: plan less
BATCHES = (1, 2, 4, 8)
VAL_EVERY_S = 600.0            # validate (and write last.ckpt) at least every ~10 min
VAL_EVERY_LARGE_S = 1800.0     # N > 500k: a validation decodes ~1M unknowns per design (minutes); last.ckpt has its own timer


# ================================================================================================ hardware
_CC_CACHE: dict[str, Optional[float]] = {}


def _compute_capability(index: int) -> Optional[float]:
    key = str(index)
    if key in _CC_CACHE:
        return _CC_CACHE[key]
    cc = None
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            r = subprocess.run([exe, "-i", str(index), "--query-gpu=compute_cap", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5, check=False)
            if r.returncode == 0:
                cc = float(r.stdout.strip().splitlines()[0])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            cc = None
    _CC_CACHE[key] = cc
    return cc


def bf16_supported(name: str, index: int = 0) -> bool:
    cc = _compute_capability(index)
    if cc is not None:
        return cc >= 8.0
    return not NO_BF16.search((name or "").upper())


def torch_bf16(torch: Any) -> bool:
    """bf16 in the hardware of the current CUDA device; ``is_bf16_supported()`` alone also counts the (slow) emulation
    on a T4 and similar. ``torch`` is passed in: the server itself does not import it."""
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:                                    # torch < 2.4 has no such argument
        if getattr(torch.version, "hip", None):
            return bool(torch.cuda.is_bf16_supported())
        return torch.cuda.get_device_capability()[0] >= 8


def is_colab() -> bool:
    return bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") is not None
                or os.path.isdir("/content/drive") or os.path.isdir("/content/sample_data"))


def _mounts() -> list[tuple[str, str]]:
    out = []
    try:
        with open("/proc/mounts", "r") as fh:
            for line in fh:
                p = line.split()
                if len(p) >= 3:
                    out.append((p[1].replace("\\040", " "), p[2]))
    except OSError:
        pass
    return sorted(out, key=lambda x: -len(x[0]))


def is_slow_fs(path: Path) -> bool:
    """Google Drive (Colab FUSE) or another network / FUSE mount: random HDF5 reads are slow there.
    RKA_TRAIN_STAGE=always / never overrides the detection."""
    mode = os.environ.get("RKA_TRAIN_STAGE", "auto").lower()
    if mode in ("always", "1", "yes"):
        return True
    if mode in ("never", "0", "no"):
        return False
    s = str(path)
    if s.startswith("/content/drive/") or "/MyDrive/" in s:
        return True
    try:
        rp = str(Path(path).resolve())
    except OSError:
        rp = s
    for mnt, fstype in _mounts():
        if rp == mnt or rp.startswith(mnt.rstrip("/") + "/"):
            return fstype.startswith("fuse") or fstype in ("nfs", "nfs4", "cifs", "smb3", "9p", "sshfs")
    return False


def local_work_dir(settings: Any) -> Path:
    """A fast local folder (not on Drive) for the staged shards and the feature cache."""
    d = Path(settings.data_dir)
    if not is_slow_fs(d) or os.environ.get("RKA_TRAIN_STAGE", "auto").lower() in ("always", "1", "yes"):
        return d
    if os.path.isdir("/content"):
        return Path("/content/rka_work")
    return Path.home() / ".cache" / "rka"


def stage_dir(settings: Any) -> Path:
    env = os.environ.get("RKA_TRAIN_STAGE_DIR")
    if env:
        return Path(env)
    if os.path.isdir("/content/rka_work"):
        return Path("/content/rka_work/shards_local")
    return local_work_dir(settings) / "shards_local"


def cache_dir(settings: Any) -> Path:
    env = os.environ.get("RKA_TRAIN_CACHE")
    return Path(env) if env else local_work_dir(settings) / "train_cache"


def _disk_free(path: Path) -> Optional[int]:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return int(shutil.disk_usage(p).free)
    except OSError:
        return None


def _ram() -> tuple[Optional[int], Optional[int]]:
    try:
        import psutil  # type: ignore[import-untyped]
        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    except Exception:  # noqa: BLE001
        pass
    total = avail = None
    try:
        with open("/proc/meminfo", "r") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return total, avail


def train_threads(cpu_count: int) -> tuple[int, str]:
    env = int(os.environ.get("RKA_TRAIN_THREADS", "0") or 0)
    if env > 0:
        return env, f"RKA_TRAIN_THREADS={env} ile sabitlendi"
    n = max(1, cpu_count - 1)
    return n, f"{cpu_count} çekirdekten biri arayüz sunucusuna bırakıldı"


def detect_hardware(settings: Any, gpus: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    if gpus is None:
        from .sysmon import get_monitor
        try:
            gpus = get_monitor().snapshot(history=False)["gpus"]
        except Exception:  # noqa: BLE001
            gpus = []
    out_gpus = []
    for g in gpus or []:
        total, used = g.get("memory_total_bytes"), g.get("memory_used_bytes")
        out_gpus.append({"index": g.get("index", len(out_gpus)), "name": g.get("name") or "GPU",
                         "memory_total_bytes": total,
                         "memory_free_bytes": None if total is None or used is None else max(0, total - used),
                         "bf16": bf16_supported(g.get("name") or "", int(g.get("index") or 0))})
    ram_total, ram_avail = _ram()
    cpus = os.cpu_count() or 1
    sd, cd = stage_dir(settings), cache_dir(settings)
    return {"gpus": out_gpus, "cpu_count": cpus, "ram_total_bytes": ram_total, "ram_available_bytes": ram_avail,
            "colab": is_colab(), "stage_dir": str(sd), "stage_free_bytes": _disk_free(sd), "cache_dir": str(cd),
            "cache_free_bytes": _disk_free(cd), "threads": train_threads(cpus)[0],
            "default_device": "gpu" if out_gpus else "cpu"}


# ================================================================================================ dataset facts
def dataset_facts(rows_by_file: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Counts of the selected shards from the catalogue rows: designs per split, RWG count N, frequencies."""
    splits: dict[str, int] = {}
    ns: list[int] = []
    freqs: list[float] = []
    ncoef: list[int] = []
    for rows in rows_by_file.values():
        for r in rows:
            splits[str(r.get("split"))] = splits.get(str(r.get("split")), 0) + 1
            if r.get("n_unknowns"):
                ns.append(int(r["n_unknowns"]))
            fq = r.get("grid_frequencies_hz") or r.get("frequencies_hz") or []     # nominal grid (jittered designs)
            if len(fq) > len(freqs):
                freqs = [float(x) for x in fq]
            if r.get("n_current_excitations") is not None:
                ncoef.append(int(r["n_current_excitations"]))
    ns.sort()
    return {"n_designs": sum(splits.values()), "splits": splits, "n_rwg_max": ns[-1] if ns else None,
            "n_rwg_median": ns[len(ns) // 2] if ns else None, "frequencies_hz": freqs, "n_freq": len(freqs) or None,
            "n_current_excitations": min(ncoef) if ncoef else None}


# ================================================================================================ staging
def staged_path(src: Path, sdir: Path) -> Path:
    tag = hashlib.sha1(str(src.parent.resolve()).encode(), usedforsecurity=False).hexdigest()[:8]
    return sdir / tag / src.name


def _up_to_date(src_st: os.stat_result, dst: Path) -> bool:
    try:
        st = dst.stat()
    except OSError:
        return False
    return st.st_size == src_st.st_size and abs(st.st_mtime - src_st.st_mtime) < 2.0


def staging_plan(shards: Sequence[str], settings: Any) -> dict[str, Any]:
    sdir = stage_dir(settings)
    files, need = [], 0
    for s in shards:
        src = Path(s)
        if not is_slow_fs(src):
            files.append({"src": str(src), "dst": str(src), "size": None, "copy": False, "staged": False})
            continue
        try:
            st = src.stat()
        except OSError:
            files.append({"src": str(src), "dst": str(src), "size": None, "copy": False, "staged": False})
            continue
        dst = staged_path(src, sdir)
        cp = not _up_to_date(st, dst)
        need += st.st_size if cp else 0
        files.append({"src": str(src), "dst": str(dst), "size": int(st.st_size), "copy": cp, "staged": True})
    free = _disk_free(sdir)
    staged = any(f["staged"] for f in files)
    ok = not staged or free is None or free > need + GIB
    msg = None
    if not ok:
        msg = (f"Yerel diskte yer yok: {need / GIB:.1f} GiB kopyalanacak, {(free or 0) / GIB:.1f} GiB boş "
               f"({sdir}). Daha az veri seti seçin ya da diskte yer açın.")
    return {"needed": staged, "stage_dir": str(sdir), "files": files, "bytes_to_copy": need,
            "bytes_total": sum(f["size"] or 0 for f in files if f["staged"]), "free_bytes": free, "ok": ok, "message": msg}


def copy_with_progress(src: Path, dst: Path, cb: Any = None, chunk: int = 16 * 2 ** 20) -> None:
    """Copy src -> dst (tmp + rename, keeps mtime); cb(bytes_done_in_this_file) every chunk."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    done = 0
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        while True:
            b = fi.read(chunk)
            if not b:
                break
            fo.write(b)
            done += len(b)
            if cb:
                cb(done)
    shutil.copystat(src, tmp)
    os.replace(tmp, dst)


# ================================================================================================ tuning
def _bytes_act(precision: str, gpu: bool) -> int:
    return 2 if gpu and precision in ("auto", "bf16-mixed", "16-mixed", "bf16", "16") else 4


def estimate_step_bytes(cfg_flat: dict[str, Any], B: int, E: int, chunk: int, gc: bool, N: int, gpu: bool,
                        n_params: Optional[int] = None) -> int:
    """Rough peak memory of one training step (+-2x; calibrated against the gpu24.yaml note: B=2, E=32, T=8192,
    N=66k, checkpointing -> ~0.6-0.9 GB). model.arch=abupt: see _abupt_step_bytes."""
    if is_abupt(cfg_flat):
        return _abupt_step_bytes(cfg_flat, B, chunk, gc, N, gpu, n_params)
    T = cfg_flat.get("data.token_budget") or N
    T = min(int(T), int(N))
    dim, nb = int(cfg_flat.get("model.dim", 128)), int(cfg_flat.get("model.n_blocks", 3))
    hd, hl = int(cfg_flat.get("model.head_dim", 128)), int(cfg_flat.get("model.head_layers", 2))
    e_head = min(chunk, E) if gc else E * 2
    head = e_head * T * hd * hl * 2
    trunk = T * dim * nb * (2 if gc else 8)
    lin = 0
    if cfg_flat.get("model.head") == "linear":      # complex64 wave states: kept per block + one recomputed block
        C, lb = int(cfg_flat.get("model.lin_dim") or 32), int(cfg_flat.get("model.lin_blocks") or 3)
        q = min(int(cfg_flat.get("data.n_query") or 0), N) if cfg_flat.get("model.decoder") == "query" else 0
        one = 3 * int(cfg_flat.get("data.knn") or 8) + 6
        lin = 8 * E * C * (T * (2 * lb + one * (1 if gc else lb)) + q * lb * (2 * int(cfg_flat.get("data.interp_k") or 4) + 6))
        head = 0
    rwg = N * E * 16
    if cfg_flat.get("model.decoder") == "query" and not any(float(cfg_flat.get(f"loss.{x}", 1) or 0) for x in ("sigma", "F", "sector", "rank")):
        rwg = 0                                     # data.compact: no far field in training
    act = (head + trunk + rwg) * _bytes_act(str(cfg_flat.get("train.precision", "32-true")), gpu) * 2
    state = 20 * (n_params or 1_500_000)
    return int(B * (act + lin) + state + 256 * 2 ** 20)


def is_abupt(cfg_flat: dict[str, Any]) -> bool:
    return (cfg_flat.get("model.arch") or "rcs") == "abupt"


def _abupt_step_bytes(cfg_flat: dict[str, Any], B: int, chunk: int, gc: bool, N: int, gpu: bool,
                      n_params: Optional[int]) -> int:
    """AB-UPT training step: the anchor (+ query) tokens through every block (SDPA attention: memory linear in the
    tokens), the head on the Kc coefficient excitations, the geometry branch (train_config.abupt_activation_bytes,
    bf16); with train.ff_every > 0 the full step also decodes all N RWGs (queries through every block, the head for
    exc_chunk excitations at a time). Per-block checkpointing keeps ~1 block of activations + the block inputs."""
    from .train_config import abupt_activation_bytes
    one = dict(cfg_flat, **{"data.batch_size": 1})
    act = abupt_activation_bytes(one)
    if int(cfg_flat.get("train.ff_every", 0) or 0) > 0:
        _dim, nb = int(cfg_flat.get("model.dim") or 192), int(cfg_flat.get("model.n_blocks") or 12)
        hd, hl = int(cfg_flat.get("model.head_dim") or 128), int(cfg_flat.get("model.head_layers") or 2)
        A = min(int(cfg_flat.get("data.n_anchor") or 16384), int(N))
        act = max(act, abupt_activation_bytes(dict(one, **{"data.n_query": max(0, int(N) - A)}))
                  + chunk * int(N) * hd * hl * 2 * 4)
    if gc:
        nb = max(1, int(cfg_flat.get("model.n_blocks") or 12))
        act = act * 2 // nb + act // 8
    act = act * (1 if _bytes_act(str(cfg_flat.get("train.precision", "32-true")), gpu) == 2 else 2)
    state = 20 * (n_params or 6_000_000)
    return int(B * act + state + 256 * 2 ** 20)


def _round_steps(x: float, q: int = 100) -> int:
    return max(q, int(x // q) * q)


def tune(cfg_flat: dict[str, Any], hw: dict[str, Any], facts: dict[str, Any], device: str, settings: Any,
         time_budget_s: Optional[float] = None, probe: Optional[dict[str, Any]] = None,
         n_params: Optional[int] = None) -> dict[str, Any]:
    """Run settings for this hardware. Returns {values: {dotted key: value}, reasons: {key: text}, notes: [...],
    method: "analytic" | "probe", estimate: {...}}. ``probe`` = result.json of autotune_worker."""
    gpu = device == "gpu"
    vals: dict[str, Any] = {}
    why: dict[str, str] = {}
    notes: list[str] = []
    N = int(facts.get("n_rwg_max") or cfg_flat.get("data.token_budget") or 4096)
    E0 = int(cfg_flat.get("data.n_exc_per_item", 32))
    B0 = int(cfg_flat.get("data.batch_size", 2))
    chunk0 = int(cfg_flat.get("model.exc_chunk", 16))
    gc0 = bool(cfg_flat.get("model.grad_checkpoint", False))
    g = (hw.get("gpus") or [None])[0] if gpu else None
    # AB-UPT: batch size 1 is an accuracy choice of the paper (with EMA), not a memory limit: never above the preset.
    # The same for the query decoder at batch 1 (uav_1m_linear.yaml: the learning rate belongs to that batch).
    capped = is_abupt(cfg_flat) or (cfg_flat.get("model.decoder") == "query" and B0 == 1)
    batches = tuple(b for b in BATCHES if b <= max(1, B0)) if capped else BATCHES
    cpus = int(hw.get("cpu_count") or 1)
    ram_avail = hw.get("ram_available_bytes") or 0
    est: dict[str, Any] = {}

    # ---- precision
    if gpu:
        bf16 = bool(g and g.get("bf16"))
        if probe and probe.get("bf16") is not None:
            bf16 = bool(probe["bf16"])
        vals["train.precision"] = "bf16-mixed" if bf16 else "16-mixed"
        why["train.precision"] = ("bf16 destekli GPU (Ampere ve sonrası)" if bf16
                                  else "GPU bf16 desteklemiyor (ör. T4): fp16 ve dinamik kayıp ölçekleme")
        vals["train.matmul_precision"] = "high"
        why["train.matmul_precision"] = "fp32 matris çarpımları TF32 ile (Ampere+; diğerlerinde etkisiz)"
        vals["train.accelerator"] = "gpu"
        why["train.accelerator"] = f"GPU: {g['name']}" if g else "GPU"
    else:
        vals["train.precision"] = "32-true"
        why["train.precision"] = "CPU: tam fp32"
        vals["train.accelerator"] = "cpu"
        why["train.accelerator"] = "CPU ile eğitim" + (" (GPU bulunamadı)" if not hw.get("gpus") else "")
    act_prec = vals["train.precision"]
    flat_p = dict(cfg_flat, **{"train.precision": act_prec})

    # ---- batch / excitations / chunk / checkpointing
    if probe and probe.get("ok") and probe.get("batch_size"):
        B, E = int(probe["batch_size"]), int(probe["n_exc_per_item"])
        chunk, gc = int(probe["exc_chunk"]), bool(probe["grad_checkpoint"])
        if gpu and probe.get("budget_bytes"):
            frac = probe.get("peak_bytes", 0) / max(1, probe.get("free_bytes") or probe["budget_bytes"])
            why["data.batch_size"] = (f"batch {B}: GPU boş belleğinin %{100 * frac:.0f}'i "
                                      f"({probe['peak_bytes'] / GIB:.1f} GiB), deneme ile ölçüldü")
        else:
            why["data.batch_size"] = f"batch {B}: ön ayar (CPU'da büyük batch adımı yalnızca yavaşlatır), deneme ile ölçüldü"
        est["peak_bytes"] = probe.get("peak_bytes")
    elif gpu and g and g.get("memory_free_bytes"):
        budget = ANALYTIC_BUDGET * g["memory_free_bytes"]
        B, E, chunk, gc = None, E0, chunk0, gc0
        for gc_try in ([gc0] if gc0 else [False, True]):
            fit = [b for b in batches if estimate_step_bytes(flat_p, b, E, chunk, gc_try, N, True, n_params) <= budget]
            if fit and (fit[-1] >= min(2, batches[-1]) or gc_try):
                B, gc = fit[-1], gc_try
                break
        while B is None and E > 8:
            E //= 2
            fit = [b for b in batches if estimate_step_bytes(flat_p, b, E, chunk, True, N, True, n_params) <= budget]
            if fit:
                B, gc = fit[-1], True
        if B is None:
            B, gc, chunk = 1, True, min(chunk, 8)
            notes.append("Tahmine göre bellek çok dar: batch 1, akım parçası 8. 'Otomatik ayarla' ile ölçün.")
        peak = estimate_step_bytes(flat_p, B, E, chunk, gc, N, True, n_params)
        est["peak_bytes"] = peak
        why["data.batch_size"] = (f"batch {B}: tahmini {peak / GIB:.1f} GiB, boş belleğin %"
                                  f"{100 * peak / g['memory_free_bytes']:.0f}'i (analitik tahmin ±2x)")
    else:
        B, E, chunk, gc = B0, E0, chunk0, False
        peak = estimate_step_bytes(flat_p, B, E, chunk, gc, N, False, n_params)
        while ram_avail and peak > 0.5 * ram_avail and B > 1:
            B //= 2
            peak = estimate_step_bytes(flat_p, B, E, chunk, gc, N, False, n_params)
        est["peak_bytes"] = peak
        why["data.batch_size"] = (f"batch {B}: CPU'da ön ayar korunur (tahmini {peak / GIB:.1f} GiB RAM)"
                                  if B == B0 else f"batch {B}: RAM'e sığması için küçültüldü")
    vals["data.batch_size"] = B
    vals["data.n_exc_per_item"] = E
    why["data.n_exc_per_item"] = ("ön ayardaki değer" if E == E0 else f"bellek için {E0} → {E} uyarım/öğe")
    vals["model.exc_chunk"] = chunk
    why["model.exc_chunk"] = ("ön ayardaki değer" if chunk == chunk0 else f"bellek için {chunk0} → {chunk}")
    vals["model.grad_checkpoint"] = gc
    why["model.grad_checkpoint"] = ("geri yayılımda yeniden hesaplama açık: bellek az, adım ~%30 yavaş" if gc
                                    else "kapalı: bellek yeterli, daha hızlı")
    if int(cfg_flat.get("data.max_coef_exc", 0) or 0) > E:
        vals["data.max_coef_exc"] = E
        why["data.max_coef_exc"] = "uyarım/öğe sayısını aşamaz"

    # ---- DataLoader
    if gpu:
        free_cores = max(0, cpus - 2)                   # the training process + the UI server
        item = N * 100                                  # ~6 MB / item at N = 66k
        per_worker = GIB + 4 * B * item
        by_ram = int(0.25 * ram_avail // per_worker) if ram_avail else 2
        nw = max(0, min(4, free_cores, by_ram))
        vals["data.num_workers"] = nw
        why["data.num_workers"] = (f"{cpus} çekirdek ({free_cores} boş), RAM {ram_avail / GIB:.0f} GiB boş → {nw} işçi"
                                   if nw else f"{cpus} çekirdek: ayrı veri işçisi için yer yok (ana süreç okur)")
        pf = 4 if ram_avail > 16 * GIB else 2
        vals["data.prefetch_factor"] = pf if nw else None
        why["data.prefetch_factor"] = f"işçi başına {pf} batch önceden" if nw else "işçi yok"
        vals["data.pin_memory"] = True
        why["data.pin_memory"] = "GPU'ya eşzamansız kopyalama"
    else:
        vals["data.num_workers"] = 0
        why["data.num_workers"] = "CPU eğitiminde çekirdekler hesaba ayrılır"
        vals["data.prefetch_factor"] = None
        why["data.prefetch_factor"] = "işçi yok"
        vals["data.pin_memory"] = False
        why["data.pin_memory"] = "GPU yok"
    # features of a design: ~150 bytes per unknown with a small token budget (AB-UPT, measured at N = 1M); beyond the
    # memory limit the data set itself reads them back from cache_dir
    feat = int(facts.get("n_designs") or 0) * N * (150 if is_abupt(cfg_flat) else 400)
    if ram_avail and feat > 0.6 * ram_avail and is_abupt(cfg_flat):
        notes.append(f"Tasarım bilgileri en çok ~{feat / GIB:.0f} GiB tutar (boş RAM {ram_avail / GIB:.0f} GiB): "
                     "sığmayanlar yerel diskten okunur, eğitim yavaşlayabilir.")
    elif ram_avail and feat > 0.6 * ram_avail:
        notes.append(f"Öznitelik önbelleği RAM'de ~{feat / GIB:.0f} GiB tutabilir (boş {ram_avail / GIB:.0f} GiB): "
                     "daha az veri seti seçin.")
    vals["data.cache_dir"] = str(cache_dir(settings))
    why["data.cache_dir"] = "öznitelik önbelleği hızlı yerel diskte"
    thr, thr_why = train_threads(cpus)
    runtime = {"threads": thr}
    why["runtime.threads"] = f"{thr} iş parçacığı: {thr_why}"

    # ---- steps from the time budget, validation interval
    sps = None
    if probe and probe.get("seconds_per_step"):
        sps = 1.0 / float(probe["seconds_per_step"])
        est["steps_per_s"] = sps
    max_steps = int(cfg_flat.get("train.max_steps") or -1)
    if time_budget_s and time_budget_s > 0:
        if sps:
            steps = _round_steps(time_budget_s * sps * 0.8)
            vals["train.max_steps"] = steps
            why["train.max_steps"] = (f"{time_budget_s / 3600:.1f} saat × {sps:.2f} adım/sn (ölçülen) × 0,8 "
                                      "(veri + doğrulama payı)")
            max_steps = steps
        else:
            notes.append("Süre hedefinden adım sayısı için hız ölçülmeli: 'Otomatik ayarla'.")
    if sps and max_steps > 0:
        vci = _round_steps(min((VAL_EVERY_LARGE_S if N > 500_000 else VAL_EVERY_S) * sps * 0.9, max(1, max_steps // 3)), 50 if max_steps >= 150 else 1)
        tk = dict(cfg_flat.get("train.trainer_kwargs") or {})
        tk.update(val_check_interval=int(vci), check_val_every_n_epoch=None)
        vals["train.trainer_kwargs"] = tk
        every = f"{vci / sps / 60:.0f} dk'da bir" if vci / sps >= 90 else f"{vci / sps:.0f} sn'de bir"
        why["train.trainer_kwargs"] = f"doğrulama (ve last.ckpt) her {int(vci)} adımda ≈ {every}"
        wu = int(cfg_flat.get("train.warmup_steps", 0) or 0)
        if wu > max_steps // 10:
            vals["train.warmup_steps"] = max(1, max_steps // 10)
            why["train.warmup_steps"] = "kısa eğitim: ısınma adımların %10'u"
        est["train_seconds"] = max_steps / sps
    if gpu and not hw.get("gpus"):
        notes.append("GPU bulunamadı.")
    return {"values": vals, "reasons": why, "runtime": runtime, "notes": notes,
            "method": "probe" if probe and probe.get("ok") else "analytic", "estimate": est,
            "probe": probe, "hardware": hw, "dataset": facts}


# ================================================================================================ probe jobs
class ProbeManager:
    """One hardware probe at a time, in a subprocess (torch + CUDA stay out of the server process)."""

    def __init__(self, settings: Any):
        self.settings = settings
        self.root = Path(settings.data_dir) / "autotune"
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()

    def active(self) -> Optional[str]:
        with self._lock:
            for pid_, p in list(self._procs.items()):
                if p.poll() is None:
                    return pid_
                self._procs.pop(pid_, None)
        return None

    def start(self, request: dict[str, Any]) -> str:
        if self.active():
            raise RuntimeError("Bir donanım denemesi zaten sürüyor.")
        pid_ = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        d = self.root / pid_
        d.mkdir(parents=True, exist_ok=True)
        write_json_atomic(d / "request.json", request)
        env = dict(os.environ)
        paths = [str(REPO_ROOT), str(REPO_ROOT / "surrogate"), str(REPO_ROOT / "python")]
        env["PYTHONPATH"] = os.pathsep.join(paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        env["PYTHONUNBUFFERED"] = "1"
        thr = int(request.get("threads") or 1)
        if request.get("device") == "cpu":
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env[k] = str(thr)
        with open(d / "probe.log", "ab") as logf:
            p = spawn([sys.executable, "-m", "backend.app.autotune_worker", str(d)], cwd=str(d), env=env,
                      stdout=logf, stderr=subprocess.STDOUT)
        with self._lock:
            self._procs[pid_] = p
        self._gc()
        return pid_

    def _gc(self, keep: int = 20) -> None:
        try:
            dirs = sorted((x for x in self.root.iterdir() if x.is_dir()), key=lambda x: x.name)
        except OSError:
            return
        for x in dirs[:-keep]:
            shutil.rmtree(x, ignore_errors=True)

    def get(self, pid_: str) -> Optional[dict[str, Any]]:
        if not re.fullmatch(r"[0-9A-Za-z-]+", pid_ or ""):
            return None
        d = self.root / pid_
        if not d.is_dir():
            return None
        req = read_json(d / "request.json") or {}
        prog = []
        try:
            for line in (d / "progress.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    prog.append(json.loads(line))
                except ValueError:
                    pass
        except OSError:
            pass
        res = read_json(d / "result.json")
        with self._lock:
            p = self._procs.get(pid_)
        running = p is not None and p.poll() is None
        if res is not None:
            status = "done" if res.get("ok") else "failed"
        elif running:
            status = "running"
        else:
            status = "failed"
            if p is None and not prog:
                status = "lost"
        err = (res or {}).get("error")
        if status in ("failed", "lost") and not err:
            try:
                err = (d / "probe.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1][:400]
            except (OSError, IndexError):
                err = "deneme sonlandı"
        return {"id": pid_, "status": status, "progress": prog, "fraction": prog[-1].get("fraction") if prog else 0.0,
                "message": prog[-1].get("msg") if prog else "Başlatılıyor…", "result": res, "error": err,
                "request": {k: req.get(k) for k in ("device", "time_budget_s", "preset", "variant")}}

    def cancel(self, pid_: str) -> None:
        with self._lock:
            p = self._procs.get(pid_)
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


def round_budget_hours(h: Any) -> Optional[float]:
    try:
        v = float(h)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None
