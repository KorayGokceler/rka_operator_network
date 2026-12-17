"""Surrogate training runs started from the web UI ("Model eğitimi"), and the loss curves of every run directory.

A run started here is one directory ``<model root>/<name>/`` (model root = RKA_MODEL_DIRS[0], else
RKA_DATA_DIR/models) and one subprocess ``python -m backend.app.train_worker <run dir>`` in its own session. All state
lives in the directory, so a page reload or a backend restart finds the run again:

    config.json      the full surrogate config (also what the "Veri seti" model list looks for)
    ui_job.json      request, preset, device, pid + process start time, host
    status.json      written by the worker: preparing | training | evaluating | finished | failed | stopped
    train.log        stdout + stderr of the worker
    stop_request     present -> the worker stops at the next step (checkpoint saved), see TrainingManager.stop
    metrics.jsonl    loss curves (rka_surrogate.train.MetricsLog), progress.json, run_meta.json, *.ckpt, tb/
    eval.json        surface-current relative L2 error of the best checkpoint on val / test (end of training)

Runs started elsewhere (a TRUBA / Colab run directory synced to Drive) are listed too when they carry one of
metrics.jsonl, a Lightning CSV log (metrics.csv), TensorBoard event files (tb/) or progress.json; their curves are read
from the richest of these.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from . import REPO_ROOT
from .storage import read_json, write_json_atomic

log = logging.getLogger("rka.training")

SURROGATE_DIR = REPO_ROOT / "surrogate"
ACTIVE = ("starting", "staging", "preparing", "training", "evaluating", "stopping")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SKIP_DIRS = {"cache", "node_modules", "__pycache__", "work", "checkpoints", "lightning_logs", "report", "plots"}
STALE_S = 600.0                    # an external run whose files did not change for this long is no longer "running"


# ================================================================================================ processes
def _proc_start_time(pid: int) -> Optional[float]:
    try:
        import psutil  # type: ignore[import-untyped]
        p = psutil.Process(pid)
        if p.status() == psutil.STATUS_ZOMBIE:
            return None
        return float(p.create_time())
    except ImportError:
        pass
    except Exception:  # noqa: BLE001 - NoSuchProcess / AccessDenied
        return None
    try:
        with open(f"/proc/{pid}/stat", "r") as fh:
            parts = fh.read().rsplit(")", 1)[1].split()
        if parts[0] == "Z":
            return None
        return float(parts[19])                      # starttime (clock ticks since boot): only compared for equality
    except (OSError, IndexError, ValueError):
        pass
    try:
        os.kill(pid, 0)
        return -1.0                                  # alive, start time unknown
    except (OSError, ValueError):
        return None


def pid_alive(pid: Optional[int], start: Optional[float]) -> bool:
    if not pid:
        return False
    st = _proc_start_time(int(pid))
    if st is None:
        return False
    if start is None or st == -1.0 or start == -1.0:
        return True
    return abs(st - float(start)) < 1.0


def _host() -> str:
    try:
        return socket.gethostname()
    except OSError:
        return ""


def _signal(pid: int, sig: int, group: bool = False) -> None:
    try:
        if group and hasattr(os, "killpg"):
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    except (OSError, ProcessLookupError):
        pass


# ================================================================================================ metrics readers
def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and v not in (float("inf"), float("-inf")) else None


class Curves:
    """Train / val rows ({"step", "t", "epoch", "metrics": {name: value}}) + lr points + meta from one source."""

    def __init__(self, source: Optional[str]):
        self.source = source
        self.train: list[dict[str, Any]] = []
        self.val: list[dict[str, Any]] = []
        self.lr: list[tuple[int, float]] = []
        self.start: Optional[dict[str, Any]] = None
        self.end: Optional[dict[str, Any]] = None


def read_metrics_jsonl(path: Path) -> Curves:
    c = Curves("metrics.jsonl")
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except OSError:
        return c
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue                             # a half-written last line
        if not isinstance(r, dict):
            continue
        ev = r.get("event")
        step = int(r.get("step") or 0)
        if ev == "start":
            # a resumed run continues the file from its checkpoint step: forget what came after it
            c.train = [x for x in c.train if x["step"] <= step]
            c.val = [x for x in c.val if x["step"] <= step]
            c.lr = [x for x in c.lr if x[0] <= step]
            c.start, c.end = r, None
            continue
        if ev == "end":
            c.end = r
            continue
        m = r.get("metrics") or {}
        if r.get("split") == "train":
            row = {"step": step, "t": _f(r.get("t")), "epoch": r.get("epoch"),
                   "metrics": {k[len("train/"):]: v for k, v in m.items() if k.startswith("train/") and _f(v) is not None}}
            c.train.append(row)
            if _f(r.get("lr")) is not None:
                c.lr.append((step, float(r["lr"])))
        elif r.get("split") == "val":
            vm: dict[str, float] = {}
            for k, v in m.items():
                if _f(v) is None:
                    continue
                if k.startswith("val/"):
                    vm[k[len("val/"):]] = float(v)
                elif k.startswith("val_raw/"):
                    vm["raw_" + k[len("val_raw/"):]] = float(v)
            c.val.append({"step": step, "t": _f(r.get("t")), "epoch": r.get("epoch"), "metrics": vm})
    return c


def _split_metric(name: str) -> tuple[Optional[str], Optional[str]]:
    """Lightning metric name -> (split, short name); the *_epoch aggregates of step-logged train metrics are skipped."""
    if name.startswith("train/"):
        k = name[len("train/"):]
        if k.endswith("_epoch"):
            return None, None
        return "train", k[:-len("_step")] if k.endswith("_step") else k
    if name.startswith("val/"):
        return "val", name[len("val/"):]
    if name.startswith("val_raw/"):
        return "val", "raw_" + name[len("val_raw/"):]
    if name.startswith("lr-"):
        return "lr", name
    return None, None


def read_lightning_csv(path: Path) -> Curves:
    c = Curves("metrics.csv")
    try:
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
            rows = list(csv.DictReader(fh))
    except (OSError, csv.Error):
        return c
    train: dict[int, dict[str, float]] = {}
    val: dict[int, dict[str, float]] = {}
    lr: dict[int, float] = {}
    for r in rows:
        try:
            step = int(float(r.get("step") or 0))
        except ValueError:
            continue
        for k, v in r.items():
            x = _f(v) if v not in (None, "") else None
            if x is None or not k:
                continue
            split, name = _split_metric(k)
            if split == "train":
                train.setdefault(step, {})[name] = x          # type: ignore[index]
            elif split == "val":
                val.setdefault(step, {})[name] = x            # type: ignore[index]
            elif split == "lr":
                lr[step] = x
    c.train = [{"step": s, "t": None, "epoch": None, "metrics": m} for s, m in sorted(train.items())]
    c.val = [{"step": s, "t": None, "epoch": None, "metrics": m} for s, m in sorted(val.items())]
    c.lr = sorted(lr.items())
    return c


def read_tensorboard(tb_dir: Path) -> Optional[Curves]:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # type: ignore
    except Exception:  # noqa: BLE001 - tensorboard not installed
        return None
    c = Curves("tensorboard")
    try:
        acc = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})
        acc.Reload()
        tags = acc.Tags().get("scalars", [])
    except Exception as exc:  # noqa: BLE001 - truncated / unreadable event file
        log.warning("TensorBoard kaydı okunamadı (%s): %s", tb_dir, exc)
        return None
    train: dict[int, dict[str, Any]] = {}
    val: dict[int, dict[str, Any]] = {}
    lr: dict[int, float] = {}
    for tag in tags:
        split, name = _split_metric(tag)
        if split is None:
            continue
        for ev in acc.Scalars(tag):
            x = _f(ev.value)
            if x is None:
                continue
            if split == "lr":
                lr[int(ev.step)] = x
                continue
            tgt = train if split == "train" else val
            row = tgt.setdefault(int(ev.step), {"t": float(ev.wall_time), "m": {}})
            row["m"][name] = x
            row["t"] = max(row["t"], float(ev.wall_time))
    c.train = [{"step": s, "t": r["t"], "epoch": None, "metrics": r["m"]} for s, r in sorted(train.items())]
    c.val = [{"step": s, "t": r["t"], "epoch": None, "metrics": r["m"]} for s, r in sorted(val.items())]
    c.lr = sorted(lr.items())
    return c


def read_progress_history(progress: dict[str, Any]) -> Curves:
    """Epoch-level history of progress.json (rka_surrogate.train.ProgressFile) as the last resort."""
    c = Curves("progress.json")
    for h in progress.get("history") or []:
        step = int(h.get("step") or 0)
        tm, vm = {}, {}
        for k, v in h.items():
            x = _f(v)
            if x is None:
                continue
            if k.startswith("train/") and k.endswith("_epoch"):
                tm[k[len("train/"):-len("_epoch")]] = x
            elif k.startswith("train/") and not k.endswith("_step") and k[len("train/"):] + "_epoch" not in \
                    {kk[len("train/"):] for kk in h if kk.startswith("train/")}:
                tm[k[len("train/"):]] = x
            elif k.startswith("val/"):
                vm[k[len("val/"):]] = x
            elif k.startswith("val_raw/"):
                vm["raw_" + k[len("val_raw/"):]] = x
        if tm:
            c.train.append({"step": step, "t": None, "epoch": h.get("epoch"), "metrics": tm})
        if vm:
            c.val.append({"step": step, "t": None, "epoch": h.get("epoch"), "metrics": vm})
    return c


def _downsample(rows: list[Any], n: int) -> list[Any]:
    if n <= 0 or len(rows) <= n:
        return rows
    step = (len(rows) - 1) / (n - 1)
    idx = sorted({int(round(i * step)) for i in range(n)})
    return [rows[i] for i in idx]


def dataset_record(shards: Sequence[str]) -> dict[str, Any]:
    """<run>/dataset.json: the shard families a run was trained on (original paths, before local staging), so the Demo
    tab still matches the run to its family after the staged copy is gone (e.g. a Colab restart)."""
    keys: set[str] = set()
    profiles: list[str] = []
    try:
        from .demo import family_key, read_shard_meta
    except ImportError:  # pragma: no cover - demo module absent
        family_key = read_shard_meta = None  # type: ignore[assignment]
    if read_shard_meta is not None:
        for p in shards:
            try:
                m = read_shard_meta(str(p))
            except Exception:  # noqa: BLE001 - unreadable file: no family
                m = None
            if m is None:
                continue
            keys.add(family_key(m))
            if m.profile and m.profile not in profiles:
                profiles.append(m.profile)
    return {"family_keys": sorted(keys), "files": [str(p) for p in shards],
            "profile": profiles[0] if len(profiles) == 1 else (profiles or None)}


def _columns(rows: list[dict[str, Any]]) -> dict[str, Any]:
    names: list[str] = []
    for r in rows:
        for k in r["metrics"]:
            if k not in names:
                names.append(k)
    return {"step": [r["step"] for r in rows], "t": [r["t"] for r in rows],
            "series": {k: [r["metrics"].get(k) for r in rows] for k in names}}


def _tail_text(path: Path, max_bytes: int = 65536) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            data = fh.read()
    except OSError:
        return ""
    text = data.decode("utf-8", errors="replace")
    if size > max_bytes:
        text = text.split("\n", 1)[-1]
    return text


def _sig(paths: Sequence[Path]) -> tuple:
    out = []
    for p in paths:
        try:
            st = p.stat()
            out.append((str(p), st.st_size, st.st_mtime))
        except OSError:
            out.append((str(p), None, None))
    return tuple(out)


# ================================================================================================ manager
class TrainingManager:
    def __init__(self, settings: Any):
        self.settings = settings
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()
        self._runs: dict[str, Path] = {}             # id -> run dir (discovery cache)
        self._scan_at = 0.0
        self._scan_thread: Optional[threading.Thread] = None
        self._cache: dict[tuple[str, str], tuple[tuple, Any]] = {}
        self.scan_ttl_s = float(os.environ.get("RKA_TRAIN_SCAN_TTL", "15"))
        self.stop_grace_s = float(os.environ.get("RKA_TRAIN_STOP_GRACE", "45"))
        self.max_active = max(1, int(os.environ.get("RKA_TRAIN_MAX_RUNS", "1")))
        thr = int(os.environ.get("RKA_TRAIN_THREADS", "0"))
        self.threads = thr if thr > 0 else max(1, os.cpu_count() or 1)
        self.host = _host()

    # ---------------------------------------------------------------------------------------------- folders
    @property
    def roots(self) -> list[Path]:
        return list(self.settings.model_dirs) or [Path(self.settings.data_dir) / "models"]

    @property
    def root(self) -> Path:
        return self.roots[0]

    @staticmethod
    def run_id(path: Path) -> str:
        return hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:12]

    def _register(self, path: Path) -> str:
        rid = self.run_id(path)
        with self._lock:
            self._runs[rid] = path.resolve()
        return rid

    @staticmethod
    def is_run_dir(d: Path, names: Optional[set[str]] = None) -> bool:
        try:
            names = names if names is not None else set(os.listdir(d))
        except OSError:
            return False
        if names & {"ui_job.json", "metrics.jsonl", "progress.json", "metrics.csv"}:
            return True
        if any(n.endswith(".ckpt") for n in names) and names & {"config.json", "config.yaml", "run_meta.json"}:
            return True
        if "tb" in names:
            try:
                return any(n.startswith("events.out.tfevents") for n in os.listdir(d / "tb"))
            except OSError:
                return False
        return False

    def _scan(self, depth: int = 4) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for i, root in enumerate(self.roots):
            depth_r = depth if i == 0 else max(1, depth - 1)    # e.g. the whole Drive: one level less
            if not root.is_dir():
                continue
            base = len(root.resolve().parts)
            for dirpath, dirnames, filenames in os.walk(root):
                d = Path(dirpath)
                names = set(filenames) | set(dirnames)
                if d != root and self.is_run_dir(d, names):
                    run = d.parent if d.name.startswith("version_") and "metrics.csv" in names \
                        and not self.is_run_dir(d.parent) else d
                    found[self.run_id(run)] = run.resolve()
                    dirnames[:] = [x for x in dirnames if re.fullmatch(r"m\d+", x)]    # ensemble members
                    continue
                if len(d.resolve().parts) - base >= depth_r:
                    dirnames[:] = []
                dirnames[:] = sorted(x for x in dirnames if not x.startswith(".") and x not in SKIP_DIRS and x != "tb")
        return found

    def _refresh(self) -> None:
        try:
            found = self._scan()
        except Exception:  # noqa: BLE001 - a bad folder must not break the page
            log.exception("eğitim klasörleri taranamadı")
            return
        with self._lock:
            # UI runs registered since the scan started stay; deleted directories disappear
            keep = {k: v for k, v in self._runs.items() if v.is_dir() and k not in found and (v / "ui_job.json").is_file()}
            self._runs = {**found, **keep}
            self._scan_at = time.time()

    def discover(self, wait: bool = False) -> dict[str, Path]:
        """Run directories (id -> path); the folders are re-scanned in the background every scan_ttl_s seconds."""
        first = self._scan_at == 0.0
        if first or wait:
            self._refresh()
        elif time.time() - self._scan_at > self.scan_ttl_s and not (self._scan_thread and self._scan_thread.is_alive()):
            self._scan_thread = threading.Thread(target=self._refresh, name="train-scan", daemon=True)
            self._scan_thread.start()
        # the UI's own folder is cheap to list: new runs appear at once
        try:
            for d in self.root.iterdir() if self.root.is_dir() else []:
                if d.is_dir() and (d / "ui_job.json").is_file():
                    self._register(d)
        except OSError:
            pass
        with self._lock:
            return {k: v for k, v in self._runs.items() if v.is_dir()}

    def path_of(self, rid: str) -> Optional[Path]:
        runs = self.discover()
        if rid not in runs:
            runs = self.discover(wait=True)
        return runs.get(rid)

    # ---------------------------------------------------------------------------------------------- cached reads
    def _cached(self, kind: str, run: Path, deps: Sequence[Path], fn: Any) -> Any:
        key = (kind, str(run))
        sig = _sig(deps)
        hit = self._cache.get(key)
        if hit and hit[0] == sig:
            return hit[1]
        val = fn()
        self._cache[key] = (sig, val)
        return val

    def curves(self, run: Path) -> Curves:
        mj = run / "metrics.jsonl"
        if mj.is_file():
            return self._cached("jsonl", run, [mj], lambda: read_metrics_jsonl(mj))
        csvs = sorted(run.glob("metrics.csv")) or sorted(run.glob("version_*/metrics.csv")) \
            or sorted(run.glob("*/version_*/metrics.csv"))
        if csvs:
            p = max(csvs, key=lambda x: x.stat().st_mtime)
            return self._cached("csv", run, [p], lambda: read_lightning_csv(p))
        tb = run / "tb"
        events = sorted(tb.glob("events.out.tfevents*")) if tb.is_dir() else []
        if events:
            c = self._cached("tb", run, events, lambda: read_tensorboard(tb))
            if c is not None and (c.train or c.val):
                return c
        prog = read_json(run / "progress.json")
        if isinstance(prog, dict):
            return self._cached("progress", run, [run / "progress.json"], lambda: read_progress_history(prog))
        return Curves(None)

    # ---------------------------------------------------------------------------------------------- status
    def _alive(self, run: Path, job: dict[str, Any]) -> bool:
        if job.get("host") and job.get("host") != self.host:
            return False
        proc = self._procs.get(str(run))
        if proc is not None and proc.poll() is not None:
            self._procs.pop(str(run), None)          # reaped (no zombie)
            return False
        return pid_alive(job.get("pid"), job.get("pid_start"))

    def _last_change(self, run: Path) -> Optional[float]:
        ts = []
        for n in ("metrics.jsonl", "progress.json", "status.json", "train.log"):
            try:
                ts.append((run / n).stat().st_mtime)
            except OSError:
                pass
        tb = run / "tb"
        if tb.is_dir():
            for p in tb.glob("events.out.tfevents*"):
                try:
                    ts.append(p.stat().st_mtime)
                except OSError:
                    pass
        return max(ts) if ts else None

    def status_of(self, run: Path) -> dict[str, Any]:
        job = read_json(run / "ui_job.json")
        st = read_json(run / "status.json") or {}
        prog = read_json(run / "progress.json") or {}
        stop_req = (run / "stop_request").exists()
        updated = self._last_change(run)
        out: dict[str, Any] = {"error": st.get("error") or prog.get("error"), "updated": updated,
                               "phase": {k: st.get(k) for k in ("copied_bytes", "total_bytes", "files_done", "files_total",
                                                                "file", "split", "split_index", "n_splits", "message")
                                         if st.get(k) is not None},
                               "device_used": st.get("device"), "precision": st.get("precision")}
        has_last = (run / "last.ckpt").is_file()
        if isinstance(job, dict) and (not job.get("host") or job.get("host") == self.host):
            alive = self._alive(run, job)
            s = st.get("status")
            if alive:
                status = "stopping" if stop_req else (s if s in ("staging", "preparing", "training", "evaluating") else "starting")
                # a running worker reports its own errors in status.json; progress.json may still hold the error of
                # the previous (stopped) attempt until the resumed training loop rewrites it
                out["error"] = st.get("error")
            elif s in ("finished", "failed", "stopped"):
                status = s
            elif stop_req:
                status = "stopped"
            elif job.get("pid") is None and time.time() - float(job.get("created") or 0) < 30:
                status = "starting"
            else:
                status = "failed"
                out["error"] = out["error"] or ("Eğitim süreci sonlandı (çalışma zamanı yeniden başlatılmış olabilir; "
                                                "ayrıntı train.log'da). 'Devam ettir' ile last.ckpt'den sürdürülebilir.")
            out.update(status=status, can_stop=alive and not stop_req, source="ui",
                       can_resume=not alive and status not in ACTIVE and has_last)
            return out
        # a run of another machine / started outside the UI: judge by its files
        s = st.get("status") or prog.get("status")
        recent = updated is not None and time.time() - updated < STALE_S
        if s in ("finished", "failed", "stopped"):
            status = s
        elif s in ("running", "training", "staging", "preparing", "evaluating", "starting") or (s is None and recent):
            status = ("training" if s in (None, "running") else s) if recent else "stale"
        else:
            status = "unknown"
        out.update(status=status, can_stop=False, source="ui" if isinstance(job, dict) else "external",
                   can_resume=isinstance(job, dict) and has_last and status not in ("training", "staging", "preparing",
                                                                                     "evaluating", "starting"))
        return out

    def summary(self, rid: str, run: Path, root: Optional[Path] = None) -> dict[str, Any]:
        job = read_json(run / "ui_job.json")
        job = job if isinstance(job, dict) else {}
        st = self.status_of(run)
        c = self.curves(run)
        prog = read_json(run / "progress.json") or {}
        cfg = read_json(run / "config.json")
        if not isinstance(cfg, dict):
            cfg = (job.get("config") if isinstance(job.get("config"), dict) else None) or {}
        tc, dc = cfg.get("train") or {}, cfg.get("data") or {}
        step = max([r["step"] for r in c.train] + [r["step"] for r in c.val] + [int(prog.get("step") or 0)])
        total = None
        if c.start and c.start.get("total_steps"):
            total = int(c.start["total_steps"])
        elif _f(tc.get("max_steps")) and float(tc["max_steps"]) > 0:
            total = int(tc["max_steps"])
        monitor = (c.start or {}).get("monitor") or tc.get("monitor") or "val/loss"
        best = self._best(run, c, monitor)
        last_train = c.train[-1]["metrics"].get("total") if c.train else None
        # val/total = the train/total formula (with the current term); val/loss of older runs lacks that term
        last_val = (c.val[-1]["metrics"].get("total", c.val[-1]["metrics"].get("loss"))) if c.val else None
        rate, eta, elapsed = self._rate(c, step, total, st["status"])
        ev = read_json(run / "eval.json")
        root = root or next((r for r in self.roots if self._inside(run, r)), None)
        name = str(run.relative_to(root.resolve())) if root is not None and self._inside(run, root) else run.name
        ckpts = sorted(p.name for p in run.glob("*.ckpt"))
        return {
            "id": rid, "name": name, "path": str(run), "root": str(root) if root else None, **st,
            "preset": job.get("preset"), "variant": job.get("variant"), "device": st.get("device_used") or job.get("device"),
            "created": job.get("created") or (c.start or {}).get("t") or prog.get("started"),
            "step": step, "total_steps": total, "epoch": prog.get("epoch"),
            "last_train_loss": last_train, "last_val_loss": last_val, "monitor": monitor, "best": best,
            "steps_per_s": rate, "eta_s": eta, "elapsed_s": elapsed,
            "checkpoints": ckpts, "has_checkpoint": bool(ckpts),
            "in_model_list": (run / "config.json").is_file() and bool(ckpts),
            "eval": ev if isinstance(ev, dict) else None, "metrics_source": c.source,
            "config": {"max_steps": tc.get("max_steps"), "batch_size": dc.get("batch_size"), "lr": tc.get("lr"),
                       "token_budget": dc.get("token_budget"), "train_freq_indices": dc.get("train_freq_indices"),
                       "shards": dc.get("shards"), "backbone": (cfg.get("model") or {}).get("backbone"),
                       "ema_decay": tc.get("ema_decay"), "coef_weight": (cfg.get("loss") or {}).get("coef")},
        }

    @staticmethod
    def _inside(p: Path, root: Path) -> bool:
        try:
            p.resolve().relative_to(root.resolve())
            return True
        except (ValueError, OSError):
            return False

    @staticmethod
    def _best(run: Path, c: Curves, monitor: str) -> Optional[dict[str, Any]]:
        if c.end and isinstance(c.end.get("best"), dict) and _f(c.end["best"].get("score")) is not None:
            b = c.end["best"]
            return {"score": float(b["score"]), "monitor": b.get("monitor") or monitor, "path": b.get("path"), "step": None}
        key = monitor.split("/", 1)[-1] if monitor.startswith("val/") else None
        cands = [(r["metrics"][key], r["step"]) for r in c.val if key and _f(r["metrics"].get(key)) is not None]
        if cands:
            score, step = min(cands)
            return {"score": float(score), "monitor": monitor, "path": None, "step": step}
        best = None                                  # only the checkpoint names: best-epoch=NN-<tag>=<score>.ckpt
        for p in run.glob("best-*.ckpt"):
            try:
                s = float(p.name.rsplit("=", 1)[1][:-5])
            except (IndexError, ValueError):
                continue
            if best is None or s < best["score"]:
                best = {"score": s, "monitor": monitor, "path": str(p), "step": None}
        return best

    @staticmethod
    def _rate(c: Curves, step: int, total: Optional[int], status: str) -> tuple[Optional[float], Optional[float], Optional[float]]:
        pts = [(r["t"], r["step"]) for r in c.train if r["t"] is not None]
        t0 = _f((c.start or {}).get("t"))
        elapsed = None
        if pts:
            t_end = time.time() if status in ACTIVE else pts[-1][0]
            elapsed = t_end - (t0 if t0 is not None else pts[0][0])
        if len(pts) < 2:
            return None, None, elapsed
        t_last, s_last = pts[-1]
        win = [p for p in pts if t_last - p[0] <= 120.0]
        if len(win) < 2:
            win = pts[-2:]
        dt, ds = win[-1][0] - win[0][0], win[-1][1] - win[0][1]
        rate = ds / dt if dt > 0 and ds > 0 else None
        eta = None
        if rate and total and status in ("training", "staging", "preparing", "starting"):
            eta = max(0.0, (total - step) / rate)
        return rate, eta, elapsed

    # ---------------------------------------------------------------------------------------------- API
    def list_runs(self) -> list[dict[str, Any]]:
        out = []
        for rid, run in self.discover().items():
            try:
                out.append(self.summary(rid, run))
            except Exception as exc:  # noqa: BLE001 - one broken directory must not hide the others
                log.warning("eğitim klasörü okunamadı (%s): %s", run, exc)
        out.sort(key=lambda r: (r["status"] not in ACTIVE, -(r.get("updated") or r.get("created") or 0)))
        return out

    def metrics(self, rid: str, max_points: int = 1500) -> Optional[dict[str, Any]]:
        run = self.path_of(rid)
        if run is None:
            return None
        c = self.curves(run)
        summ = self.summary(rid, run)
        return {"id": rid, "source": c.source, "train": _columns(_downsample(c.train, max_points)),
                "val": _columns(c.val), "lr": {"step": [s for s, _ in _downsample(c.lr, max_points)],
                                               "value": [v for _, v in _downsample(c.lr, max_points)]},
                "run": summ}

    def log_tail(self, rid: str, lines: int = 200) -> Optional[dict[str, Any]]:
        run = self.path_of(rid)
        if run is None:
            return None
        p = run / "train.log"
        text = _tail_text(p)
        rows = text.splitlines()[-max(1, min(int(lines), 2000)):]
        return {"id": rid, "lines": rows, "exists": p.is_file()}

    def active_ui_runs(self) -> list[Path]:
        out = []
        for run in self.discover().values():
            job = read_json(run / "ui_job.json")
            if isinstance(job, dict) and self._alive(run, job):
                out.append(run)
        return out

    def check_name(self, name: Optional[str], preset: str) -> str:
        name = (name or "").strip() or f"{preset}-{time.strftime('%Y%m%d-%H%M%S')}"
        if not NAME_RE.match(name):
            raise ValueError("Ad yalnızca harf, rakam, '.', '_' ve '-' içerebilir (en çok 64 karakter).")
        if (self.root / name).exists():
            raise FileExistsError(f"'{name}' adlı bir eğitim klasörü zaten var.")
        return name

    def check_capacity(self) -> None:
        active = self.active_ui_runs()
        if len(active) >= self.max_active:
            raise RuntimeError(f"Zaten çalışan bir eğitim var ({active[0].name}). Önce onu durdurun.")

    def _launch(self, run: Path, job: dict[str, Any], resume: Optional[str] = None) -> subprocess.Popen:
        env = dict(os.environ)
        paths = [str(REPO_ROOT), str(SURROGATE_DIR), str(REPO_ROOT / "python")]
        env["PYTHONPATH"] = os.pathsep.join(paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        env["PYTHONUNBUFFERED"] = "1"
        threads = int(job.get("threads") or self.threads)
        env["RKA_TRAIN_THREADS"] = str(threads)
        if job.get("device") == "cpu":
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env[k] = str(threads)
        cmd = [sys.executable, "-m", "backend.app.train_worker", str(run)] + (["--resume", resume] if resume else [])
        with open(run / "train.log", "ab") as logf:
            if resume:
                logf.write(f"\n===== devam: {time.strftime('%Y-%m-%d %H:%M:%S')} ({Path(resume).name}) =====\n".encode())
                logf.flush()
            try:
                proc = subprocess.Popen(cmd, cwd=str(run), env=env, stdout=logf, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, start_new_session=True)
            except OSError as exc:
                write_json_atomic(run / "status.json", {"status": "failed", "t": time.time(), "error": str(exc)})
                raise
        self._procs[str(run)] = proc
        job.update(pid=proc.pid, pid_start=_proc_start_time(proc.pid), command=cmd, host=self.host)
        write_json_atomic(run / "ui_job.json", job)
        return proc

    def start(self, *, name: str, preset: str, variant: Optional[str], device: str, shards: Sequence[str],
              config: dict[str, Any], baseline: Optional[dict[str, Any]], staging: Optional[dict[str, Any]],
              autotune: Optional[dict[str, Any]] = None, threads: Optional[int] = None, eval_currents: bool = True,
              eval_max_exc: Optional[int] = 16, time_budget_s: Optional[float] = None,
              copied_from: Optional[str] = None) -> dict[str, Any]:
        """Start ``config`` (validated, data.shards = the paths to train from) as run ``name`` in the model root."""
        if device not in ("cpu", "gpu"):
            raise ValueError("cihaz cpu ya da gpu olmalı")
        self.check_capacity()
        name = self.check_name(name, preset)
        root = self.root
        run = root / name
        cfg = dict(config)
        cfg["exp_name"], cfg["log_dir"] = name, str(root)
        root.mkdir(parents=True, exist_ok=True)
        run.mkdir()
        write_json_atomic(run / "config.json", cfg)
        if autotune is not None:
            write_json_atomic(run / "autotune.json", autotune)
        write_json_atomic(run / "dataset.json", dataset_record(shards))
        job = {"version": 1, "name": name, "preset": preset, "variant": variant, "device": device,
               "shards": list(shards), "staging": (staging or {}).get("files") or [], "eval_currents": bool(eval_currents),
               "eval_max_exc": eval_max_exc, "threads": int(threads or self.threads), "created": time.time(),
               "host": self.host, "pid": None, "pid_start": None, "baseline": baseline, "time_budget_s": time_budget_s,
               "copied_from": copied_from, "resumes": []}
        write_json_atomic(run / "ui_job.json", job)
        proc = self._launch(run, job)
        rid = self._register(run)
        log.info("eğitim başladı: %s (pid %d, %s, %s)", name, proc.pid, preset, device)
        return self.summary(rid, run.resolve(), root)

    def resume(self, rid: str, max_steps: Optional[int] = None) -> dict[str, Any]:
        """Continue a stopped / failed / interrupted UI run from its last.ckpt (same directory, same config)."""
        run = self.path_of(rid)
        if run is None:
            raise KeyError(rid)
        job = read_json(run / "ui_job.json")
        if not isinstance(job, dict) or not (run / "config.json").is_file():
            raise PermissionError("Yalnızca arayüzden başlatılan eğitimler devam ettirilebilir.")
        if self._alive(run, job) if job.get("host") in (None, self.host) else False:
            raise RuntimeError("Bu eğitim zaten çalışıyor.")
        last = run / "last.ckpt"
        if not last.is_file():
            raise FileNotFoundError("last.ckpt yok: bu eğitim baştan başlatılmalı.")
        self.check_capacity()
        if max_steps:
            cfg = read_json(run / "config.json") or {}
            cfg.setdefault("train", {})["max_steps"] = int(max_steps)
            write_json_atomic(run / "config.json", cfg)
        for n in ("stop_request", "status.json"):
            try:
                (run / n).unlink()
            except OSError:
                pass
        job.setdefault("resumes", []).append({"t": time.time(), "max_steps": max_steps})
        self._launch(run, job, resume=str(last))
        return self.summary(rid, run)

    def run_config(self, rid: str) -> Optional[dict[str, Any]]:
        from .train_config import diff
        run = self.path_of(rid)
        if run is None:
            return None
        cfg = read_json(run / "config.json")
        job = read_json(run / "ui_job.json")
        job = job if isinstance(job, dict) else {}
        base = job.get("baseline") if isinstance(job.get("baseline"), dict) else None
        at = read_json(run / "autotune.json")
        return {"id": rid, "config": cfg if isinstance(cfg, dict) else None, "baseline": base,
                "diff": diff(cfg, base) if isinstance(cfg, dict) and base else [], "preset": job.get("preset"),
                "variant": job.get("variant"), "device": job.get("device"), "shards": job.get("shards"),
                "time_budget_s": job.get("time_budget_s"), "autotune": at if isinstance(at, dict) else None}

    def stop(self, rid: str) -> dict[str, Any]:
        run = self.path_of(rid)
        if run is None:
            raise KeyError(rid)
        job = read_json(run / "ui_job.json")
        if not isinstance(job, dict):
            raise PermissionError("Bu eğitim arayüzden başlatılmadı; buradan durdurulamaz.")
        if not self._alive(run, job):
            return self.summary(rid, run)
        status = (read_json(run / "status.json") or {}).get("status")
        try:
            (run / "stop_request").write_text(f"{time.time()}\n")
        except OSError as exc:
            log.warning("durdurma isteği yazılamadı: %s", exc)
        pid, start = int(job["pid"]), job.get("pid_start")
        # in the training loop the worker stops at the next step (checkpoint saved); data preparation and the final
        # evaluation have no loop that reads the request -> SIGTERM at once
        if status != "training":
            _signal(pid, signal.SIGTERM)
        threading.Thread(target=self._escalate, args=(run, pid, start), name="train-stop", daemon=True).start()
        return self.summary(rid, run)

    def _escalate(self, run: Path, pid: int, start: Optional[float]) -> None:
        def wait(seconds: float) -> bool:
            t_end = time.time() + seconds
            while time.time() < t_end:
                proc = self._procs.get(str(run))
                if proc is not None and proc.poll() is not None:
                    return True
                if not pid_alive(pid, start):
                    return True
                time.sleep(0.25)
            return False
        if wait(self.stop_grace_s):
            return
        log.warning("eğitim %s durmadı: SIGTERM", run.name)
        _signal(pid, signal.SIGTERM)
        if wait(min(30.0, self.stop_grace_s)):
            return
        log.warning("eğitim %s durmadı: SIGKILL", run.name)
        _signal(pid, signal.SIGKILL, group=True)
        wait(5.0)

    def shutdown(self, kill: bool = False) -> None:
        """Backend stops: the training processes keep running (own session) unless ``kill``."""
        if not kill:
            return
        for path, proc in list(self._procs.items()):
            if proc.poll() is None:
                _signal(proc.pid, signal.SIGKILL, group=True)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            self._procs.pop(path, None)
