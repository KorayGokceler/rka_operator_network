"""One training run of the web UI: ``python -m backend.app.train_worker <run dir> [--resume <ckpt>]``.

Phases (written to <run>/status.json, read by backend/app/training.py):
  staging     copy shards from Google Drive to the local disk (only missing / changed files)
  preparing   per-design features (feature cache), model
  training    rka_surrogate.train.train_one (metrics.jsonl, progress.json, checkpoints)
  evaluating  best checkpoint on val / test / ood: sigma dB errors + surface-current relative L2 -> eval.json
  finished | stopped | failed
A stop request (<run>/stop_request) ends the training loop at the next step with a last.ckpt; SIGTERM does the same
inside the loop (Lightning) and aborts staging / preparation / evaluation at once.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

STATE: dict[str, Any] = {"phase": "starting", "stop": False}


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, path)


class Status:
    def __init__(self, run: Path):
        self.path = run / "status.json"
        self.state: dict[str, Any] = {}

    def set(self, status: str, **kw: Any) -> None:
        STATE["phase"] = status
        self.state = {k: v for k, v in self.state.items() if k in ("device", "precision", "resumed_from", "started")}
        self.state.update(status=status, t=time.time(), pid=os.getpid(), **kw)
        _write_json(self.path, self.state)
        print(f"[worker] {status} {json.dumps(kw, default=str)[:300] if kw else ''}", flush=True)


def _on_sigterm(signum: int, frame: Any) -> None:
    STATE["stop"] = True
    if STATE["phase"] != "training":          # no loop that checks the flag: abort now
        raise SystemExit(143)


def stage(job: dict[str, Any], status: Status) -> None:
    """Local copies of the shards that are on a network drive; every file is checked before the training reads it."""
    from backend.app.h5safe import check_untrusted_h5
    copy_shards(job, status)
    for f in job.get("staging") or []:
        check_untrusted_h5(f["dst"])


def copy_shards(job: dict[str, Any], status: Status) -> None:
    from backend.app.autotune import _up_to_date, copy_with_progress
    files = [f for f in job.get("staging") or [] if f.get("staged")]
    if not files:
        return
    todo = []
    for f in files:
        src, dst = Path(f["src"]), Path(f["dst"])
        st = src.stat()
        if not _up_to_date(st, dst):
            todo.append((src, dst, st.st_size))
    total = sum(s for _, _, s in todo)
    if not todo:
        status.set("staging", copied_bytes=0, total_bytes=0, files_done=len(files), files_total=len(files),
                   message="Yerel kopyalar güncel")
        return
    import shutil
    free = shutil.disk_usage(Path(todo[0][1]).parent if Path(todo[0][1]).parent.exists() else "/").free
    if free < total + 2 ** 30:
        raise RuntimeError(f"Yerel diskte yer yok: {total / 2**30:.1f} GiB gerekli, {free / 2**30:.1f} GiB boş")
    done = 0
    last = [0.0]
    for i, (src, dst, size) in enumerate(todo):
        def cb(n: int, base: int = done, i: int = i) -> None:
            if time.time() - last[0] > 1.0:
                last[0] = time.time()
                status.set("staging", copied_bytes=base + n, total_bytes=total, files_done=i, files_total=len(todo),
                           file=src.name)
        copy_with_progress(src, dst, cb)
        done += size
    status.set("staging", copied_bytes=total, total_bytes=total, files_done=len(todo), files_total=len(todo))


def resolve_device(cfg: dict[str, Any], job: dict[str, Any], status: Status) -> str:
    import torch

    from .autotune import torch_bf16
    want = job.get("device", "cpu")
    tc = cfg["train"]
    dc = cfg["data"]
    if want == "gpu" and not torch.cuda.is_available():
        print("[worker] GPU istendi ama CUDA yok: CPU ile devam", flush=True)
        want = "cpu"
    if want == "gpu":
        tc["accelerator"] = "gpu"
        if tc.get("precision") in (None, "auto"):
            tc["precision"] = "bf16-mixed" if torch_bf16(torch) else "16-mixed"
        elif tc["precision"] == "bf16-mixed" and not torch_bf16(torch):
            print("[worker] bu GPU bf16 desteklemiyor: 16-mixed", flush=True)
            tc["precision"] = "16-mixed"
    else:
        tc["accelerator"] = "cpu"
        if tc.get("precision") in (None, "auto", "16-mixed", "bf16-mixed"):
            tc["precision"] = "32-true"
        dc["pin_memory"] = False
        threads = int(job.get("threads") or os.environ.get("RKA_TRAIN_THREADS") or 0) or (os.cpu_count() or 1)
        torch.set_num_threads(max(1, threads))
    status.state.update(device=want, precision=tc["precision"])
    return want


class UiControl:
    """Lightning callback: stop request -> trainer.should_stop (+ last.ckpt); phase -> status.json."""

    def __new__(cls, *a: Any, **kw: Any) -> Any:
        import pytorch_lightning as pl

        class _Cb(pl.Callback):
            def __init__(self, run: Path, status: Status):
                self.run, self.status, self._t = run, status, 0.0
                self.stopping = False

            def _requested(self) -> bool:
                if STATE["stop"]:
                    return True
                if time.time() - self._t >= 1.0:
                    self._t = time.time()
                    return (self.run / "stop_request").exists()
                return False

            def on_train_start(self, trainer, pl_module):
                self.status.set("training", started=time.time())

            def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                if not self.stopping and self._requested():
                    self.stopping = True
                    trainer.should_stop = True
                    print(f"[worker] durdurma isteği: adım {trainer.global_step}", flush=True)

            def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
                if not self.stopping and self._requested():
                    self.stopping = True
                    trainer.should_stop = True

            def _save_last(self, trainer):
                try:
                    trainer.save_checkpoint(str(self.run / "last.ckpt"))
                    print(f"[worker] last.ckpt yazıldı (adım {trainer.global_step})", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"[worker] last.ckpt yazılamadı: {exc}", flush=True)

            def on_train_end(self, trainer, pl_module):
                if self.stopping or STATE["stop"]:
                    self._save_last(trainer)

            def on_exception(self, trainer, pl_module, exception):
                if STATE["stop"] or self.stopping:
                    self._save_last(trainer)

        return _Cb(*a, **kw)


def evaluate(run: Path, cfg: dict[str, Any], job: dict[str, Any], device: str, status: Status) -> None:
    """sigma metrics (rka_surrogate.sweep.evaluate_run) + surface-current errors per split -> eval.json."""
    from rka_surrogate.current_metrics import CURRENT_KEYS, evaluate_run_currents
    from rka_surrogate.sweep import evaluate_run
    from rka_surrogate.train import find_checkpoint
    dev = "cuda" if device == "gpu" else "cpu"
    shards = cfg["data"]["shards"]
    lc = cfg["loss"]
    nose = (float(lc.get("nose_theta_deg", 90.0)), float(lc.get("nose_phi_deg", 180.0)))
    thresh = float((cfg.get("metrics") or {}).get("thresh_dbsm", -80.0))
    max_exc = job.get("eval_max_exc")
    max_exc = None if max_exc in (None, 0) or device == "gpu" and job.get("eval_all_on_gpu", True) else int(max_exc)
    out: dict[str, Any] = {"checkpoint": find_checkpoint(str(run)), "splits": {}, "started": time.time(),
                           "max_exc_per_item": max_exc}
    splits = [s for s in (job.get("eval_splits") or ["val", "test", "ood"])]
    for i, sp in enumerate(splits):
        status.set("evaluating", split=sp, split_index=i, n_splits=len(splits))
        r = evaluate_run(str(run), shards, [sp], dev, thresh, nose, currents=False)
        if sp not in r:
            continue
        row = dict(r[sp])
        c = evaluate_run_currents(str(run), shards, [sp], dev, max_exc).get(sp)
        if c:
            row.update({k: c[k] for k in CURRENT_KEYS}, coef_rel_l2_per_frequency=c["per_frequency"], n_exc=c["n_exc"])
        out["splits"][sp] = row
        out["seconds"] = time.time() - out["started"]
        _write_json(run / "eval.json", out)
    out["seconds"] = time.time() - out["started"]
    out["finished"] = True
    _write_json(run / "eval.json", out)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args(argv)
    run = Path(a.run_dir).resolve()
    status = Status(run)
    signal.signal(signal.SIGTERM, _on_sigterm)
    job = json.loads((run / "ui_job.json").read_text(encoding="utf-8"))
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if a.resume:
        status.state["resumed_from"] = a.resume
    device = "cpu"
    try:
        stage(job, status)
        status.set("preparing")
        import torch  # noqa: F401
        from rka_surrogate.train import train_one
        device = resolve_device(cfg, job, status)
        _write_json(run / "config.json", cfg)           # the exact final config (precision / accelerator resolved)
        status.set("preparing", message="Öznitelikler hazırlanıyor")
        cb = UiControl(run, status)
        train_one(cfg, int(cfg.get("seed", 0)), str(run), resume=a.resume, extra_callbacks=[cb])
        if STATE["stop"] or cb.stopping or (run / "stop_request").exists():
            status.set("stopped")
            return 0
        if job.get("eval_currents", True):
            try:
                evaluate(run, cfg, job, device, status)
            except Exception as exc:  # noqa: BLE001 - the trained model is fine; only the report is missing
                traceback.print_exc()
                prev = {}
                try:
                    prev = json.loads((run / "eval.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
                _write_json(run / "eval.json", dict(prev, error=f"{type(exc).__name__}: {exc}"[:500]))
        status.set("finished")
        return 0
    except BaseException as exc:  # noqa: BLE001 - SystemExit from SIGTERM / Lightning included
        if STATE["stop"] or (run / "stop_request").exists():
            status.set("stopped")
            return 0
        traceback.print_exc()
        status.set("failed", error=f"{type(exc).__name__}: {exc}"[:800])
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
