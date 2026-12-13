"""Training entry point (Lightning).  python -m rka_surrogate.train --config configs/base.yaml --override key=value ...

Adapted from rf_cavity_neural_operator@48c60b6 train.py / src/training/{lightning_module,progress,checkpoint}.py
(config + override handling, ModelCheckpoint naming, ProgressFile callback, best-checkpoint lookup).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from .config import ConfigDict, load_config, parse_overrides, resolve_derived, to_plain
from .data import RcsDataset, collate
from .losses import compute_loss
from .metrics import sigma_metrics
from .model import RcsOperator


# ------------------------------------------------------------------------------------------------ callbacks
class ProgressFile(pl.Callback):
    """<run dir>/progress.json: always-current summary (status, epoch, step, history of epoch metrics, best checkpoint).
    Adapted from rf_cavity_neural_operator@48c60b6 src/training/progress.py (reduced)."""

    def __init__(self, path: str, every_s: float = 5.0):
        self.path, self.every_s, self._last = path, every_s, 0.0
        self.state = {"status": "starting", "history": []}

    def _write(self, **upd):
        self.state.update(upd, updated=time.time(), pid=os.getpid())
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = f"{self.path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f)
        os.replace(tmp, self.path)

    @staticmethod
    def _scalars(metrics):
        out = {}
        for k, v in metrics.items():
            try:
                x = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(x):
                out[k] = x
        return out

    def on_train_start(self, trainer, pl_module):
        self._write(status="running", started=time.time(), max_epochs=trainer.max_epochs,
                    n_params=int(sum(p.numel() for p in pl_module.parameters())))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if time.time() - self._last >= self.every_s:
            self._last = time.time()
            self._write(epoch=trainer.current_epoch, step=trainer.global_step, batch=batch_idx + 1)

    def on_train_epoch_end(self, trainer, pl_module):
        entry = {"epoch": trainer.current_epoch, "step": trainer.global_step, **self._scalars(trainer.callback_metrics)}
        self.state["history"] = [h for h in self.state["history"] if h["epoch"] != entry["epoch"]] + [entry]
        cb = trainer.checkpoint_callback
        self._write(epoch=trainer.current_epoch + 1, step=trainer.global_step,
                    best={"path": getattr(cb, "best_model_path", ""), "score": None if cb is None or cb.best_model_score is None
                          else float(cb.best_model_score)})

    def on_train_end(self, trainer, pl_module):
        self._write(status="finished")

    def on_exception(self, trainer, pl_module, exception):
        self._write(status="failed", error=f"{type(exception).__name__}: {exception}"[:500])


class RunMeta(pl.Callback):
    """run_meta.json: config, training wall time, label budget (evaluate.py uses it for the speed-up accounting)."""

    def __init__(self, path: str, cfg: dict, train_ds):
        self.path, self.cfg, self.ds = path, cfg, train_ds

    def on_train_start(self, trainer, pl_module):
        self.t0 = time.time()
        self.prev = 0.0                       # resumed run: add the time spent before the interruption
        if getattr(trainer, "ckpt_path", None) and os.path.isfile(self.path):
            try:
                self.prev = float(json.load(open(self.path)).get("train_seconds", 0.0))
            except (ValueError, OSError):
                self.prev = 0.0

    def on_train_epoch_end(self, trainer, pl_module):   # keep a running total (an interrupted run keeps its time)
        self._write(trainer, pl_module)

    def on_train_end(self, trainer, pl_module):
        self._write(trainer, pl_module)

    def _write(self, trainer, pl_module):
        spent, full = self.ds.label_cost()
        meta = dict(config=self.cfg, train_seconds=self.prev + time.time() - self.t0, steps=int(trainer.global_step),
                    label_fraction=float(self.cfg["data"].get("label_fraction", 1.0)), label_seconds_spent=spent,
                    label_seconds_full=full, n_designs=len(self.ds.designs), n_items=len(self.ds),
                    n_params=int(sum(p.numel() for p in pl_module.parameters())))
        with open(self.path, "w") as f:
            json.dump(meta, f, indent=1)


# ------------------------------------------------------------------------------------------------ module
class RcsLightning(pl.LightningModule):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = to_plain(cfg)
        self.save_hyperparameters({"cfg": self.cfg})
        self.model = RcsOperator(**self.cfg["model"])
        self._val: list = []

    def forward(self, batch):
        return self.model(batch)

    def training_step(self, batch, batch_idx):
        t = compute_loss(self.model(batch), batch, self.cfg["loss"])
        bs = batch["tok_feat"].shape[0]
        for k, v in t.items():
            self.log(f"train/{k}", v, on_step=True, on_epoch=True, prog_bar=(k == "total"), batch_size=bs)
        return t["total"]

    def validation_step(self, batch, batch_idx):
        out = self.model(batch)
        t = compute_loss(out, batch, self.cfg["loss"])
        self.log("val/loss", t["total"], on_epoch=True, prog_bar=True, batch_size=batch["tok_feat"].shape[0])
        self._val.append(dict(pred=out["sigma"].float().cpu().numpy(), label=batch["sigma"].cpu().numpy(),
                              mask=batch["exc_mask"].cpu().numpy(), theta=batch["exc_theta"].cpu().numpy(),
                              phi=batch["exc_phi"].cpu().numpy(), pol=batch["exc_pol"].cpu().numpy(),
                              group=batch["freq_idx"].cpu().numpy()))

    def on_validation_epoch_end(self):
        if not self._val:
            return
        cat = lambda k: np.concatenate([v[k] for v in self._val], axis=0)          # noqa: E731
        sizes = {v["pred"].shape[1] for v in self._val}
        if len(sizes) == 1:
            m = sigma_metrics(cat("pred"), cat("label"), cat("mask"), cat("theta"), cat("phi"), cat("pol"), group=cat("group"),
                              thresh_dbsm=self.cfg.get("metrics", {}).get("thresh_dbsm", -80.0),
                              sector_deg=self.cfg["loss"].get("sector_deg", 30.0),
                              nose_theta_deg=self.cfg["loss"].get("nose_theta_deg", 90.0),
                              nose_phi_deg=self.cfg["loss"].get("nose_phi_deg", 180.0))
            for k in ("rms_db", "rms_db_all", "sector_err_db", "spearman"):
                if np.isfinite(m[k]):
                    self.log(f"val/{k}", float(m[k]), prog_bar=(k == "rms_db"))
        self._val.clear()

    def configure_optimizers(self):
        tc = self.cfg["train"]
        opt = torch.optim.AdamW(self.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
        total = max(1, int(self.trainer.estimated_stepping_batches))
        warm = int(tc.get("warmup_steps", 0))

        def lam(step):
            if step < warm:
                return (step + 1) / max(1, warm)
            p = (step - warm) / max(1, total - warm)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, p))) * 0.99 + 0.01

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


# ------------------------------------------------------------------------------------------------ run
def build_datasets(cfg: dict, seed: int = 0):
    dc = to_plain(cfg["data"])
    train = RcsDataset(dc["shards"], dc, splits=dc["train_splits"], mode="train", seed=seed)
    val = None
    try:
        vc = dict(dc, label_fraction=1.0)
        val = RcsDataset(dc["shards"], vc, splits=dc["val_splits"], mode="eval", with_coefficients=False)
    except ValueError:
        val = None
    return train, val


class FreqGroupedBatchSampler(torch.utils.data.Sampler):
    """Batches of item indices that share the frequency index (shuffled within and across frequencies every epoch)."""

    def __init__(self, freq_of_item, batch_size: int, seed: int = 0):
        self.f = np.asarray(freq_of_item)
        self.bs = max(1, int(batch_size))
        self.seed, self.epoch = seed, 0

    def _batches(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        out = []
        for f in np.unique(self.f):
            ids = rng.permutation(np.flatnonzero(self.f == f))
            out += [ids[i:i + self.bs].tolist() for i in range(0, ids.size, self.bs)]
        return [out[i] for i in rng.permutation(len(out))]

    def __iter__(self):
        b = self._batches()
        self.epoch += 1
        return iter(b)

    def __len__(self):
        return sum(-(-int((self.f == f).sum()) // self.bs) for f in np.unique(self.f))


def train_one(cfg: dict, seed: int, run_dir: str, resume=None, extra_callbacks=()) -> str:
    cfg = resolve_derived(to_plain(cfg))
    pl.seed_everything(seed, workers=True)
    tc, dc = cfg["train"], cfg["data"]
    train_ds, val_ds = build_datasets(cfg, seed)
    if dc.get("group_by_freq"):          # every batch = designs at ONE frequency (ranking loss compares them)
        tl = DataLoader(train_ds, batch_sampler=FreqGroupedBatchSampler([f for _, f in train_ds.items], dc["batch_size"], seed),
                        collate_fn=collate, num_workers=dc["num_workers"], persistent_workers=dc["num_workers"] > 0)
    else:
        tl = DataLoader(train_ds, batch_size=dc["batch_size"], shuffle=True, collate_fn=collate, num_workers=dc["num_workers"],
                        drop_last=False, persistent_workers=dc["num_workers"] > 0)
    vl = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate, num_workers=0) if val_ds is not None else None
    module = RcsLightning(cfg)
    if tc.get("init_from") and not resume:
        init_weights(module.model, tc["init_from"])
    os.makedirs(run_dir, exist_ok=True)
    monitor = "val/loss" if vl is not None else None
    ckpt = ModelCheckpoint(dirpath=run_dir, filename="best-epoch={epoch:02d}-val_loss={val/loss:.4f}" if monitor else "last",
                           auto_insert_metric_name=False, save_top_k=1 if monitor else 0, save_last=True, monitor=monitor, mode="min")
    cbs = [ckpt, LearningRateMonitor(logging_interval="step"), ProgressFile(os.path.join(run_dir, "progress.json")),
           RunMeta(os.path.join(run_dir, "run_meta.json"), cfg, train_ds), *extra_callbacks]
    if monitor and tc.get("patience", 0):
        cbs.append(EarlyStopping(monitor=monitor, patience=int(tc["patience"]), mode="min"))
    logger = TensorBoardLogger(save_dir=os.path.dirname(run_dir.rstrip("/")) or ".", name=os.path.basename(run_dir.rstrip("/")),
                               version="tb")
    trainer = pl.Trainer(max_epochs=tc["max_epochs"], max_steps=tc["max_steps"], accelerator=tc["accelerator"], devices=1,
                         precision=tc["precision"], gradient_clip_val=tc["gradient_clip_val"], callbacks=cbs, logger=logger,
                         log_every_n_steps=tc["log_every_n_steps"], check_val_every_n_epoch=tc["check_val_every_n_epoch"],
                         enable_progress_bar=bool(tc.get("progress_bar", True)), default_root_dir=run_dir,
                         num_sanity_val_steps=0)
    trainer.fit(module, tl, vl, ckpt_path=resume)
    return ckpt.best_model_path or ckpt.last_model_path


def init_weights(model: RcsOperator, path: str) -> tuple[list, list]:
    """Load the model weights of a checkpoint / run dir into `model` (non-strict: modules the checkpoint lacks, e.g. the
    context path, keep their initialisation). Shapes must match. Returns (missing, unexpected) parameter names."""
    ck = torch.load(find_checkpoint(path), map_location="cpu", weights_only=False)
    sd = {k[len("model."):]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[train] init_from {path}: {len(sd) - len(unexpected)} tensors loaded, {len(missing)} new "
          f"({sorted({m.split('.')[0] for m in missing})}), {len(unexpected)} unused", flush=True)
    return list(missing), list(unexpected)


def find_checkpoint(path: str) -> str:
    """A .ckpt file, or a run directory: best-*.ckpt (lowest val_loss in the name) else last.ckpt."""
    if os.path.isfile(path):
        return path
    cands = glob.glob(os.path.join(path, "best-*.ckpt"))
    if cands:
        return min(cands, key=lambda p: float(p.rsplit("val_loss=", 1)[1][:-5]))
    last = os.path.join(path, "last.ckpt")
    if os.path.isfile(last):
        return last
    raise FileNotFoundError(f"no checkpoint under {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the RCS neural operator.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--override", nargs="*", default=[], help="key=value (e.g. model.dim=64 train.max_steps=300)")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, parse_overrides(args.override))
    k = int(cfg["train"].get("ensemble", 1))
    base = os.path.join(cfg["log_dir"], cfg["exp_name"])
    for m in range(k):
        run = base if k == 1 else os.path.join(base, f"m{m}")
        print(f"[train] member {m + 1}/{k} -> {run}", flush=True)
        path = train_one(cfg, int(cfg["seed"]) + m, run, resume=args.resume if k == 1 else None)
        print(f"[train] checkpoint: {path}", flush=True)


if __name__ == "__main__":
    main()
