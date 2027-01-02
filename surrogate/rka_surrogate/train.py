"""Training entry point (Lightning).  python -m rka_surrogate.train --config configs/base.yaml --override key=value ...

Adapted from rf_cavity_neural_operator@48c60b6 train.py / src/training/{lightning_module,progress,checkpoint}.py
(config + override handling, ModelCheckpoint naming, ProgressFile callback, best-checkpoint lookup).
"""
from __future__ import annotations

import argparse
import glob
import inspect
import json
import math
import os
import pickle
import platform
import time
from datetime import timedelta
from typing import Optional

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from .config import load_config, parse_overrides, resolve_derived, to_plain
from .data import RcsDataset, collate
from .losses import DEFAULT_LOSS, coef_rel_err, compute_loss
from . import model as model_mod
from .metrics import sigma_metrics
from .model import RcsOperator
from .splits import check_splits


def build_model(model_cfg: dict) -> torch.nn.Module:
    """The network of a model config: rka_surrogate.model.build_model (model.arch rcs -> RcsOperator, abupt ->
    AbuptOperator). Fallback for a model package without build_model: RcsOperator (an abupt config needs it)."""
    fn = getattr(model_mod, "build_model", None)
    if fn is not None:
        return fn(dict(model_cfg))
    c = dict(model_cfg)
    arch = c.pop("arch", "rcs") or "rcs"
    if arch != "rcs":
        raise ValueError(f"model.arch={arch!r} needs rka_surrogate.model.build_model (not in this checkout)")
    return RcsOperator(**c)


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


def run_provenance(seed: int, splits: Optional[list], files: list) -> dict:
    """What a run was made from: code commit, library versions, seed, data files and design ids per split."""
    from .card import file_info, git_info
    out = dict(git_info(), seed=int(seed), versions={"python": platform.python_version(), "torch": torch.__version__,
                                                     "numpy": np.__version__, "lightning": pl.__version__},
               datasets=[file_info(f) for f in files])
    if splits is not None:
        ids: dict[str, list] = {}
        for r in splits:
            ids.setdefault(r["split"], []).append(r["id"])
        out["splits"] = ids
    return out


class RunMeta(pl.Callback):
    """run_meta.json: config, training wall time, label budget (evaluate.py uses it for the speed-up accounting),
    and the provenance of the run (run_provenance)."""

    def __init__(self, path: str, cfg: dict, train_ds, provenance: Optional[dict] = None):
        self.path, self.cfg, self.ds, self.provenance = path, cfg, train_ds, provenance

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
        if self.provenance:
            meta["provenance"] = self.provenance
        with open(self.path, "w") as f:
            json.dump(meta, f, indent=1)


class MetricsLog(pl.Callback):
    """<run dir>/metrics.jsonl: one JSON line per logging interval, appended (a resumed run continues the file).

      {"event": "start", "t", "step", "total_steps", "max_steps", "max_epochs", "monitor", "n_params"}
      {"split": "train", "t", "step", "epoch", "lr", "metrics": {"train/total": .., "train/sigma": .., ...}}
      {"split": "val", "t", "step", "epoch", "metrics": {"val/loss": .., "val/sigma": .., "val/coef_rel": ..}}
      {"event": "end", "t", "step", "status": "finished" | "failed", "best"?: {"path", "score", "monitor"}, "error"?}

    Train rows hold the MEAN of every train/* loss term over the steps since the previous row (smooth curves without a
    per-step GPU sync: the sums stay on the device and are read once per row). A row is written every `every_n` steps,
    but at most every `min_interval_s` seconds. The web UI (backend/app/training.py) reads this file."""

    def __init__(self, path: str, every_n: int = 10, min_interval_s: float = 1.0):
        self.path, self.every_n, self.min_interval_s = path, max(1, int(every_n)), float(min_interval_s)
        self._sum: dict = {}
        self._cnt: dict = {}                       # steps that carried each term (AB-UPT: sigma / F only on ff steps)
        self._n = 0
        self._last_t = 0.0
        self._last_step = -1

    def _append(self, row: dict) -> None:
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps(row, allow_nan=False, default=float) + "\n")
        except (OSError, ValueError, TypeError):
            pass                                   # metrics are a convenience: never stop the training for them

    @staticmethod
    def _finite(d: dict) -> dict:
        out = {}
        for k, v in d.items():
            try:
                x = float(v)
            except (TypeError, ValueError, RuntimeError):
                continue
            if math.isfinite(x):
                out[k] = x
        return out

    @staticmethod
    def _lr(trainer):
        try:
            return float(trainer.optimizers[0].param_groups[0]["lr"])
        except (IndexError, KeyError, AttributeError, TypeError):
            return None

    def on_train_start(self, trainer, pl_module):
        cb = trainer.checkpoint_callback
        try:
            total = int(trainer.estimated_stepping_batches)
        except (TypeError, ValueError, OverflowError):
            total = None
        self._last_t, self._last_step = time.time(), int(trainer.global_step)
        self._append({"event": "start", "t": time.time(), "step": int(trainer.global_step), "total_steps": total,
                      "max_steps": int(trainer.max_steps), "max_epochs": trainer.max_epochs,
                      "monitor": getattr(cb, "monitor", None), "pid": os.getpid(),
                      "n_params": int(sum(p.numel() for p in pl_module.parameters()))})

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        terms = getattr(pl_module, "_last_train_terms", None)
        if terms:
            for k, v in terms.items():
                self._sum[k] = v if k not in self._sum else self._sum[k] + v
                self._cnt[k] = self._cnt.get(k, 0) + 1
            self._n += 1
        step, now = int(trainer.global_step), time.time()
        if step - self._last_step < self.every_n or now - self._last_t < self.min_interval_s or not self._n:
            return
        self._flush(trainer, step, now)

    def _flush(self, trainer, step: int, now: float) -> None:
        m = self._finite({f"train/{k}": v / self._cnt.get(k, self._n) for k, v in self._sum.items()})
        gn = trainer.callback_metrics.get("train/grad_norm")
        if gn is not None:
            m.update(self._finite({"train/grad_norm": gn}))
        self._sum, self._cnt, self._n = {}, {}, 0
        self._last_t, self._last_step = now, step
        self._append({"split": "train", "t": now, "step": step, "epoch": int(trainer.current_epoch), "lr": self._lr(trainer),
                      "metrics": m})

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        m = self._finite({k: v for k, v in trainer.callback_metrics.items() if k.startswith(("val/", "val_raw/"))})
        self._append({"split": "val", "t": time.time(), "step": int(trainer.global_step), "epoch": int(trainer.current_epoch),
                      "metrics": m})

    def on_train_end(self, trainer, pl_module):
        if self._n and int(trainer.global_step) > self._last_step:       # the steps since the last row
            self._flush(trainer, int(trainer.global_step), time.time())
        cb = trainer.checkpoint_callback          # (checkpoint callbacks run last: the best score is final only here)
        best = None
        if cb is not None and getattr(cb, "best_model_score", None) is not None:
            best = {"path": cb.best_model_path, "score": float(cb.best_model_score), "monitor": cb.monitor}
        self._append({"event": "end", "t": time.time(), "step": int(trainer.global_step), "status": "finished", "best": best})

    def on_exception(self, trainer, pl_module, exception):
        self._append({"event": "end", "t": time.time(), "step": int(trainer.global_step), "status": "failed",
                      "error": f"{type(exception).__name__}: {exception}"[:500]})


# ------------------------------------------------------------------------------------------------ schedules / EMA
SCHEDULES = ("cosine", "wsd", "onecycle", "constant")


def lr_factor(step: int, total: int, warmup: int = 0, schedule: str = "cosine", min_ratio: float = 0.01,
              decay_frac: float = 0.2) -> float:
    """Multiplier of the peak learning rate at optimiser step `step` of `total`.

    cosine   : linear warm-up, then cosine from 1 to min_ratio over the remaining steps (the default)
    wsd      : warm-up / stable / decay -- constant 1 until the last decay_frac of the run, then a linear decay to
               min_ratio (a run can be extended from any checkpoint of the stable phase; the decay gives the final gain)
    onecycle : cosine warm-up from min_ratio over `warmup` steps, then cosine to min_ratio (warm-up is smoother)
    constant : warm-up, then 1
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"train.schedule must be one of {SCHEDULES}, got {schedule!r}")
    total, warmup = max(1, int(total)), max(0, int(warmup))
    if step < warmup:
        if schedule == "onecycle":
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 - math.cos(math.pi * (step + 1) / warmup))
        return (step + 1) / warmup
    if schedule == "constant":
        return 1.0
    if schedule == "wsd":
        n_dec = max(1, int(round(decay_frac * total)))
        start = max(warmup, total - n_dec)
        if step < start:
            return 1.0
        p = min(1.0, (step - start + 1) / max(1, total - start))
        return 1.0 - (1.0 - min_ratio) * p
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))


class Ema:
    """Exponential moving average of the parameters (and a copy of the buffers): w_ema <- d w_ema + (1 - d) w, with the
    usual warm-up d_t = min(decay, (1 + t) / (10 + t)) so that the average does not remember the random init."""

    def __init__(self, model: torch.nn.Module, decay: float):
        import copy
        self.decay = float(decay)
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.n = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.n += 1
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.mul_(d).add_(p.detach(), alpha=1.0 - d)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)


# ------------------------------------------------------------------------------------------------ optimisers
class Lion(torch.optim.Optimizer):
    """Lion (Chen et al. 2023, "Symbolic discovery of optimization algorithms"; the AB-UPT optimiser, App. C.3/C.5.1):

        p <- p (1 - lr wd)                               (decoupled weight decay)
        p <- p - lr sign(beta1 m + (1 - beta1) g)
        m <- beta2 m + (1 - beta2) g

    One moment per parameter (AdamW: two). Every update element has magnitude lr: typical learning rates are 3-10x
    smaller and weight decays 3-10x larger than AdamW's (paper: lr 5e-5, wd 0.05)."""

    def __init__(self, params, lr: float = 1e-4, betas=(0.9, 0.99), weight_decay: float = 0.0):
        if lr <= 0.0:
            raise ValueError(f"Lion: lr must be > 0, got {lr}")
        if not all(0.0 <= b < 1.0 for b in betas):
            raise ValueError(f"Lion: betas must be in [0, 1), got {betas}")
        super().__init__(params, dict(lr=lr, betas=tuple(betas), weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if not st:
                    st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                m = st["exp_avg"]
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(m.mul(b1).add_(g, alpha=1.0 - b1).sign_(), alpha=-lr)
                m.mul_(b2).add_(g, alpha=1.0 - b2)
        return loss


OPTIMIZERS = ("adamw", "lion")


def make_optimizer(params, tc: dict) -> torch.optim.Optimizer:
    """train.optimizer: adamw (default) | lion, with train.lr / train.weight_decay (the peak values; the schedule
    scales lr, and with it Lion's decoupled weight decay lr * wd)."""
    name = str(tc.get("optimizer") or "adamw").lower()
    if name == "adamw":
        return torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    if name == "lion":
        return Lion(params, lr=float(tc["lr"]), weight_decay=float(tc["weight_decay"]))
    raise ValueError(f"train.optimizer must be one of {OPTIMIZERS}, got {name!r}")


def _bs(batch) -> int:
    return int(batch["exc_theta"].shape[0])


# ------------------------------------------------------------------------------------------------ module
class RcsLightning(pl.LightningModule):
    arch = "rcs"                         # model.arch (instance value set in __init__)
    ff_every = 0                         # train.ff_every

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = to_plain(cfg)
        self.save_hyperparameters({"cfg": self.cfg})
        self.arch = str(self.cfg["model"].get("arch", "rcs") or "rcs")
        self.model = build_model(self.cfg["model"])
        self._val: list = []
        self._val_raw: list = []
        self._val_loss: list = []        # (val loss of a batch, batch size): val/total at the end of the validation
        tc = self.cfg["train"]
        self.ema_decay = float(tc.get("ema_decay", 0.0) or 0.0)
        self.ema = Ema(self.model, self.ema_decay) if self.ema_decay > 0 else None   # not a submodule (own state handling)
        # train.ff_every (model.arch=abupt): every k-th optimiser step decodes ALL RWGs and adds the far-field terms
        self.ff_every = int(tc.get("ff_every", 0) or 0)
        self.coef_val_ds = None          # set by train_one when train.val_coef (relative RWG-coefficient error on val)

    def forward(self, batch):
        return self.model(batch)

    def _ff_step(self) -> bool:
        """AB-UPT: is this training step a full (all-RWG decoding + far field) step? Steps k-1, 2k-1, ... (the k-th,
        2k-th, ... optimiser step) for train.ff_every = k > 0."""
        k = self.ff_every
        return self.arch == "abupt" and k > 0 and (int(self.global_step) + 1) % k == 0

    def _run(self, model, batch, mode: str):
        """RcsOperator: model(batch). AB-UPT: mode "train" (anchor / query latents only, pointwise current loss, no far
        field) or "full" (all RWGs decoded as queries: far field + coefficients; evaluation and ff_every steps)."""
        return model(batch, mode=mode) if self.arch == "abupt" else model(batch)

    def training_step(self, batch, batch_idx):
        out = self._run(self.model, batch, "full" if self._ff_step() else "train")
        t = compute_loss(out, batch, self.cfg["loss"])
        bs = _bs(batch)
        self._last_train_terms = {k: v.detach() for k, v in t.items()}     # MetricsLog (no device sync here)
        for k, v in t.items():
            self.log(f"train/{k}", v, on_step=True, on_epoch=True, prog_bar=(k == "total"), batch_size=bs)
        with torch.no_grad():            # the current error on the training batch: same metric as val/coef_rel
            r = coef_rel_err(out, batch)
            if r is not None and r.numel():
                self._last_train_terms["coef_rel"] = r.float().mean()
        return t["total"]

    def on_before_optimizer_step(self, optimizer):
        """Log the gradient norm before clipping (how often gradient_clip_val is active = effective step size)."""
        if self.global_step % max(1, int(self.cfg["train"].get("log_every_n_steps", 50))) == 0:
            g = [p.grad.detach().norm() for p in self.parameters() if p.grad is not None]
            if g:
                self.log("train/grad_norm", torch.stack(g).norm(), on_step=True, on_epoch=False)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.ema is not None:
            self.ema.update(self.model)

    def on_fit_start(self):
        if self.ema is not None:
            self.ema.model.to(self.device)

    def _eval_model(self):
        return self.ema.model if self.ema is not None else self.model

    @staticmethod
    def _record(out, batch):
        return dict(pred=out["sigma"].float().cpu().numpy(), label=batch["sigma"].cpu().numpy(),
                    mask=batch["exc_mask"].cpu().numpy(), theta=batch["exc_theta"].cpu().numpy(),
                    phi=batch["exc_phi"].cpu().numpy(), pol=batch["exc_pol"].cpu().numpy(), group=batch["freq_idx"].cpu().numpy())

    def validation_step(self, batch, batch_idx):
        out = self._run(self._eval_model(), batch, "full")
        t = compute_loss(out, batch, self.cfg["loss"])
        bs = _bs(batch)
        self.log("val/loss", t["total"], on_epoch=True, prog_bar=True, batch_size=bs)
        self._val_loss.append((float(t["total"]), bs))
        has_coef = ("coef_re" in batch and batch["coef_re"].shape[1] > 0) or "q_coef_re" in batch or "a_coef_re" in batch
        for k, v in t.items():          # per-term validation losses (the coefficient term only where val has coefficients)
            if k == "total" or (k == "coef" and not has_coef) \
                    or (k == "rank" and not float(self.cfg["loss"].get("rank", 0.0) or 0.0) > 0):
                continue
            self.log(f"val/{k}", v, on_epoch=True, batch_size=bs)
        self._val.append(self._record(out, batch))
        if self.ema is not None and self.cfg["train"].get("ema_val_raw", False):    # also the raw weights (comparison;
            # doubles the validation time)
            self._val_raw.append(self._record(self._run(self.model, batch, "full"), batch))

    def _sigma_metrics(self, recs):
        cat = lambda k: np.concatenate([v[k] for v in recs], axis=0)          # noqa: E731
        if len({v["pred"].shape[1] for v in recs}) != 1:
            return {}
        return sigma_metrics(cat("pred"), cat("label"), cat("mask"), cat("theta"), cat("phi"), cat("pol"), group=cat("group"),
                             thresh_dbsm=self.cfg.get("metrics", {}).get("thresh_dbsm", -80.0),
                             sector_deg=self.cfg["loss"].get("sector_deg", 30.0),
                             nose_theta_deg=self.cfg["loss"].get("nose_theta_deg", 90.0),
                             nose_phi_deg=self.cfg["loss"].get("nose_phi_deg", 180.0))

    @torch.no_grad()
    def coef_metrics(self, model=None) -> dict:
        """Relative L2 error ||I_pred - I|| / ||I|| of the RWG coefficients on the stored-coefficient excitations of
        coef_val_ds (the same excitations every call): mean, median and RMS over (design, frequency, excitation).
        AB-UPT: full decoding of all N RWGs (deterministic anchors / geometry points of the coefficient-validation set)
        against the full labels: the full-N current error, comparable with every other model."""
        ds = self.coef_val_ds
        if ds is None:
            return {}
        model = model if model is not None else self._eval_model()
        ds.rng = np.random.default_rng(0)
        rel = []
        vb = max(1, int((self.cfg.get("data") or {}).get("val_batch_size", 1) or 1))
        for i0 in range(0, len(ds), vb):         # items built in order (same rng draws as one by one), vb per forward
            b = collate([ds[i] for i in range(i0, min(len(ds), i0 + vb))])
            b = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in b.items()}
            if b["coef_re"].shape[1] == 0:
                continue
            r = coef_rel_err(self._run(model, b, "full"), b)
            if r is not None:
                rel.append(r.float().cpu().numpy())
        if not rel:
            return {}
        r = np.concatenate(rel)
        # coef: the loss term (mean squared relative error), on the same scale as train/coef
        return {"coef_rel": float(r.mean()), "coef_rel_median": float(np.median(r)), "coef_rel_rms": float(np.sqrt((r ** 2).mean())),
                "coef": float((r ** 2).mean())}

    def on_validation_epoch_end(self):
        if not self._val:
            return
        m = self._sigma_metrics(self._val)
        for k in ("rms_db", "rms_db_all", "rel_l2", "rel_l2_median", "sector_err_db", "spearman"):
            if k in m and np.isfinite(m[k]):
                self.log(f"val/{k}", float(m[k]), prog_bar=(k == "rms_db"))
        if self._val_raw:
            mr = self._sigma_metrics(self._val_raw)
            for k in ("rms_db", "sector_err_db"):
                if k in mr and np.isfinite(mr[k]):
                    self.log(f"val_raw/{k}", float(mr[k]))
        if self.coef_val_ds is not None and not self.trainer.sanity_checking:
            was = self.model.training
            cm = self.coef_metrics()
            for k, v in cm.items():
                self.log(f"val/{k}", v)
            # val/total: the train/total formula (val/loss has no current term: the val loader carries no coefficients;
            # the optional token-RWG term loss.coef_tok is a training-only auxiliary and not part of it)
            if "coef" in cm and self._val_loss:
                n = sum(b for _, b in self._val_loss)
                vl = sum(x * b for x, b in self._val_loss) / max(n, 1)
                w = float(self.cfg["loss"].get("coef", DEFAULT_LOSS["coef"]))
                self.log("val/total", vl + w * cm["coef"])
            self.model.train(was)
        self._val.clear()
        self._val_raw.clear()
        self._val_loss.clear()

    # EMA: the checkpoint's "model.*" weights are the EMA weights (evaluate / inference / export use them unchanged);
    # the raw weights travel in "raw_model_state" so that --resume continues the optimisation exactly.
    def on_save_checkpoint(self, checkpoint):
        if self.ema is None:
            return
        sd = checkpoint["state_dict"]
        checkpoint["raw_model_state"] = {k: v for k, v in sd.items() if k.startswith("model.")}
        for k, v in self.ema.model.state_dict().items():
            sd[f"model.{k}"] = v.detach().clone()
        checkpoint["ema_n"] = self.ema.n

    def on_load_checkpoint(self, checkpoint):
        raw = checkpoint.get("raw_model_state")
        if raw is None or self.ema is None:
            return
        sd = checkpoint["state_dict"]
        self.ema.model.load_state_dict({k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")})
        self.ema.n = int(checkpoint.get("ema_n", 0))
        sd.update(raw)

    def configure_optimizers(self):
        tc = self.cfg["train"]
        opt = make_optimizer(self.parameters(), tc)
        total = max(1, int(self.trainer.estimated_stepping_batches))
        warm = int(tc.get("warmup_steps", 0))
        kw = dict(schedule=tc.get("schedule", "cosine"), min_ratio=float(tc.get("min_lr_ratio", 0.01)),
                  decay_frac=float(tc.get("decay_frac", 0.2)))
        lr_factor(0, total, warm, **kw)          # validate the options before training starts
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: lr_factor(step, total, warm, **kw))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


# ------------------------------------------------------------------------------------------------ run
def build_datasets(cfg: dict, seed: int = 0):
    dc = to_plain(cfg["data"])
    tc = dict(dc)
    if dc.get("train_freq_indices") is not None:   # hold frequencies out of training (val / test keep data.freq_indices)
        tc["freq_indices"] = list(dc["train_freq_indices"])
    train = RcsDataset(dc["shards"], tc, splits=dc["train_splits"], mode="train", seed=seed)
    val = None
    try:
        vc = dict(dc, label_fraction=1.0, eval_labelled_only=True)
        val = RcsDataset(dc["shards"], vc, splits=dc["val_splits"], mode="eval", with_coefficients=False)
    except ValueError:
        val = None
    return train, val


def build_coef_val_dataset(cfg: dict, n_exc: int):
    """Val designs, first n_exc stored-coefficient excitations per item (fixed rng per call -> same excitations).
    n_query=0: never random query RWGs here (model.decoder=query) -- the items ship the full labels coef_re/coef_im
    (B,Kc,N) and every RWG's features, the model decodes all N RWGs and val/coef_rel is the full-N current error
    (comparable with the interp / xattn runs).
    model.arch=abupt: deterministic items (anchors / geometry points / supernodes seeded by
    (data.eval_seed, design, frequency) instead of the training rng; RcsDataset(deterministic=True), harmless for the
    other architectures) with the FULL coefficient rows coef_re / coef_im
    (B,Kc,N); the model decodes all N RWGs -> the full-N current error."""
    dc = dict(to_plain(cfg["data"]), label_fraction=1.0, n_exc_per_item=int(n_exc), max_coef_exc=int(n_exc),
              mirror_augment=False, n_query=0)
    if dc.get("abupt") or (cfg.get("model") or {}).get("arch") == "abupt":
        dc.update(abupt=True, fine_features=True, query=False, anchors=None)
    kw = {}
    try:                             # RcsDataset(deterministic=...) exists from the AB-UPT data version on
        if "deterministic" in inspect.signature(RcsDataset).parameters:
            kw["deterministic"] = True
    except (TypeError, ValueError):
        pass
    try:
        return RcsDataset(dc["shards"], dc, splits=dc["val_splits"], mode="train", with_coefficients=True, seed=0, **kw)
    except ValueError:
        return None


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
    if tc.get("matmul_precision"):       # "high": TF32 matmuls on Ampere+ for the fp32 parts (default: torch default)
        torch.set_float32_matmul_precision(str(tc["matmul_precision"]))
    nw = int(dc.get("num_workers", 0))
    loader_kw = dict(collate_fn=collate, num_workers=nw, persistent_workers=nw > 0, pin_memory=bool(dc.get("pin_memory", False)))
    if nw > 0 and dc.get("prefetch_factor"):
        loader_kw["prefetch_factor"] = int(dc["prefetch_factor"])
    splits = check_splits(dc["shards"], dc.get("val_fraction") or 0.0)        # stops on a design in two splits
    train_ds, val_ds = build_datasets(cfg, seed)
    if dc.get("group_by_freq"):          # every batch = designs at ONE frequency (ranking loss compares them)
        tl = DataLoader(train_ds, batch_sampler=FreqGroupedBatchSampler([f for _, f in train_ds.items], dc["batch_size"], seed),
                        **loader_kw)
    else:
        tl = DataLoader(train_ds, batch_size=dc["batch_size"], shuffle=True, drop_last=False, **loader_kw)
    # validation only: data.val_batch_size items per forward (eval items are full 362-excitation sweeps; the decode
    # chunks are sized by elements, so this mostly batches the trunk) and data.val_num_workers loader processes (the
    # next items are read while the GPU decodes; eval items draw no random numbers, so the order and values are the
    # same as in the main process)
    vbs = max(1, int(dc.get("val_batch_size", 1) or 1))
    vnw = int(dc["val_num_workers"]) if dc.get("val_num_workers") is not None else min(nw, 2)
    vl = DataLoader(val_ds, batch_size=vbs, shuffle=False, collate_fn=collate, num_workers=vnw,
                    persistent_workers=vnw > 0, pin_memory=loader_kw["pin_memory"]) if val_ds is not None else None
    module = RcsLightning(cfg)
    if tc.get("init_from") and not resume:     # fine-tuning: weights of an earlier run, new optimiser / schedule
        print(f"[train] init_from {warm_start(module, str(tc['init_from']))}", flush=True)
    if tc.get("val_coef") and val_ds is not None:
        module.coef_val_ds = build_coef_val_dataset(cfg, int(tc.get("val_coef_exc", 16)))
    os.makedirs(run_dir, exist_ok=True)
    monitor = None
    if vl is not None:   # train.monitor: val/loss (default) or val/coef_rel (needs train.val_coef: surface-current error)
        monitor = str(tc.get("monitor") or "val/loss")
        if monitor.startswith("val/coef") and module.coef_val_ds is None:
            print(f"[train] monitor {monitor} needs train.val_coef and stored coefficients on val -> val/loss", flush=True)
            monitor = "val/loss"
    tag = "val_loss" if monitor == "val/loss" else (monitor or "").split("/")[-1]
    ckpt = ModelCheckpoint(dirpath=run_dir, filename=f"best-epoch={{epoch:02d}}-{tag}={{{monitor}:.4f}}" if monitor else "last",
                           auto_insert_metric_name=False, save_top_k=1 if monitor else 0, save_last=True, monitor=monitor, mode="min",
                           enable_version_counter=False)
    cbs = [ckpt]        # no version counter: both callbacks write the one last.ckpt (else last-v1.ckpt may be the newer one)
    # train.ckpt_every_min: last.ckpt also every N minutes of training, independent of validation (a slow model with
    # validation every few thousand steps would otherwise lose hours when the runtime dies); 0 = only at validation
    every = float(tc.get("ckpt_every_min", 15) or 0)
    if every > 0:
        cbs.append(ModelCheckpoint(dirpath=run_dir, filename="last", save_top_k=0, save_last=True, enable_version_counter=False,
                                   train_time_interval=timedelta(minutes=every)))
    cbs += [LearningRateMonitor(logging_interval="step"), ProgressFile(os.path.join(run_dir, "progress.json")),
           RunMeta(os.path.join(run_dir, "run_meta.json"), cfg, train_ds,
                   run_provenance(seed, splits, list(train_ds.files))), *extra_callbacks]
    if tc.get("metrics_jsonl", True):     # <run>/metrics.jsonl: loss curves per term for the web UI
        cbs.append(MetricsLog(os.path.join(run_dir, "metrics.jsonl"), every_n=int(tc.get("log_every_n_steps", 10))))
    if monitor and tc.get("patience", 0):
        cbs.append(EarlyStopping(monitor=monitor, patience=int(tc["patience"]), mode="min"))
    logger = TensorBoardLogger(save_dir=os.path.dirname(run_dir.rstrip("/")) or ".", name=os.path.basename(run_dir.rstrip("/")),
                               version="tb")
    trainer_kw = dict(max_epochs=tc["max_epochs"], max_steps=tc["max_steps"], accelerator=tc["accelerator"], devices=1,
                      precision=tc["precision"], gradient_clip_val=tc["gradient_clip_val"], callbacks=cbs, logger=logger,
                      log_every_n_steps=tc["log_every_n_steps"], check_val_every_n_epoch=tc["check_val_every_n_epoch"],
                      enable_progress_bar=bool(tc.get("progress_bar", True)), default_root_dir=run_dir,
                      num_sanity_val_steps=0)
    # train.trainer_kwargs: further pl.Trainer options, e.g. {val_check_interval: 500, check_val_every_n_epoch: null}
    # (validate every 500 optimiser steps across epochs) or {limit_val_batches: 24}
    trainer_kw.update({k: v for k, v in (tc.get("trainer_kwargs") or {}).items() if k not in ("callbacks", "logger")})
    trainer = pl.Trainer(**trainer_kw)
    # weights_only: a checkpoint is data (tensors and plain settings), never code
    trainer.fit(module, tl, vl, ckpt_path=resume, weights_only=True)
    return ckpt.best_model_path or ckpt.last_model_path


def warm_start(module, path: str) -> str:
    """train.init_from: load the model weights of a checkpoint (a .ckpt or a run directory: its best checkpoint) into
    module.model and its EMA copy. With EMA the checkpoint's "model.*" weights are the EMA weights (the validated
    ones). Optimiser, learning-rate schedule, step counter and EMA count start fresh (unlike --resume), so a run can
    be fine-tuned with other settings (e.g. train.ff_every, a lower peak lr). Same architecture required (strict)."""
    ck_path = find_checkpoint(path)
    ck = load_checkpoint(ck_path)
    sd = {k[len("model."):]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}
    module.model.load_state_dict(sd)
    if getattr(module, "ema", None) is not None:
        module.ema.model.load_state_dict(sd)
    return ck_path


def load_checkpoint(path: str) -> dict:
    """The content of a checkpoint file. Only tensors and plain values are read (torch weights_only): a file that holds
    other Python objects is refused and nothing in it is run."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError(f"kontrol noktası reddedildi / checkpoint refused: {path} is not a plain checkpoint "
                         "(only weights and settings are loaded)") from exc


def find_checkpoint(path: str) -> str:
    """A .ckpt file, or a run directory: best-*.ckpt (lowest val_loss in the name) else last.ckpt."""
    if os.path.isfile(path):
        return path
    cands = glob.glob(os.path.join(path, "best-*.ckpt"))
    if cands:
        return min(cands, key=lambda p: float(p.rsplit("=", 1)[1][:-5]))     # best-epoch=NN-<metric>=<score>.ckpt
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
