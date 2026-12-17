"""Loading trained models, ensemble / MC-dropout prediction with uncertainty (used by evaluate, acquire, export_guess)."""
from __future__ import annotations

import glob
import os
import time
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import resolve_derived, to_plain
from .data import RcsDataset, collate, to_device
from .metrics import dbsm
from .model import RcsOperator
from .train import find_checkpoint


def member_dirs(run: str) -> list[str]:
    """A run dir with m0, m1, ... sub-directories is a deep ensemble; otherwise a single member."""
    subs = sorted(d for d in glob.glob(os.path.join(run, "m[0-9]*")) if os.path.isdir(d))
    return subs if subs else [run]


# decoders that evaluate a learned part at EVERY RWG at inference (xattn: local cross-attention per RWG; query: every
# RWG is an AB-UPT query through the trunk) -> the batches must carry the static features of all RWGs (rwg_feat)
FINE_DECODERS = ("xattn", "query")
QUERY_KEYS = ("q_idx", "q_mask", "q_feat", "q_coef_re", "q_coef_im")


def needs_fine_features(model_cfg: Optional[dict]) -> bool:
    """True if inference batches of this model need rwg_feat of all RWGs (model.decoder xattn or query)."""
    return str((model_cfg or {}).get("decoder", "interp") or "interp") in FINE_DECODERS


def inference_data_cfg(cfg: dict) -> dict:
    """Plain copy of a run's data config for inference datasets / hand-built batches: fine_features on whenever the
    decoder needs them (even if the stored config predates the rule), training queries off (inference decodes ALL RWGs:
    no q_* keys)."""
    d = to_plain(cfg.get("data") or {})
    if needs_fine_features(cfg.get("model")):
        d["fine_features"] = True
    d["query"] = False
    d["n_query"] = 0
    return d


def strip_query_keys(batch: dict) -> dict:
    """The batch without training-query keys: a model without q_idx decodes all RWGs (decoder=query)."""
    return {k: v for k, v in batch.items() if k not in QUERY_KEYS}


def load_model(ckpt_or_run: str, device="cpu") -> tuple[RcsOperator, dict]:
    path = find_checkpoint(ckpt_or_run)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = resolve_derived(ck["hyper_parameters"]["cfg"])
    if needs_fine_features(cfg.get("model")):      # consumers build their datasets from cfg["data"]
        cfg.setdefault("data", {})["fine_features"] = True
    model = RcsOperator(**cfg["model"])
    model.load_state_dict({k[len("model."):]: v for k, v in ck["state_dict"].items() if k.startswith("model.")})
    return model.to(device).eval(), cfg


class Ensemble:
    """K models (deep ensemble) and/or MC-dropout draws -> mean prediction + per-(item, excitation) uncertainty."""

    def __init__(self, runs: Sequence[str], device="cpu", mc_samples: int = 0):
        paths = [m for r in runs for m in member_dirs(r)]
        loaded = [load_model(p, device) for p in paths]
        self.models = [m for m, _ in loaded]
        self.cfgs = [c for _, c in loaded]
        self.device, self.mc_samples = device, int(mc_samples)
        self.cfg = self.cfgs[0]
        if self.mc_samples and self.cfg["model"].get("dropout", 0.0) <= 0.0:
            raise ValueError("mc_samples > 0 needs a model trained with model.dropout > 0")
        if len(self.models) < 2 and not self.mc_samples:
            self.warn_single = True
        else:
            self.warn_single = False

    @property
    def can_estimate_uncertainty(self) -> bool:
        return len(self.models) > 1 or self.mc_samples > 0

    @torch.no_grad()
    def predict(self, ds: RcsDataset, batch_size: int = 1, progress: bool = False) -> dict:
        """Returns dict(sigma (n,E,2) m^2 [mean in dB], F (n,E,2) complex [mean], unc_db (n,E) [std of co-pol dBsm over
        members/draws, 0 if a single deterministic model], theta, phi, pol (n,E), mask (n,E), freq_idx, design (n,),
        seconds (forward wall time))."""
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
        draws = [(m, False) for m in self.models] if not self.mc_samples else \
            [(m, True) for m in self.models for _ in range(self.mc_samples)]
        out = {k: [] for k in ("db", "F", "unc", "theta", "phi", "pol", "mask", "freq_idx", "design")}
        t_fwd = 0.0
        for bi, batch in enumerate(dl):
            batch = to_device(strip_query_keys(batch), self.device)
            dbs, Fs = [], []
            t0 = time.perf_counter()
            for m, mc in draws:
                m.mc_dropout(mc)
                o = m(batch, return_coefficients=False)
                dbs.append(dbsm(o["sigma"].float().cpu().numpy()))
                Fs.append(o["F"].cpu().numpy())
            if self.device != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()
            t_fwd += time.perf_counter() - t0
            for m, _ in draws:
                m.mc_dropout(False)
            db = np.stack(dbs)                                             # (M,B,K,2)
            pol = batch["exc_pol"].cpu().numpy()
            cop = np.take_along_axis(db, pol[None, ..., None].repeat(db.shape[0], 0), axis=-1)[..., 0]
            out["db"].append(db.mean(0))
            out["F"].append(np.stack(Fs).mean(0))
            out["unc"].append(cop.std(0) if db.shape[0] > 1 else np.zeros(cop.shape[1:]))
            for k, key in (("theta", "exc_theta"), ("phi", "exc_phi"), ("pol", "exc_pol"), ("mask", "exc_mask"),
                           ("freq_idx", "freq_idx"), ("design", "design")):
                out[k].append(batch[key].cpu().numpy())
            if progress:
                print(f"\r[predict] {bi + 1}/{len(dl)}", end="", flush=True)
        r = {k: np.concatenate(v, axis=0) for k, v in out.items()}
        r["sigma"] = 10.0 ** (r.pop("db") / 10.0)
        r["unc_db"] = r.pop("unc")
        r["seconds"] = t_fwd
        return r
