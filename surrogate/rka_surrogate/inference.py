"""Loading trained models, ensemble / MC-dropout prediction with uncertainty (used by evaluate, acquire, export_guess).

model.arch = "abupt" (AbuptOperator, docs/arsiv/SURROGATE_RESEARCH.md 4f) at inference, as in the paper (AB-UPT §3.2,
App. A.4, C.5.3): a fixed, seeded uniform anchor subset (and seeded geometry points / supernodes), ALL N RWGs decoded
as queries in chunks (the model's "full" mode), optionally averaged over several anchor draws (`anchor_draws`): the
complex far field / coefficients are averaged and σ is recomputed from the averaged far field.
"""
from __future__ import annotations

import glob
import hashlib
import logging
import os
import time
from typing import Optional, Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader

from . import model as model_mod
from .config import resolve_derived, to_plain
from .data import RcsDataset, collate, to_device
from .metrics import dbsm
from .train import find_checkpoint, load_checkpoint


def member_dirs(run: str) -> list[str]:
    """A run dir with m0, m1, ... sub-directories is a deep ensemble; otherwise a single member."""
    subs = sorted(d for d in glob.glob(os.path.join(run, "m[0-9]*")) if os.path.isdir(d))
    return subs if subs else [run]


# decoders that evaluate a learned part at EVERY RWG at inference (xattn: local cross-attention per RWG; query: every
# RWG is an AB-UPT query through the trunk) -> the batches must carry the static features of all RWGs (rwg_feat)
FINE_DECODERS = ("xattn", "query")
QUERY_KEYS = ("q_idx", "q_mask", "q_feat", "q_coef_re", "q_coef_im")


# AB-UPT batch keys (contract): anchors, geometry points, supernodes and their radius-graph neighbours (positions into
# the geometry list), each with a validity mask
ABUPT_KEYS = ("a_idx", "a_mask", "geo_idx", "geo_mask", "sn_idx", "sn_mask", "sn_nbr", "sn_nbr_mask")
ABUPT_DATA_DEFAULTS = dict(n_anchor=16384, geo_points=65536, geo_supernodes=16384, geo_radius="auto",
                           geo_max_degree=32, eval_seed=0)


def is_abupt(model_cfg: Optional[dict]) -> bool:
    """model.arch == "abupt" (AbuptOperator); everything else is RcsOperator."""
    return str((model_cfg or {}).get("arch", "rcs") or "rcs") == "abupt"


def is_abupt_model(model) -> bool:
    if type(model).__name__ == "AbuptOperator":
        return True
    return is_abupt(getattr(model, "cfg", None) if isinstance(getattr(model, "cfg", None), dict) else None)


def build_model(model_cfg: dict):
    """rka_surrogate.model.build_model (arch "abupt" -> AbuptOperator, else RcsOperator); the local fallback serves
    a tree in which build_model does not exist yet."""
    fn = getattr(model_mod, "build_model", None)
    if fn is not None:
        return fn(dict(model_cfg))
    cfg = dict(model_cfg)
    if is_abupt(cfg):
        from .abupt import AbuptOperator          # noqa: PLC0415 - optional module
        return AbuptOperator(**cfg)
    cfg.pop("arch", None)
    return model_mod.RcsOperator(**cfg)


def count_parameters(model_cfg: dict) -> int:
    return int(sum(p.numel() for p in build_model(model_cfg).parameters()))


def needs_fine_features(model_cfg: Optional[dict]) -> bool:
    """True if inference batches of this model need rwg_feat of all RWGs (model.decoder xattn or query, arch abupt)."""
    return is_abupt(model_cfg) or str((model_cfg or {}).get("decoder", "interp") or "interp") in FINE_DECODERS


def inference_data_cfg(cfg: dict) -> dict:
    """Plain copy of a run's data config for inference datasets / hand-built batches: fine_features on whenever the
    decoder needs them (even if the stored config predates the rule), training queries off (inference decodes ALL RWGs:
    no q_* keys). arch abupt: data.abupt on (eval-mode items carry seeded anchors / geometry), no FPS anchor
    precompute, the AB-UPT sampling defaults for keys the stored config lacks."""
    d = to_plain(cfg.get("data") or {})
    if needs_fine_features(cfg.get("model")):
        d["fine_features"] = True
    d["query"] = False
    d["n_query"] = 0
    if is_abupt(cfg.get("model")):
        d["abupt"] = True
        d["anchors"] = None
        for k, v in ABUPT_DATA_DEFAULTS.items():
            d.setdefault(k, v)
    return d


# ------------------------------------------------------------------------------------------- AB-UPT sampling
def _data_helpers():
    """(abupt_eval_rngs, abupt_sample) of rka_surrogate.data (the eval-mode dataset's own sampling), or (None, None)
    in a tree whose data package predates them (then the local fallback below is used)."""
    from . import data as data_mod
    return getattr(data_mod, "abupt_eval_rngs", None), getattr(data_mod, "abupt_sample", None)


def _sample_local(feat: np.ndarray, c: dict, seed_parts: list) -> dict:
    """Fallback of data.abupt_sample (same rules: uniform anchors, uniform geometry points, supernodes a uniform subset
    of them, radius graph nearest first with the supernode itself in column 0; radius "auto" = 2.5 sqrt(A / G))."""
    n = int(feat.shape[0])
    ra = np.random.default_rng(seed_parts + [0])
    rg = np.random.default_rng(seed_parts + [1])
    A = min(int(c["n_anchor"]), n)
    a_idx = np.sort(ra.permutation(n)[:A]).astype(np.int64)
    G = min(int(c["geo_points"]), n)
    geo = np.sort(rg.permutation(n)[:G]).astype(np.int64)
    S = min(int(c["geo_supernodes"]), G)
    sn = np.sort(rg.permutation(G)[:S]).astype(np.int64)
    K = max(1, int(c["geo_max_degree"]))
    r = c["geo_radius"]
    if r is None or (isinstance(r, str) and r == "auto"):
        r = 2.5 * float(np.sqrt(float(np.square(feat[:, -1].astype(np.float64)).sum()) / max(G, 1)))
    x = feat[geo, :3].astype(np.float64)
    k = min(K, G)
    d, j = cKDTree(x).query(x[sn], k=k, distance_upper_bound=float(r) * (1.0 + 1e-9))
    d, j = np.asarray(d).reshape(S, k), np.asarray(j, dtype=np.int64).reshape(S, k)
    ok = np.isfinite(d)
    j = np.where(ok, j, 0)
    self_col = (j == sn[:, None]) & ok
    for s_ in np.flatnonzero(~self_col[:, 0]):        # the supernode itself in column 0 (ties at distance 0)
        row = [sn[s_]] + [int(v) for v, m in zip(j[s_], ok[s_]) if m and v != sn[s_]]
        row = row[:k]
        j[s_] = 0
        ok[s_] = False
        j[s_, :len(row)] = row
        ok[s_, :len(row)] = True
    nbr = np.zeros((S, K), np.int64)
    nm = np.zeros((S, K), bool)
    nbr[:, :k], nm[:, :k] = j, ok
    return dict(a_idx=a_idx, geo_idx=geo, sn_idx=sn, sn_nbr=nbr, sn_nbr_mask=nm)


def abupt_item_keys(feat: np.ndarray, data_cfg: dict, design_id="design", freq_idx: int = 0, draw: int = 0) -> dict:
    """AB-UPT inputs of one inference item from its per-RWG features (N, F): the deterministic draw of the eval-mode
    dataset for (data.eval_seed + draw, design id, frequency index) -- data.abupt_eval_rngs + data.abupt_sample when
    the data package has them, else the local fallback. draw > 0 = further independent anchor draws (anchor-draw
    averaging, paper App. A.4 / C.5.3 iv). Returns numpy arrays without batch dimension (contract keys + masks)."""
    feat = np.asarray(feat)
    c = dict(ABUPT_DATA_DEFAULTS)
    c.update({k: v for k, v in (data_cfg or {}).items() if k in ABUPT_DATA_DEFAULTS and v is not None})
    seed = int(c["eval_seed"] or 0) + int(draw)
    rngs_fn, sample_fn = _data_helpers()
    if rngs_fn is not None and sample_fn is not None:
        ra, rg = rngs_fn(seed, str(design_id), int(freq_idx))
        s = sample_fn(feat, ra, rg, n_anchor=int(c["n_anchor"]), n_query=0, geo_points=int(c["geo_points"]),
                      geo_supernodes=int(c["geo_supernodes"]), geo_radius=c["geo_radius"],
                      geo_max_degree=int(c["geo_max_degree"]))
    else:
        key = int(hashlib.sha1(str(design_id).encode(), usedforsecurity=False).hexdigest()[:12], 16)
        s = _sample_local(feat, c, [seed & 0xFFFFFFFFFFFFFFFF, key, int(freq_idx)])
    out = {k: np.asarray(s[k]) for k in ("a_idx", "geo_idx", "sn_idx", "sn_nbr", "sn_nbr_mask")}
    out.update(a_mask=np.ones(out["a_idx"].size, bool), geo_mask=np.ones(out["geo_idx"].size, bool),
               sn_mask=np.ones(out["sn_idx"].size, bool))
    return out


def stack_abupt(samples: Sequence[dict], device=None) -> dict:
    """Pad per-item abupt_item_keys dicts into batch tensors (B, ...) (index 0, mask False on the padding)."""
    out = {}
    B = len(samples)
    for key in ABUPT_KEYS:
        arrs = [s[key] for s in samples]
        shape = tuple(max(a.shape[i] for a in arrs) for i in range(arrs[0].ndim))
        buf = np.zeros((B,) + shape, arrs[0].dtype)
        for b, a in enumerate(arrs):
            buf[(b,) + tuple(slice(0, n) for n in a.shape)] = a
        t = torch.from_numpy(buf)
        out[key] = t.to(device) if device is not None else t
    return out


def attach_abupt_keys(batch: dict, data_cfg: dict, draw: int = 0, design_ids: Optional[Sequence] = None,
                      replace: bool = True) -> dict:
    """A copy of a collated batch with the AB-UPT anchors / geometry of anchor draw `draw` for every item (from
    rwg_feat / rwg_mask); design_ids default to the batch's design indices. replace=False keeps the keys a batch
    already has (the eval-mode dataset's own draw 0)."""
    if not replace and all(k in batch for k in ABUPT_KEYS):
        return batch
    if "rwg_feat" not in batch:
        raise ValueError("model.arch=abupt needs the per-RWG features of all RWGs in the batch (rwg_feat)")
    feat, mask = batch["rwg_feat"], batch["rwg_mask"]
    B = feat.shape[0]
    if design_ids is None:
        des = batch.get("design")
        design_ids = [str(int(des[b])) if des is not None else "design" for b in range(B)]
    fi = batch.get("freq_idx")
    samples = [abupt_item_keys(feat[b, :int(mask[b].sum())].detach().float().cpu().numpy(), data_cfg, design_ids[b],
                               int(fi[b]) if fi is not None else 0, draw) for b in range(B)]
    out = dict(batch)
    out.update(stack_abupt(samples, feat.device))
    return out


def model_forward(model, batch: dict, return_coefficients: bool = True) -> dict:
    """Forward of an inference batch: AbuptOperator in its full mode (all N RWGs decoded as queries), else as is."""
    if is_abupt_model(model):
        return model(batch, mode="full", return_coefficients=return_coefficients)
    return model(batch, return_coefficients=return_coefficients)


def abupt_draw_batches(batch: dict, data_cfg: dict, anchor_draws: int = 1, design_ids: Optional[Sequence] = None):
    """The batches of the anchor draws of an AbuptOperator: draw 0 = the batch's own anchors (the eval-mode dataset's
    seeded draw) or, if it has none, abupt_item_keys draw 0; draws 1.. = the draws of data.eval_seed + 1, + 2, ..."""
    for j in range(max(1, int(anchor_draws))):
        yield attach_abupt_keys(batch, data_cfg, draw=j, design_ids=design_ids, replace=j > 0)


@torch.no_grad()
def forward_far_field(model, batch: dict, data_cfg: Optional[dict] = None, anchor_draws: int = 1,
                      design_ids: Optional[Sequence] = None) -> dict:
    """{F (B,K,2) complex, sigma (B,K,2)} of an inference batch. AbuptOperator with anchor_draws > 1: F averaged over
    the anchor draws (= the far field of the averaged coefficients: F is linear in them), sigma = 4 pi |F_mean|^2;
    also sigma_draws (k,B,K,2) for the spread over the draws."""
    if not is_abupt_model(model):
        o = model(batch, return_coefficients=False)
        return {"F": o["F"], "sigma": o["sigma"]}
    Fs = [model_forward(model, b, return_coefficients=False)["F"]
          for b in abupt_draw_batches(batch, data_cfg or {}, anchor_draws, design_ids)]
    F = torch.stack(Fs).mean(0)
    out = {"F": F, "sigma": 4.0 * np.pi * (F.real ** 2 + F.imag ** 2)}
    if len(Fs) > 1:
        out["sigma_draws"] = torch.stack([4.0 * np.pi * (f.real ** 2 + f.imag ** 2) for f in Fs])
    return out


@torch.no_grad()
def predict_coefficients(model, batch: dict, data_cfg: Optional[dict] = None, anchor_draws: int = 1,
                         chunk_exc: int = 8, design_ids: Optional[Sequence] = None) -> torch.Tensor:
    """(B, K, N) complex64 on the CPU: model.predict_coefficients; AbuptOperator: mean over the anchor draws."""
    if not is_abupt_model(model):
        return model.predict_coefficients(batch, chunk_exc=chunk_exc)
    acc = None
    n = 0
    for b in abupt_draw_batches(batch, data_cfg or {}, anchor_draws, design_ids):
        c = model.predict_coefficients(b, chunk_exc=chunk_exc).cpu().to(torch.complex64)
        acc = c if acc is None else acc + c
        n += 1
    return acc / n


def strip_query_keys(batch: dict) -> dict:
    """The batch without training-query keys: a model without q_idx decodes all RWGs (decoder=query)."""
    return {k: v for k, v in batch.items() if k not in QUERY_KEYS}


def load_model(ckpt_or_run: str, device="cpu") -> tuple[torch.nn.Module, dict]:
    path = find_checkpoint(ckpt_or_run)
    ck = load_checkpoint(path)
    logging.getLogger("rka.audit").info("model_load", extra={"audit": {"object": str(path)}})
    cfg = resolve_derived(ck["hyper_parameters"]["cfg"])
    if needs_fine_features(cfg.get("model")):      # consumers build their datasets from cfg["data"]
        cfg.setdefault("data", {})["fine_features"] = True
    model = build_model(cfg["model"])
    model.load_state_dict({k[len("model."):]: v for k, v in ck["state_dict"].items() if k.startswith("model.")})
    return model.to(device).eval(), cfg


class Ensemble:
    """K models (deep ensemble) and/or MC-dropout draws -> mean prediction + per-(item, excitation) uncertainty."""

    def __init__(self, runs: Sequence[str], device="cpu", mc_samples: int = 0, anchor_draws: int = 1):
        paths = [m for r in runs for m in member_dirs(r)]
        loaded = [load_model(p, device) for p in paths]
        self.models = [m for m, _ in loaded]
        self.cfgs = [c for _, c in loaded]
        self.device, self.mc_samples = device, int(mc_samples)
        self.anchor_draws = max(1, int(anchor_draws))     # AbuptOperator: averaged anchor draws per prediction
        self.cfg = self.cfgs[0]
        self.data_cfgs = [inference_data_cfg(c) for c in self.cfgs]
        if self.mc_samples and self.cfg["model"].get("dropout", 0.0) <= 0.0:
            raise ValueError("mc_samples > 0 needs a model trained with model.dropout > 0")
        if self.mc_samples and not all(hasattr(m, "mc_dropout") for m in self.models):
            raise ValueError("mc_samples > 0: this model has no MC-dropout switch")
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
        seconds (forward wall time)). AbuptOperator members: each member's far field is the mean over
        `anchor_draws` seeded anchor draws (sigma from the mean far field); with more than one draw also
        unc_anchor_db (n,E): std of the co-pol dBsm over the draws (paper App. A.4), averaged over the members."""
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
        draws = [(i, False) for i in range(len(self.models))] if not self.mc_samples else \
            [(i, True) for i in range(len(self.models)) for _ in range(self.mc_samples)]
        out = {k: [] for k in ("db", "F", "unc", "unc_anchor", "theta", "phi", "pol", "mask", "freq_idx", "design")}
        t_fwd = 0.0
        for bi, batch in enumerate(dl):
            batch = to_device(strip_query_keys(batch), self.device)
            pol = batch["exc_pol"].cpu().numpy()
            ids = [ds.designs[int(d)]["id"] for d in batch["design"].cpu().numpy()]   # seeds of the anchor draws
            dbs, Fs, ua = [], [], []
            t0 = time.perf_counter()
            for i, mc in draws:
                m = self.models[i]
                if hasattr(m, "mc_dropout"):
                    m.mc_dropout(mc)
                o = forward_far_field(m, batch, self.data_cfgs[i], self.anchor_draws, ids)
                dbs.append(dbsm(o["sigma"].float().cpu().numpy()))
                Fs.append(o["F"].cpu().numpy())
                if "sigma_draws" in o:
                    d = dbsm(o["sigma_draws"].float().cpu().numpy())         # (k,B,K,2)
                    c = np.take_along_axis(d, pol[None, ..., None].repeat(d.shape[0], 0), axis=-1)[..., 0]
                    ua.append(c.std(0))
            if self.device != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()
            t_fwd += time.perf_counter() - t0
            for i, _ in draws:
                if hasattr(self.models[i], "mc_dropout"):
                    self.models[i].mc_dropout(False)
            db = np.stack(dbs)                                             # (M,B,K,2)
            cop = np.take_along_axis(db, pol[None, ..., None].repeat(db.shape[0], 0), axis=-1)[..., 0]
            out["db"].append(db.mean(0))
            out["F"].append(np.stack(Fs).mean(0))
            out["unc"].append(cop.std(0) if db.shape[0] > 1 else np.zeros(cop.shape[1:]))
            out["unc_anchor"].append(np.mean(ua, axis=0) if ua else np.zeros(cop.shape[1:]))
            for k, key in (("theta", "exc_theta"), ("phi", "exc_phi"), ("pol", "exc_pol"), ("mask", "exc_mask"),
                           ("freq_idx", "freq_idx"), ("design", "design")):
                out[k].append(batch[key].cpu().numpy())
            if progress:
                print(f"\r[predict] {bi + 1}/{len(dl)}", end="", flush=True)
        r = {k: np.concatenate(v, axis=0) for k, v in out.items()}
        r["sigma"] = 10.0 ** (r.pop("db") / 10.0)
        r["unc_db"] = r.pop("unc")
        ua = r.pop("unc_anchor")
        if self.anchor_draws > 1:
            r["unc_anchor_db"] = ua
        r["seconds"] = t_fwd
        return r
