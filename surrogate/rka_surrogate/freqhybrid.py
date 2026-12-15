"""Frequency axis of the hybrid MLFMA + model workflow (docs/research/freq-hybrid.md).

A design is solved by MLFMA at SOME frequencies; the remaining frequencies come from
  * interpolation in frequency of the phase-extracted RWG envelope  I~_n(f) = I_n(f) exp(+j k khat . c_n)
    (physics.py: the incident phase is removed, so I~ varies on the geometry scale; it is NOT frequency independent:
    every scattered wave keeps a residual phase k * (path difference)), followed by the exact far field (farfield.py);
  * the model alone;
  * the model corrected by the solved frequencies ("residual base"): I~(f) = I~_model(f) + interp_f'(I~_true - I~_model)
    over the solved frequencies f' (the model supplies the frequency trend, the solutions remove its design-specific
    bias), or the same in sigma dB on every excitation.
Interpolation weights are linear in frequency (between the two bracketing solved frequencies; linear extrapolation from
the two nearest outside, `mode="nearest"` copies the nearest one).

CLI (python -m rka_surrogate.freqhybrid <cmd> ...):
  model-eval  per-frequency surface-current error (relative L2 of the RWG coefficients, mean / median over the stored-
              coefficient excitations) and sigma RMS dB of trained runs on ALL frequencies of the shards (the sweep's own evaluation
              restricts the frequencies to data.freq_indices)
  study       interpolation / model / model-corrected variants at a target frequency on a split -> json + table
  cost        MLFMA cost per frequency of the large profile (measured 10 / 15 GHz runs) and the saving of solve plans
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Optional, Sequence

import h5py
import numpy as np
import torch

from .constants import wavenumber
from .farfield import far_field
from .metrics import dbsm, sigma_metrics
from .rwg import RWG_KEYS, rwg_quadrature

# ------------------------------------------------------------------------------------------------ envelope numerics


def incidence_khat(theta_deg, phi_deg) -> np.ndarray:
    """Propagation direction khat_i = -rhat(theta, phi) of a wave coming FROM (theta, phi), (..., 3)."""
    th, ph = np.deg2rad(np.asarray(theta_deg, dtype=np.float64)), np.deg2rad(np.asarray(phi_deg, dtype=np.float64))
    return -np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=-1)


def envelope(coef: np.ndarray, k: float, khat: np.ndarray, mid: np.ndarray) -> np.ndarray:
    """Phase-extracted envelope I~ = I exp(+j k khat . c): coef (..., E, N) complex, khat (E, 3), mid (N, 3) [m]."""
    return coef * np.exp(1j * k * (khat @ mid.T))


def with_phase(env: np.ndarray, k: float, khat: np.ndarray, mid: np.ndarray) -> np.ndarray:
    """Inverse of `envelope`: I = I~ exp(-j k khat . c)."""
    return env * np.exp(-1j * k * (khat @ mid.T))


def interp_weights(freqs_known: Sequence[float], f: float, mode: str = "linear") -> list[tuple[int, float]]:
    """[(index into freqs_known, weight)] of the frequency interpolation at f. linear: the two bracketing frequencies
    (linear extrapolation from the two nearest outside the range); nearest: weight 1 on the nearest frequency."""
    fk = np.asarray(freqs_known, dtype=np.float64)
    if fk.size == 0:
        raise ValueError("no known frequency")
    if mode == "nearest" or fk.size == 1:
        return [(int(np.argmin(np.abs(fk - f))), 1.0)]
    if mode != "linear":
        raise ValueError(f"unknown interpolation mode {mode!r}")
    order = np.argsort(fk)
    fs = fk[order]
    j = int(np.clip(np.searchsorted(fs, f), 1, fs.size - 1))     # bracket [j-1, j] (or the end pair: extrapolation)
    a, b = fs[j - 1], fs[j]
    t = (f - a) / (b - a)
    return [(int(order[j - 1]), float(1.0 - t)), (int(order[j]), float(t))]


def interp_complex(values: Sequence[np.ndarray], freqs_known: Sequence[float], f: float, mode: str = "linear",
                   polar: bool = False) -> np.ndarray:
    """Interpolate complex arrays given at freqs_known to f. polar=True interpolates log|.| and the phase (the phase
    difference to the first array wrapped to (-pi, pi]) instead of the complex value: a rotating phasor keeps its
    magnitude (linear interpolation of two phasors that differ by a rotation of phi shrinks it by cos(phi/2))."""
    w = interp_weights(freqs_known, f, mode)
    if not polar or len(w) == 1:
        return sum(wi * values[i] for i, wi in w)
    ref = values[w[0][0]]
    tiny = 1e-30
    logm = sum(wi * np.log(np.abs(values[i]) + tiny) for i, wi in w)
    dph = sum(wi * np.angle(values[i] * np.conj(ref)) for i, wi in w)   # phase relative to ref, wrapped per array
    return np.exp(logm) * np.exp(1j * (np.angle(ref) + dph))


def interp_db(values_db: Sequence[np.ndarray], freqs_known: Sequence[float], f: float, mode: str = "linear"):
    """Linear interpolation of real arrays (e.g. sigma in dBsm) in frequency."""
    return sum(wi * values_db[i] for i, wi in interp_weights(freqs_known, f, mode))


def model_corrected(true_known: Sequence[np.ndarray], model_known: Sequence[np.ndarray], model_target: np.ndarray,
                    freqs_known: Sequence[float], f: float, mode: str = "linear", polar: bool = False) -> np.ndarray:
    """Residual base: model(f) + interp_f(true - model) over the solved frequencies (complex envelopes, or real dB
    values when the inputs are real)."""
    res = [t - m for t, m in zip(true_known, model_known)]
    if np.iscomplexobj(model_target):
        return model_target + interp_complex(res, freqs_known, f, mode, polar=False)
    return model_target + interp_db(res, freqs_known, f, mode)


def rel_l2(pred: np.ndarray, ref: np.ndarray, axis=-1) -> np.ndarray:
    """||pred - ref|| / ||ref|| along axis."""
    return np.linalg.norm(pred - ref, axis=axis) / np.maximum(np.linalg.norm(ref, axis=axis), 1e-300)


# ------------------------------------------------------------------------------------------------ MLFMA cost model
# rka_solve MLFMA runs of the PRIME scale model on the large-profile mesh (ONE mesh, edge 2 mm = lambda/10 at 15 GHz,
# N = 66,474, CFIE, digits 3, leaf 0.25 lambda, GMRES(50) tol 1e-3, SAI, 4 threads, 10 excitations theta = 90 deg,
# phi 0/45/90/135/180 x 2 pols): scratchpad tokstudy/prime10.log, prime15.log.
MLFMA_MEASURED = {
    10.0e9: dict(s_per_exc=8.82, iterations=59.6, setup_s=23.6, levels=6, operator_gb=1.56, peak_gb=3.22),
    15.0e9: dict(s_per_exc=6.67, iterations=53.9, setup_s=19.0, levels=7, operator_gb=0.81, peak_gb=1.67),
}


def mlfma_seconds_per_frequency(freqs_hz: Sequence[float], n_exc: int = 362, exponent: Optional[float] = None,
                                measured: Optional[dict] = None) -> np.ndarray:
    """Wall seconds (4 threads) to solve one design at each frequency (setup + n_exc GMRES solves).

    exponent=None: linear interpolation in f of the measured points (flat outside). exponent=p: the hypothetical
    'cost ~ f^p' model anchored at the measured 15 GHz point (p = 1..3 is the usual fixed-electrical-density
    assumption; it does NOT hold on a fixed mesh, see the measurements)."""
    m = measured or MLFMA_MEASURED
    fm = np.array(sorted(m))
    f = np.asarray(freqs_hz, dtype=np.float64)
    if exponent is None:
        per = np.interp(f, fm, [m[x]["s_per_exc"] for x in fm])
        setup = np.interp(f, fm, [m[x]["setup_s"] for x in fm])
    else:
        top = m[fm[-1]]
        scale = (f / fm[-1]) ** float(exponent)
        per, setup = top["s_per_exc"] * scale, top["setup_s"] * scale
    return setup + n_exc * per


def plan_cost(freqs_hz: Sequence[float], solved: Sequence[int], **kw) -> dict:
    """MLFMA seconds of a plan that solves the frequency indices `solved` (the rest by model / interpolation)."""
    c = mlfma_seconds_per_frequency(freqs_hz, **kw)
    s = float(c[list(solved)].sum()) if len(solved) else 0.0
    return dict(solved=list(map(int, solved)), seconds=s, fraction=s / float(c.sum()), saved=1.0 - s / float(c.sum()))


# ------------------------------------------------------------------------------------------------ shard access
def _s(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def shard_designs(shard: str, splits: Sequence[str]) -> list[str]:
    with h5py.File(shard, "r") as f:
        return sorted(d for d, g in f["designs"].items()
                      if _s(g.attrs.get("split", "train")) in splits and _s(g.attrs.get("status", "ok")) == "ok"
                      and "coeff_re" in g)


def load_design(shard: str, did: str) -> dict:
    """Geometry, labels (sigma, F) of every excitation and the stored coefficients of one design."""
    with h5py.File(shard, "r") as f:
        a = f.attrs
        freqs = np.asarray(a["frequencies_hz"], dtype=np.float64)
        theta, phi = np.asarray(a["theta_deg"], dtype=np.float64), np.asarray(a["phi_deg"], dtype=np.float64)
        npol = len(a["polarizations"])
        g = f["designs"][did]
        if "topology" in f and _s(g.attrs.get("topology", "shared")) == "shared" and "triangles" not in g:
            tri = np.asarray(f["topology/triangles"], dtype=np.int64)
            rwg = {k: np.asarray(f[f"topology/rwg/{k}"], dtype=np.int64) for k in RWG_KEYS}
        else:
            tri = np.asarray(g["triangles"], dtype=np.int64)
            rwg = {k: np.asarray(g[f"rwg/{k}"], dtype=np.int64) for k in RWG_KEYS}
        nf = freqs.size
        E = theta.size * npol
        out = dict(id=did, freqs=freqs, verts=np.asarray(g["vertices"], dtype=np.float64), tris=tri, rwg=rwg,
                   exc_theta=np.repeat(theta, npol), exc_phi=np.repeat(phi, npol), exc_pol=np.tile(np.arange(npol), theta.size),
                   sigma=np.asarray(g["sigma_m2"], dtype=np.float64).reshape(nf, E, 2),
                   F=(np.asarray(g["far_field_re"], dtype=np.float64) + 1j * np.asarray(g["far_field_im"], dtype=np.float64)
                      ).reshape(nf, E, 2),
                   coef_idx=np.asarray(g["coeff_exc_index"], dtype=np.int64),
                   coef=np.asarray(g["coeff_re"], dtype=np.float64) + 1j * np.asarray(g["coeff_im"], dtype=np.float64))
    v = out["verts"]
    out["mid"] = 0.5 * (v[rwg["edge_v0"]] + v[rwg["edge_v1"]])
    out["khat"] = incidence_khat(out["exc_theta"], out["exc_phi"])
    return out


class FarField:
    """Exact far field (farfield.py, float64) of RWG coefficients of one design at its coefficient excitations."""

    def __init__(self, des: dict, rule_points: int = 6):
        tt = torch.as_tensor
        self.quad = rwg_quadrature(tt(des["verts"])[None], tt(des["tris"])[None],
                                   {k: tt(v)[None] for k, v in des["rwg"].items()}, npoints=rule_points)
        e = des["coef_idx"]
        self.th = torch.deg2rad(tt(des["exc_theta"][e]))[None]
        self.ph = torch.deg2rad(tt(des["exc_phi"][e]))[None]

    def __call__(self, coef: np.ndarray, freq_hz: float) -> np.ndarray:
        """coef (Ec, N) complex -> F (Ec, 2) complex."""
        k = torch.tensor([wavenumber(freq_hz)], dtype=torch.float64)
        F = far_field(torch.as_tensor(coef, dtype=torch.complex128)[None], self.quad, k, self.th, self.ph)
        return F[0].numpy()


def load_result_series(paths: Sequence[str], design_id: str = "") -> dict:
    """The same design solved at several frequencies (rka-result files of rka_solve, one per frequency, identical mesh
    and excitations, every coefficient saved) as a series in the `load_design` layout (coef_idx = all excitations)."""
    from rka_py.io import ResultFile
    rows = []
    for p in paths:
        with ResultFile(p) as rf:
            idx, C = rf.coefficient_subset()
            v, t = rf.mesh()
            rows.append(dict(f=rf.frequency_hz, idx=np.asarray(idx), C=np.asarray(C), F=np.asarray(rf.far_field()),
                             sig=np.asarray(rf.sigma_m2()), th=rf.theta_deg, ph=rf.phi_deg, npol=len(rf.polarizations),
                             v=np.asarray(v, dtype=np.float64), t=np.asarray(t, dtype=np.int64),
                             rwg={k: np.asarray(x, dtype=np.int64) for k, x in rf.rwg().items()}))
    rows.sort(key=lambda r: r["f"])
    r0 = rows[0]
    E = r0["sig"].shape[0] * r0["npol"]
    if any(r["idx"].size != E for r in rows):
        raise ValueError("load_result_series needs every coefficient saved (outputs.save_coefficients for all excitations)")
    out = dict(id=design_id, freqs=np.array([r["f"] for r in rows]), verts=r0["v"], tris=r0["t"], rwg=r0["rwg"],
               exc_theta=np.repeat(np.broadcast_to(r0["th"], (r0["sig"].shape[0],)), r0["npol"]),
               exc_phi=np.repeat(np.broadcast_to(r0["ph"], (r0["sig"].shape[0],)), r0["npol"]),
               exc_pol=np.tile(np.arange(r0["npol"]), r0["sig"].shape[0]),
               sigma=np.stack([r["sig"].reshape(E, 2) for r in rows]), F=np.stack([r["F"].reshape(E, 2) for r in rows]),
               coef_idx=np.arange(E), coef=np.stack([r["C"][np.argsort(r["idx"])] for r in rows]))
    v = out["verts"]
    out["mid"] = 0.5 * (v[out["rwg"]["edge_v0"]] + v[out["rwg"]["edge_v1"]])
    out["khat"] = incidence_khat(out["exc_theta"], out["exc_phi"])
    return out


# ------------------------------------------------------------------------------------------------ model predictions
def _eval_dataset(cfg: dict, shard: str, ids: Sequence[str], cache_dir: Optional[str]):
    from .config import to_plain
    from .data import RcsDataset
    dcfg = to_plain(cfg["data"])
    dcfg.update(label_fraction=1.0, shards=shard, freq_indices=None, design_ids=list(ids))
    if cache_dir:
        dcfg["cache_dir"] = cache_dir
    return RcsDataset(shard, dcfg, splits=["train", "val", "test", "ood"], mode="eval", with_coefficients=False), dcfg


@torch.no_grad()
def predict_series(model, ds, s: dict) -> dict:
    """Predictions of `model` for series s (sigma, F at every excitation; coef at s["coef_idx"]) at s["freqs"]."""
    from .data import collate
    idx = next(i for i, (d, _) in enumerate(ds.items) if ds.designs[d]["id"] == s["id"])
    b = collate([ds[idx]])
    sig, Fs, cs = [], [], []
    for f in s["freqs"]:
        b["freq_hz"] = torch.tensor([float(f)], dtype=torch.float64)
        o = model(b, return_coefficients=False)
        sub = dict(b)
        ci = torch.as_tensor(s["coef_idx"])
        for key in ("exc_theta", "exc_phi", "exc_pol", "exc_mask", "exc_id", "sigma", "F_re", "F_im"):
            sub[key] = b[key][:, ci]
        cs.append(model.predict_coefficients(sub)[0].numpy().astype(np.complex128))
        sig.append(o["sigma"][0].double().numpy())
        Fs.append(o["F"][0].numpy().astype(np.complex128))
    return dict(sigma=np.stack(sig), F=np.stack(Fs), coef=np.stack(cs))


def model_predictions(run: str, shard: str, series: Sequence[dict], cache_dir: Optional[str] = None,
                      device: str = "cpu") -> dict:
    """{design id: dict(sigma (Nf,E,2), F (Nf,E,2), coef (Nf,Ec,N) complex)} of a trained run at the frequencies
    `s["freqs"]` of every series s (any frequency: the model is continuous in k L) and its coefficient excitations.
    The designs are looked up in the shard by id (geometry, tokens); the series must use the shard's mesh."""
    from .inference import load_model
    model, cfg = load_model(run, device)
    ds, _ = _eval_dataset(cfg, shard, [s["id"] for s in series], cache_dir)
    return {s["id"]: predict_series(model, ds, s) for s in series}


def finetune_predictions(run: str, shard: str, series: Sequence[dict], known: Sequence[int], steps: int = 100,
                         lr: float = 2e-4, n_exc: int = 32, max_coef_exc: int = 8, cache_dir: Optional[str] = None,
                         seed: int = 0) -> dict:
    """Test-time fine-tuning prototype: for every design, a fresh copy of the trained model is fine-tuned on the
    labels of THAT design at the solved frequency indices `known` (the shard's labels: sigma/F of every excitation +
    stored coefficients; series frequencies must be shard frequencies), then predicts all series frequencies."""
    from copy import deepcopy
    from .data import RcsDataset, collate
    from .inference import load_model
    from .losses import compute_loss
    base, cfg = load_model(run, "cpu")
    ds_eval, dcfg = _eval_dataset(cfg, shard, [s["id"] for s in series], cache_dir)
    out = {}
    for s in series:
        tcfg = dict(dcfg, design_ids=[s["id"]], freq_indices=list(known), n_exc_per_item=n_exc, max_coef_exc=max_coef_exc,
                    mirror_augment=False)
        tr = RcsDataset(shard, tcfg, splits=["train", "val", "test", "ood"], mode="train", seed=seed)
        model = deepcopy(base).train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        g = torch.Generator().manual_seed(seed)
        for _ in range(int(steps)):
            i = int(torch.randint(len(tr), (1,), generator=g))
            batch = collate([tr[i]])
            loss = compute_loss(model(batch), batch, cfg["loss"])["total"]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        out[s["id"]] = predict_series(model.eval(), ds_eval, s)
    return out


# ------------------------------------------------------------------------------------------------ study
def _cc(x, y):
    """|<x, y>| / (|x| |y|) along the last axis (1 = same up to a complex factor)."""
    return np.abs((x * np.conj(y)).sum(-1)) / np.maximum(np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1), 1e-300)


class StudyAccumulator:
    """Collects predicted sigma (and envelope errors) of many variants over designs, then reduces to metrics."""

    def __init__(self):
        self.acc: dict = {}
        self.labels: dict = {}
        self.angles: dict = {}
        self.diag: dict = {}

    def label(self, scope, sigma, theta, phi, pol):
        self.labels.setdefault(scope, []).append(sigma)
        self.angles[scope] = (theta, phi, pol)

    def add(self, name, scope, sigma, env_rel=None):
        a = self.acc.setdefault((name, scope), dict(sig=[], rel=[]))
        a["sig"].append(sigma)
        if env_rel is not None:
            a["rel"].append(np.atleast_1d(env_rel))

    def note(self, key, value):
        self.diag.setdefault(key, []).append(float(value))

    def result(self) -> dict:
        res: dict = {}
        for (name, scope), v in self.acc.items():
            lab = np.stack(self.labels[scope])
            th, ph, pl = self.angles[scope]
            m = sigma_metrics(np.stack(v["sig"]), lab, np.ones(lab.shape[:2], bool), th, ph, pl)
            row = {f"{scope}/{k}": float(m[k]) for k in ("rms_db", "rms_db_all", "sector_err_db", "spearman")}
            if v["rel"]:      # surface-current error ||I - I_true|| / ||I_true|| per excitation (== envelope error)
                r = np.concatenate(v["rel"])
                row["cur_mean_pct"] = 100.0 * float(np.mean(r))
                row["cur_median_pct"] = 100.0 * float(np.median(r))
            res.setdefault(name, {}).update(row)
        res["_diagnostics"] = {k: float(np.mean(v)) for k, v in self.diag.items()}
        return res


def study_series(acc: StudyAccumulator, des: dict, target: int, known: Sequence[int], models: Optional[dict] = None,
                 ff: Optional[FarField] = None, rule_points: int = 6, prefix: str = "") -> None:
    """Add every variant for one design series: frequency index `target` predicted from the solved indices `known`.

    Scopes: `coef` = the excitations with coefficients (envelope variants, exact far field), `all` = every excitation
    (sigma-domain variants; equal to `coef` for fully saved result series). models: {name: {design id: predictions}}."""
    models = models or {}
    fq = des["freqs"]
    ft, fk = fq[target], [fq[i] for i in known]
    kt = wavenumber(ft)
    ci = des["coef_idx"]
    kh = des["khat"][ci]
    ff = ff or FarField(des, rule_points)
    env = {i: envelope(des["coef"][i], wavenumber(fq[i]), kh, des["mid"]) for i in set(known) | {target}}
    true_env = env[target]
    acc.label(prefix + "coef", des["sigma"][target][ci], des["exc_theta"][ci], des["exc_phi"][ci], des["exc_pol"][ci])
    acc.label(prefix + "all", des["sigma"][target], des["exc_theta"], des["exc_phi"], des["exc_pol"])

    def sig_of_env(e):
        return 4 * np.pi * np.abs(ff(with_phase(e, kt, kh, des["mid"]), ft)) ** 2

    acc.add("exact_coef", prefix + "coef", sig_of_env(true_env), rel_l2(true_env, true_env))
    for mode in ("linear", "nearest"):
        for polar in ((False, True) if mode == "linear" and len(known) > 1 else (False,)):
            e = interp_complex([env[i] for i in known], fk, ft, mode, polar=polar)
            acc.add(f"env_{mode}{'_polar' if polar else ''}", prefix + "coef", sig_of_env(e), rel_l2(e, true_env))
    if len(known) > 1:
        raw = interp_complex([des["coef"][i] for i in known], fk, ft, "linear")
        acc.add("rawcoef_linear", prefix + "coef", 4 * np.pi * np.abs(ff(raw, ft)) ** 2,
                rel_l2(envelope(raw, kt, kh, des["mid"]), true_env))
        acc.add("F_linear", prefix + "all", 4 * np.pi * np.abs(interp_complex([des["F"][i] for i in known], fk, ft)) ** 2)
    for mode in ("linear", "nearest") if len(known) > 1 else ("nearest",):
        sdb = interp_db([dbsm(des["sigma"][i]) for i in known], fk, ft, mode)
        acc.add(f"sigma_db_{mode}", prefix + "all", 10 ** (sdb / 10))
    for i in known:      # how similar is the envelope at a solved frequency to the target one?
        acc.note("env_corr_to_target", _cc(env[i], true_env).mean())
        acc.note("rawcoef_corr_to_target", _cc(des["coef"][i], des["coef"][target]).mean())
    for name, mp in models.items():
        p = mp[des["id"]]
        m_env = {i: envelope(p["coef"][i], wavenumber(fq[i]), kh, des["mid"]) for i in set(known) | {target}}
        acc.add(f"model:{name}", prefix + "coef", sig_of_env(m_env[target]), rel_l2(m_env[target], true_env))
        acc.add(f"model:{name}", prefix + "all", p["sigma"][target])
        for mode in ("linear", "nearest") if len(known) > 1 else ("nearest",):
            e = model_corrected([env[i] for i in known], [m_env[i] for i in known], m_env[target], fk, ft, mode)
            acc.add(f"modelcorr_env_{mode}:{name}", prefix + "coef", sig_of_env(e), rel_l2(e, true_env))
            sdb = model_corrected([dbsm(des["sigma"][i]) for i in known], [dbsm(p["sigma"][i]) for i in known],
                                  dbsm(p["sigma"][target]), fk, ft, mode)
            acc.add(f"modelcorr_sigma_db_{mode}:{name}", prefix + "all", 10 ** (sdb / 10))
        for i in known:   # are the model's errors at a solved frequency similar to its error at the target?
            acc.note(f"resid_corr:{name}", _cc(env[i] - m_env[i], true_env - m_env[target]).mean())


def study(shard: str, design_ids: Sequence[str], target: int, known: Sequence[int], models: Optional[dict] = None,
          rule_points: int = 6) -> dict:
    """study_series over shard designs (coefficients at the stored excitations). Returns {variant: metrics}."""
    acc = StudyAccumulator()
    for did in design_ids:
        study_series(acc, load_design(shard, did), target, known, models, rule_points=rule_points)
    res = acc.result()
    res["_setup"] = dict(target=int(target), known=list(map(int, known)), n_designs=len(design_ids))
    return res


def format_study(res: dict, keys=("cur_mean_pct", "cur_median_pct", "coef/rms_db", "all/rms_db", "all/sector_err_db")) -> str:
    keys = list(keys)
    lines = ["| variant | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    rows = [(n, r) for n, r in res.items() if not n.startswith("_")]
    rows.sort(key=lambda nr: (nr[1].get(keys[0], 1e3), nr[1].get("all/rms_db", 99.0)))
    for n, r in rows:
        cells = [("–" if (k not in r or not np.isfinite(r[k])) else f"{r[k]:.3f}") for k in keys]
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def gap_study(series: Sequence[dict], models: Optional[dict] = None, gaps: Sequence[int] = (2, 4, 8, 16),
              offsets: Sequence[int] = (1, 2, 4, 8), rule_points: int = 6) -> dict:
    """Error vs. distance in frequency on finely sampled series (same grid for every series).

    interp G : solved at grid indices (a, a+G), predicted at the midpoint a+G/2 (every a), G even;
    one-sided D: solved at index t-D (and t+D, separately), predicted at t: nearest copy / model + residual there.
    Returns {"interp": {G: result}, "onesided": {D: result}, "freqs_hz": grid}."""
    out: dict = {"interp": {}, "onesided": {}, "freqs_hz": list(map(float, series[0]["freqs"]))}
    ffs = [FarField(s, rule_points) for s in series]
    n = len(series[0]["freqs"])
    for G in gaps:
        acc = StudyAccumulator()
        for s, ff in zip(series, ffs):
            for a in range(0, n - G):
                if G % 2 == 0 and a + G < n:
                    study_series(acc, s, a + G // 2, [a, a + G], models, ff)
        if acc.acc:
            out["interp"][int(G)] = acc.result()
    for D in offsets:
        acc = StudyAccumulator()
        for s, ff in zip(series, ffs):
            for t in range(n):
                for src in (t - D, t + D):
                    if 0 <= src < n:
                        study_series(acc, s, t, [src], models, ff)
        if acc.acc:
            out["onesided"][int(D)] = acc.result()
    return out


# ------------------------------------------------------------------------------------------------ model-eval
def model_eval(runs: Sequence[str], shard: str, splits: Sequence[str], cache_dir: Optional[str] = None) -> dict:
    """{run: {split: {rms_db, per_frequency_rms_db}}} on every frequency of the shard."""
    from .config import to_plain
    from .data import RcsDataset
    from .evaluate import evaluate_predictions
    from .inference import Ensemble
    out = {}
    for run in runs:
        ens = Ensemble([run], "cpu", 0)
        dcfg = to_plain(ens.cfg["data"])
        dcfg.update(label_fraction=1.0, shards=shard, freq_indices=None)
        if cache_dir:
            dcfg["cache_dir"] = cache_dir
        out[run] = {}
        for sp in splits:
            ds = RcsDataset(shard, dcfg, splits=[sp], mode="eval", with_coefficients=False)
            m = evaluate_predictions(ds, ens.predict(ds))
            out[run][sp] = dict(rms_db=float(m["rms_db"]), sector_err_db=float(m["sector_err_db"]),
                                per_frequency_rms_db={int(f): float(v["rms_db"]) for f, v in m["per_frequency"].items()},
                                per_frequency_sector_db={int(f): float(v["sector_err_db"]) for f, v in m["per_frequency"].items()})
            print(f"[model-eval] {run} {sp}: {out[run][sp]['per_frequency_rms_db']}", flush=True)
    return out


def current_error_eval(runs: Sequence[str], shard: str, splits: Sequence[str], cache_dir: Optional[str] = None) -> dict:
    """Surface-current error of trained runs on every frequency of the shard: {run: {split: {freq index:
    {mean_pct, median_pct}}}} of ||I_pred - I_true|| / ||I_true|| over the stored-coefficient excitations."""
    out = {}
    for run in runs:
        out[run] = {}
        for sp in splits:
            series = [load_design(shard, i) for i in shard_designs(shard, [sp])]
            pred = model_predictions(run, shard, series, cache_dir)
            per = {}
            for s in series:
                for fi in range(len(s["freqs"])):
                    per.setdefault(fi, []).append(rel_l2(pred[s["id"]]["coef"][fi], s["coef"][fi]))
            out[run][sp] = {int(f): dict(mean_pct=100 * float(np.mean(np.concatenate(v))),
                                         median_pct=100 * float(np.median(np.concatenate(v)))) for f, v in per.items()}
            print(f"[current-eval] {run} {sp}: " + ", ".join(f"f{f}: {d['mean_pct']:.1f} / {d['median_pct']:.1f} %"
                                                           for f, d in out[run][sp].items()), flush=True)
    return out


def frequency_scan(series: Sequence[dict], models: dict, rule_points: int = 6) -> dict:
    """Per-frequency error of each model on finely sampled series: {name: {freq_hz: dict(cur_mean_pct,
    cur_median_pct, sigma_rms_db)}} (current over the series' coefficient excitations, sigma over every excitation)."""
    out: dict = {}
    for name, mp in models.items():
        per: dict = {}
        for s in series:
            p = mp[s["id"]]
            for fi, f in enumerate(s["freqs"]):
                d = per.setdefault(float(f), dict(rel=[], sp=[], sl=[]))
                d["rel"].append(rel_l2(p["coef"][fi], s["coef"][fi]))
                d["sp"].append(p["sigma"][fi])
                d["sl"].append(s["sigma"][fi])
        s0 = series[0]
        out[name] = {}
        for f, d in sorted(per.items()):
            r = np.concatenate(d["rel"])
            m = sigma_metrics(np.stack(d["sp"]), np.stack(d["sl"]), np.ones((len(d["sl"]), s0["sigma"].shape[1]), bool),
                              s0["exc_theta"], s0["exc_phi"], s0["exc_pol"])
            out[name][f] = dict(cur_mean_pct=100 * float(r.mean()), cur_median_pct=100 * float(np.median(r)),
                                sigma_rms_db=float(m["rms_db"]))
    return out


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("model-eval")
    a.add_argument("--runs", nargs="+", required=True)
    a.add_argument("--shard", required=True)
    a.add_argument("--splits", nargs="+", default=["val", "test"])
    a.add_argument("--cache-dir", default=None)
    a.add_argument("--out", default=None)
    s = sub.add_parser("study")
    s.add_argument("--shard", required=True)
    s.add_argument("--splits", nargs="+", default=["test"])
    s.add_argument("--max-designs", type=int, default=0)
    s.add_argument("--setups", nargs="+", required=True,
                   help="target:known[,known...] frequency indices, e.g. 1:0,2 (interpolation) 2:1 (one neighbour)")
    s.add_argument("--runs", nargs="*", default=[], help="name=run_dir (model predictions)")
    s.add_argument("--finetune", nargs="*", default=[],
                   help="name=run_dir: per-design test-time fine-tuning on the KNOWN frequencies of the FIRST setup")
    s.add_argument("--finetune-steps", type=int, default=100)
    s.add_argument("--finetune-lr", type=float, default=2e-4)
    s.add_argument("--cache-dir", default=None)
    s.add_argument("--out", default=None)
    g = sub.add_parser("gaps", help="error vs. frequency distance on finely sampled rka_solve result series")
    g.add_argument("--results", nargs="+", required=True, help="per design: id=glob of rka-result files (one per frequency)")
    g.add_argument("--shard", default=None, help="shard holding the designs (needed with --runs)")
    g.add_argument("--runs", nargs="*", default=[], help="name=run_dir")
    g.add_argument("--gaps", type=int, nargs="+", default=[2, 4, 8, 16])
    g.add_argument("--offsets", type=int, nargs="+", default=[1, 2, 4, 8])
    g.add_argument("--cache-dir", default=None)
    g.add_argument("--out", default=None)
    g.add_argument("--scan-only", action="store_true", help="only the per-frequency model error (frequency_scan)")
    c = sub.add_parser("cost")
    c.add_argument("--freqs-ghz", type=float, nargs="+", default=[10.0 + 0.625 * i for i in range(9)])
    c.add_argument("--n-exc", type=int, default=362)
    args = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))

    if args.cmd == "model-eval":
        r = model_eval(args.runs, args.shard, args.splits, args.cache_dir)
        cur = current_error_eval(args.runs, args.shard, args.splits, args.cache_dir)
        for run in r:
            for sp in r[run]:
                r[run][sp]["per_frequency_current_pct"] = cur[run][sp]
        if args.out:
            json.dump(r, open(args.out, "w"), indent=1)
        return r
    if args.cmd == "study":
        ids = shard_designs(args.shard, args.splits)
        if args.max_designs:
            ids = ids[: args.max_designs]
        models = {}
        for spec in args.runs:
            name, run = spec.split("=", 1)
            t0 = time.perf_counter()
            models[name] = model_predictions(run, args.shard, [load_design(args.shard, i) for i in ids], args.cache_dir)
            print(f"[study] predictions of {name}: {time.perf_counter() - t0:.0f} s", flush=True)
        for spec in args.finetune:
            name, run = spec.split("=", 1)
            kn = [int(x) for x in args.setups[0].split(":")[1].split(",")]
            t0 = time.perf_counter()
            models[f"ft{args.finetune_steps}_{name}"] = finetune_predictions(
                run, args.shard, [load_design(args.shard, i) for i in ids], kn, args.finetune_steps, args.finetune_lr,
                cache_dir=args.cache_dir)
            print(f"[study] fine-tuned predictions of {name}: {time.perf_counter() - t0:.0f} s", flush=True)
        allr = {}
        for spec in args.setups:
            t, kn = spec.split(":")
            r = study(args.shard, ids, int(t), [int(x) for x in kn.split(",")], models)
            print(f"\n## {spec}", json.dumps(r["_setup"]), json.dumps(r["_diagnostics"]))
            print(format_study(r), flush=True)
            allr[spec] = r
        if args.out:
            json.dump(allr, open(args.out, "w"), indent=1)
        return allr
    if args.cmd == "gaps":
        import glob
        series = []
        for spec in args.results:
            did, pat = spec.split("=", 1)
            series.append(load_result_series(sorted(glob.glob(pat)), did))
        models = {}
        for spec in args.runs:
            name, run = spec.split("=", 1)
            t0 = time.perf_counter()
            models[name] = model_predictions(run, args.shard, series, args.cache_dir)
            print(f"[gaps] predictions of {name}: {time.perf_counter() - t0:.0f} s", flush=True)
        scan = frequency_scan(series, models) if models else {}
        for name, per in scan.items():
            print(f"\n## per-frequency error of {name} (current mean / median %, sigma RMS dB)")
            for f, d in per.items():
                print(f"{f / 1e9:8.4f} GHz  {d['cur_mean_pct']:6.1f} / {d['cur_median_pct']:6.1f} %  {d['sigma_rms_db']:5.2f} dB")
        if args.scan_only:
            if args.out:
                json.dump(scan, open(args.out, "w"), indent=1)
            return scan
        r = gap_study(series, models, args.gaps, args.offsets)
        r["scan"] = {n: {str(f): d for f, d in per.items()} for n, per in scan.items()}
        df = np.diff(r["freqs_hz"]).mean()
        for kind, unit in (("interp", "gap"), ("onesided", "offset")):
            for G, res in r[kind].items():
                print(f"\n## {kind} {unit} = {G} steps = {G * df / 1e9:.4f} GHz  {json.dumps(res['_diagnostics'])}")
                print(format_study(res))
        if args.out:
            json.dump(r, open(args.out, "w"), indent=1)
        return r
    if args.cmd == "cost":
        f = np.asarray(args.freqs_ghz) * 1e9
        c = mlfma_seconds_per_frequency(f, args.n_exc)
        for fi, ci in zip(args.freqs_ghz, c):
            print(f"{fi:7.3f} GHz  {ci / 3600:6.2f} h/design (4 threads, measured-interpolated)")
        return c


if __name__ == "__main__":
    main()
