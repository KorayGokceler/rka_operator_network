"""Losses (all respect the per-excitation label mask `exc_mask`; partial labels are fine).

  sigma  : dB error of sigma/lambda^2 with a soft floor (max label - floor_db), lobe-weighted
  F      : relative error of the complex far field (phase information)
  coef   : relative L2 error of the RWG coefficients on the stored subset (first Kc excitations)
  sector : error of the nose-sector mean (|angle to the nose direction| <= sector_deg) in dB, co-polar
  rank   : pairwise logistic ranking loss of the nose-sector means across the items of the batch (per polarisation,
           pairs of the same frequency only; data.group_by_freq makes every batch one frequency):
           softplus(-sign(dl_i - dl_j) (dp_i - dp_j) / rank_temp_db) over pairs whose labels differ by > rank_margin_db.
           Targets the business metric (Spearman of designs); needs batch_size >= 2 (more is better). Default weight 0.

The network works with the non-dimensional sigma_norm = sigma / lambda^2 (docs: input-encoding spec); dB differences
are identical to dBsm differences, only the offset changes.
"""
from __future__ import annotations

import math

import torch

from .constants import C0

DEFAULT_LOSS = dict(sigma=1.0, F=0.3, coef=1.0, sector=0.3, lobe_weight=1.0, floor_db=50.0, sector_deg=30.0,
                    nose_theta_deg=90.0, nose_phi_deg=180.0, f_eps=1e-2,
                    rank=0.0, rank_temp_db=1.0, rank_margin_db=0.25)


def _lambda2(batch):
    return (C0 / batch["freq_hz"].to(torch.float64)).to(torch.float32) ** 2          # (B,)


def copol(x: torch.Tensor, pol: torch.Tensor) -> torch.Tensor:
    """x (B,K,2) -> co-polar component (B,K): receive index == transmit polarisation."""
    return x.gather(-1, pol[..., None].long()).squeeze(-1)


def sector_mask(batch, cfg) -> torch.Tensor:
    """(B,K) bool: incidence direction within sector_deg of the nose direction."""
    th, ph = torch.deg2rad(batch["exc_theta"]), torch.deg2rad(batch["exc_phi"])
    nt, np_ = math.radians(cfg["nose_theta_deg"]), math.radians(cfg["nose_phi_deg"])
    cosd = (torch.sin(th) * math.sin(nt) * torch.cos(ph - np_) + torch.cos(th) * math.cos(nt))
    return cosd >= math.cos(math.radians(cfg["sector_deg"]))


def coef_rel_err(out: dict, batch: dict):
    """Relative L2 error ||I_pred - I|| / ||I|| of every stored-coefficient excitation (coef_mask entries, 1-D), or None
    when the batch has no coefficients. The mean is the reported current error (val/coef_rel, train/coef_rel); the
    loss term `coef` is the mean of its SQUARE."""
    if "coeff" not in out or "coef_re" not in batch or batch["coef_re"].shape[1] == 0:
        return None
    kc = batch["coef_re"].shape[1]
    Il = torch.complex(batch["coef_re"], batch["coef_im"])
    d = out["coeff"][:, :kc] - Il
    r = ((d.real ** 2 + d.imag ** 2).sum(-1) / (Il.real ** 2 + Il.imag ** 2).sum(-1).clamp(min=1e-30)).sqrt()
    return r[batch["coef_mask"].bool()]


def compute_loss(out: dict, batch: dict, cfg: dict) -> dict:
    c = dict(DEFAULT_LOSS)
    c.update(cfg or {})
    m = batch["exc_mask"]
    mf = m.to(torch.float32)
    cnt = mf.sum().clamp(min=1.0)
    lam2 = _lambda2(batch)[:, None, None]
    sp = out["sigma_norm"].float()
    sl = batch["sigma"].float() / lam2
    smax = (sl * m[..., None]).amax(dim=(1, 2), keepdim=True).clamp(min=1e-30)
    floor = smax * 10.0 ** (-c["floor_db"] / 10.0)
    dbp, dbl = 10.0 * torch.log10(sp + floor), 10.0 * torch.log10(sl + floor)
    lobe = ((dbl - 10.0 * torch.log10(floor)) / c["floor_db"]).clamp(0.0, 1.0)
    w = (1.0 + c["lobe_weight"] * lobe) * mf[..., None]
    terms = {}
    terms["sigma"] = (w * ((dbp - dbl) / 10.0) ** 2).sum() / w.sum().clamp(min=1e-9)

    Fp = out["F"]
    Fl = torch.complex(batch["F_re"].float(), batch["F_im"].float())
    pw = (Fl.real ** 2 + Fl.imag ** 2) * mf[..., None]
    eps = c["f_eps"] * pw.sum(dim=(1, 2), keepdim=True) / (2.0 * cnt)
    dF = Fp - Fl
    terms["F"] = (((dF.real ** 2 + dF.imag ** 2) / (Fl.real ** 2 + Fl.imag ** 2 + eps + 1e-30)) * mf[..., None]).sum() / (2.0 * cnt)

    if "coeff" in out and "coef_re" in batch and batch["coef_re"].shape[1] > 0:
        kc = batch["coef_re"].shape[1]
        Il = torch.complex(batch["coef_re"], batch["coef_im"])
        d = out["coeff"][:, :kc] - Il
        num = (d.real ** 2 + d.imag ** 2).sum(-1)
        den = (Il.real ** 2 + Il.imag ** 2).sum(-1).clamp(min=1e-30)
        cm = batch["coef_mask"].to(torch.float32)
        terms["coef"] = ((num / den) * cm).sum() / cm.sum().clamp(min=1.0)
    else:
        terms["coef"] = sp.new_zeros(())

    sm = sector_mask(batch, c) & m
    pol = batch["exc_pol"]
    cp, cl = copol(sp, pol), copol(sl, pol)
    sec = 0.0
    nsec = sp.new_zeros(())
    rank, nrank = sp.new_zeros(()), sp.new_zeros(())
    for p in (0, 1):
        s = (sm & (pol == p)).to(torch.float32)
        n = s.sum(1)
        ok = (n > 0).to(torch.float32)
        mp = (cp * s).sum(1) / n.clamp(min=1.0)
        ml = (cl * s).sum(1) / n.clamp(min=1.0)
        d = (10.0 * torch.log10(mp + floor[:, 0, 0]) - 10.0 * torch.log10(ml + floor[:, 0, 0])) / 10.0
        sec = sec + (ok * d ** 2).sum()
        nsec = nsec + ok.sum()
        if c["rank"] > 0 and mp.shape[0] > 1:
            dbp_s = 10.0 * torch.log10(mp + floor[:, 0, 0])
            dbl_s = 10.0 * torch.log10(ml + floor[:, 0, 0])
            dl_ij = dbl_s[:, None] - dbl_s[None, :]
            dp_ij = dbp_s[:, None] - dbp_s[None, :]
            same_f = (batch["freq_idx"][:, None] == batch["freq_idx"][None, :]) if "freq_idx" in batch else True
            pair = (ok[:, None] * ok[None, :] * ((dl_ij > c["rank_margin_db"]) & same_f).to(torch.float32))   # i above j
            rank = rank + (pair * torch.nn.functional.softplus(-dp_ij / c["rank_temp_db"])).sum()
            nrank = nrank + pair.sum()
    terms["sector"] = sec / nsec.clamp(min=1.0) if torch.is_tensor(sec) else sp.new_zeros(())
    terms["rank"] = rank / nrank.clamp(min=1.0)
    terms["total"] = sum(c[k] * terms[k] for k in ("sigma", "F", "coef", "sector", "rank"))
    return terms


def sample_rwgs(batch, count: int, edge_fraction: float, generator=None):
    """Draw query indices and inverse-probability weights for a sum over all valid RWGs.

    Uniform draws without replacement for unpadded designs. The mixture includes
    a uniform floor so even non-edge regions remain represented in expectation.
    """
    mask = batch["rwg_mask"]
    B, N = mask.shape
    if count <= 0 or count >= N:
        return None, mask.float()
    if not 0 <= edge_fraction < 1:
        raise ValueError("edge_fraction must be in [0, 1)")
    sizes = mask.sum(1, keepdim=True)
    if edge_fraction == 0 and B == 1:
        ids = torch.randperm(N, device=mask.device, generator=generator)[:count][None]
        return ids, mask.gather(1, ids).float() * (N / count)
    probs = mask.float() / sizes.clamp_min(1)
    if edge_fraction:
        from .features import FEATURE_NAMES
        sharp = batch["rwg_feat"][..., FEATURE_NAMES.index("is_sharp")] * mask
        n = sharp.sum(1, keepdim=True)
        edge = torch.where(n > 0, sharp / n.clamp_min(1), probs)
        probs = (1 - edge_fraction) * probs + edge_fraction * edge
    ids = torch.multinomial(probs, count, replacement=True, generator=generator)
    return ids, (count * probs.gather(1, ids)).reciprocal()


def current_query_loss(model, batch, cfg, query_count, edge_fraction, generator=None):
    """Estimate the numerator only. The denominator is the exact stored current energy."""
    ids, weights = sample_rwgs(batch, query_count, edge_fraction, generator)
    kc = batch["coef_re"].shape[1]
    current_batch = dict(batch)
    for key in ("exc_theta", "exc_phi", "exc_pol"):
        current_batch[key] = batch[key][:, :kc]
    pred = model.current_coefficients(current_batch, ids)
    re, im = batch["coef_re"], batch["coef_im"]
    den = (re.square() + im.square()).sum(-1).clamp_min(1e-30)
    if ids is not None:
        i = ids[:, None].expand(-1, kc, -1)
        re, im = re.gather(2, i), im.gather(2, i)
    err = (pred.real - re).square() + (pred.imag - im).square()
    rel_sq = (err * weights[:, None]).sum(-1) / den
    valid = batch["coef_mask"].bool()
    coef = rel_sq[valid].mean()
    return {"coef": coef, "total": cfg.get("coef", 1.0) * coef}, rel_sq[valid].detach().sqrt()
