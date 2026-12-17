"""Losses (all respect the per-excitation label mask `exc_mask`; partial labels are fine).

  sigma  : dB error of sigma/lambda^2 with a soft floor (max label - floor_db), lobe-weighted
  F      : relative error of the complex far field (phase information)
  coef   : relative L2 error of the RWG coefficients on the stored subset (first Kc excitations); with the query
           decoder (model.decoder=query) on the random query RWGs of the item (q_mask) instead of all N RWGs;
           AB-UPT (model.arch=abupt, training): on the anchor RWGs of the item (a_mask) and, with data.n_query > 0, on
           the query RWGs as a SEPARATE term averaged with equal weight (paper App. A.3 (i) / (iii))
  coef_tok: optional (weight 0 by default) same relative L2 error at the token RWGs (out["coeff_tok"] vs tok_coef_*)
  sector : error of the nose-sector mean (|angle to the nose direction| <= sector_deg) in dB, co-polar
  rank   : pairwise logistic ranking loss of the nose-sector means across the items of the batch (per polarisation,
           pairs of the same frequency only; data.group_by_freq makes every batch one frequency):
           softplus(-sign(dl_i - dl_j) (dp_i - dp_j) / rank_temp_db) over pairs whose labels differ by > rank_margin_db.
           Targets the business metric (Spearman of designs); needs batch_size >= 2 (more is better). Default weight 0.

sigma / F / sector / rank need the far field (out["sigma_norm"], out["F"]): an AB-UPT training step without the
far field (pointwise loss only, the paper's setting; train.ff_every adds a full step every k steps) has none of them
in `terms` and in `total`.

The network works with the non-dimensional sigma_norm = sigma / lambda^2 (docs: input-encoding spec); dB differences
are identical to dBsm differences, only the offset changes.
"""
from __future__ import annotations

import math

import torch

from .constants import C0

DEFAULT_LOSS = dict(sigma=1.0, F=0.3, coef=1.0, sector=0.3, lobe_weight=1.0, floor_db=50.0, sector_deg=30.0,
                    nose_theta_deg=90.0, nose_phi_deg=180.0, f_eps=1e-2,
                    rank=0.0, rank_temp_db=1.0, rank_margin_db=0.25, coef_tok=0.0)
TOTAL_TERMS = ("sigma", "F", "coef", "sector", "rank", "coef_tok")      # total = sum of weight * term over these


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


def _masked_rel2(pred: torch.Tensor, re: torch.Tensor, im: torch.Tensor, mask=None) -> torch.Tensor:
    """Squared relative L2 error per (item, excitation): sum_n m_n |pred - I|^2 / sum_n m_n |I|^2.
    pred complex (B,K',P) (the first K = re.shape[1] excitations are used), re/im (B,K,P), mask (B,P) bool or None."""
    k = re.shape[1]
    Il = torch.complex(re.float(), im.float())
    d = pred[:, :k] - Il
    num = d.real ** 2 + d.imag ** 2
    den = Il.real ** 2 + Il.imag ** 2
    if mask is not None:
        w = mask.to(num.dtype)[:, None, :]
        num, den = num * w, den * w
    return num.sum(-1) / den.sum(-1).clamp(min=1e-30)                         # (B,K)


def _coef_rel2(out: dict, batch: dict):
    """(rel2 (B,Kc), coef_mask (B,Kc)) of the coefficient term, or None.

    AB-UPT training (coeff_a + a_coef_*): on the anchor RWGs of every item (a_mask); with queries (coeff_q + q_coef_*)
    the query RWGs form a separate relative error, averaged with equal weight: rel2 = (rel2_anchor + rel2_query) / 2.
    Query decoder in training (coeff_q + q_coef_*, no anchors): on the query RWGs of every item (q_mask). Otherwise
    on all N RWGs (coeff + coef_re/coef_im; padded RWGs masked by rwg_mask)."""
    if "coeff_a" in out and "a_coef_re" in batch:
        if batch["a_coef_re"].shape[1] == 0:
            return None
        rel2 = _masked_rel2(out["coeff_a"], batch["a_coef_re"], batch["a_coef_im"], batch.get("a_mask"))
        if "coeff_q" in out and "q_coef_re" in batch and batch["q_coef_re"].shape[-1] > 0:
            rq = _masked_rel2(out["coeff_q"], batch["q_coef_re"], batch["q_coef_im"], batch.get("q_mask"))
            rel2 = 0.5 * (rel2 + rq[:, :rel2.shape[1]])
        return rel2, batch["coef_mask"][:, :rel2.shape[1]]
    if "coeff_q" in out and "q_coef_re" in batch:
        if batch["q_coef_re"].shape[1] == 0:
            return None
        rel2 = _masked_rel2(out["coeff_q"], batch["q_coef_re"], batch["q_coef_im"], batch.get("q_mask"))
        return rel2, batch["coef_mask"][:, :rel2.shape[1]]
    if "coeff" in out and "coef_re" in batch and batch["coef_re"].shape[1] > 0:
        m = batch.get("rwg_mask")
        if m is not None and tuple(m.shape) != (batch["coef_re"].shape[0], batch["coef_re"].shape[-1]):
            m = None
        return _masked_rel2(out["coeff"], batch["coef_re"], batch["coef_im"], m), batch["coef_mask"]
    return None


def _mean_over(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(x.dtype)
    return (x * m).sum() / m.sum().clamp(min=1.0)


def coef_rel_err(out: dict, batch: dict):
    """Relative L2 error ||I_pred - I|| / ||I|| of every stored-coefficient excitation (coef_mask entries, 1-D), or None
    when the batch has no coefficients. The mean is the reported current error (val/coef_rel, train/coef_rel); the
    loss term `coef` is the mean of its SQUARE. Query decoder in training: the norms run over the query RWGs of the
    item (an unbiased estimate of the full-N error); AB-UPT training: over the uniformly sampled anchor RWGs (with
    queries: the square root of the equal-weight mean of the anchor and query squared errors); evaluation (all RWGs
    decoded, full labels): over all N RWGs."""
    r = _coef_rel2(out, batch)
    if r is None:
        return None
    rel2, cm = r
    return rel2.sqrt()[cm.bool()]


def compute_loss(out: dict, batch: dict, cfg: dict) -> dict:
    c = dict(DEFAULT_LOSS)
    c.update(cfg or {})
    terms = {}
    r = _coef_rel2(out, batch)
    if "sigma_norm" in out and "F" in out:
        terms.update(_farfield_terms(out, batch, c))
        ref = terms["sigma"]
    else:                                   # AB-UPT training step without the far field: pointwise current loss only
        anyt = next((v for v in out.values() if torch.is_tensor(v)), None)
        ref = r[0].new_zeros(()) if r is not None else \
            (anyt.real.float().new_zeros(()) if anyt is not None else torch.zeros(()))
    terms["coef"] = _mean_over(*r) if r is not None else ref.new_zeros(())
    # optional pointwise current loss at the token RWGs (query decoder: the tokens are RWGs too)
    if c["coef_tok"] > 0 and "coeff_tok" in out and "tok_coef_re" in batch and batch["tok_coef_re"].shape[1] > 0:
        rel2 = _masked_rel2(out["coeff_tok"], batch["tok_coef_re"], batch["tok_coef_im"], batch.get("tok_mask"))
        terms["coef_tok"] = _mean_over(rel2, batch["coef_mask"][:, :rel2.shape[1]])
    terms["total"] = sum(c[k] * terms[k] for k in TOTAL_TERMS if k in terms)
    return {k: terms[k] for k in ("sigma", "F", "coef", "coef_tok", "sector", "rank", "total") if k in terms}


def _farfield_terms(out: dict, batch: dict, c: dict) -> dict:
    """sigma / F / sector / rank terms (need the predicted far field of every excitation of the batch)."""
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
    return terms
