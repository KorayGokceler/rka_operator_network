"""RcsOperator: geometry -> trunk (once per design & frequency) -> excitation head -> token current envelope ->
sparse interpolation to all RWGs -> exact phase -> far-field integral -> sigma.

    batch (see data.py)
      tokens (T <= budget, subset of the N solver RWGs): static features only, mass weight = area
      trunk   : multi-scale RFF(x/L, x/lambda) + MLP encoder + n_blocks x [mass-aware linear attention + FFN
                (global)  ->  local message passing (token graph)], every block FiLM-conditioned on kL
                (model.backbone selects the global mixer: galerkin = this linear attention, transolver = slice
                 physics attention, anchor = AB-UPT anchor attention with 3-D RoPE; see backbones.py)
      head    : per excitation, FiLM(khat_i, e, pol, kL) on the trunk embedding + local incidence features
                (n.khat, tangential e, tangential khat, PO envelope 2 n x H_inc / eta0-normalised, lit flag)
                [-> head_mix_layers x slice attention over the tokens of the SAME excitation (excitation-dependent
                 global coupling, e.g. lit region -> shadow region)]
                -> tangential envelope correction  dJ~ (2 complex components in the token's local frame)
      J~_tok  = J~_PO (optional, `po_residual`) + dJ~            [non-dimensional: eta0 J~ / |E0|, PO amplitude 2]
      I~_n    = nu_n . sum_j w_nj J~_tok(idx_nj)                  (fixed sparse interpolation, interp.py)
      I_n     = exp(-j k khat_i . c_n) I~_n                       (phase extraction, physics.py; optional)
      F       = -(j k eta0/4 pi)(I - r r) sum_n I_n sum_q wf_nq exp(+jk r.r_q)      (farfield.py, exact)
      sigma   = 4 pi |F|^2,  sigma_norm = sigma / lambda^2        (the quantity the losses work with)

The last layer of the head is zero-initialised, so an untrained model equals the (collocation) PO baseline.

Context conditioning (`context: true`, docs/research/conditioned-context.md): the batch may carry k SOLVED excitations
of the same design and frequency (ctx_re/ctx_im (B,C,N) RWG coefficients, ctx_theta/phi/pol, ctx_mask). Their
phase-extracted envelopes are projected onto the tokens by a per-token weighted least-squares fit of the token -> RWG
interpolation (2 tangential components per token), encoded with the local incidence features of the context
excitation, and enter the model twice: (i) as a masked mean added to the trunk input (the global mixers propagate it),
(ii) as k extra keys/values of a per-token cross-attention in the excitation head (target query x context key, plus a
learned bias of the angular relation of the two excitations and a learned null key, so k = 0 is valid). Both output
projections are zero-initialised: a context model starts as the unconditioned model it is fine-tuned from.
`ctx_transfer: true` adds a learned residual transfer at full RWG resolution (no token floor): the model first predicts
the context excitations itself (no context), the envelope residuals r_c = solved - predicted are formed at every RWG,
and every target adds sum_c A_nc r_c(n) with A = per-token softmax weights over [null, contexts] (target query x context
key + a learned function of the angular relation; null logit 6 at init, i.e. ~no transfer) interpolated to the RWGs.
"""
from __future__ import annotations

import math
from copy import deepcopy
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .constants import ETA0, C0
from .farfield import DEFAULT_ELEMENTS, far_field_from_radiation, radiation_vector, sph_vectors
from .layers import (FiLM, FrequencyEmbedding, LocalMessagePassing, MassAwareBlock, MLPEncoder, MultiScaleRFF,
                     mass_weights)
from .physics import incident_vectors, po_envelope
from .backbones import BACKBONES, MixerBlock, SliceAttention, anchor_context, make_mixer
from .decoder import LocalCrossAttention, relative_geometry
from .features import FEATURE_NAMES
from .rwg import RWG_KEYS, rwg_quadrature

DEFAULT_MODEL = dict(
    dim=128, n_blocks=3, n_heads=4, dropout=0.0,
    rff_dim=64, rff_body_scales=[0.1, 0.3, 1.0], rff_lambda_scales=[0.5, 2.0],   # unit: L (body) / wavelength
    head_dim=128, head_layers=2, cond_dim=64,
    exc_chunk=16, fine_chunk=None, grad_checkpoint=False,
    po_residual=True, phase_extraction=True, rule_points=6,
    # token mixer of the trunk (backbones.py, docs/SURROGATE_RESEARCH.md): galerkin | transolver | anchor
    backbone="galerkin", local_mp=True, n_slices=32, adaptive_temp=True, n_anchors=256, rope=True,
    # excitation-dependent global mixing in the head (0 = purely local head): slice-attention layers per excitation
    head_mix_layers=0, head_mix_slices=16, head_mix_heads=4,
    # plane-wave enriched decoder: besides the incident-phase envelope J0 every token predicts enrich_waves extra
    # (amplitude J_m, tangential wave vector g_m [unit k, |g| <= enrich_max]) pairs; the token -> RWG decoding is
    # sum_j w_nj [J0_j + sum_m J_mj exp(-j k g_mj . (c_n - x_j))]  (partition of unity + plane waves; J_m = 0 at init)
    enrich_waves=0, enrich_max=1.5,
    # token -> RWG decoder (decoder.py): interp = fixed sparse interpolation of the token currents; xattn = every RWG
    # cross-attends to its interp_k nearest tokens once per (design, frequency) and a per-excitation MLP adds a
    # fine-scale correction at every RWG (PO evaluated per RWG; needs data.fine_features, set by train.py)
    decoder="interp", dec_dim=64, dec_heads=4, dec_head_dim=64, dec_chunk=4096,
    # context conditioning on solved excitations of the same design / frequency (batch keys ctx_*, data.ctx_max)
    context=False, ctx_heads=4, ctx_trunk=True, ctx_damp=1e-2,
    # learned residual transfer at RWG resolution (needs context, decoder interp): target envelope +=
    # sum_c alpha_ic(token) [solved - own prediction]_c envelope of context c, alpha = attention with a null option
    ctx_transfer=False,
)
N_CTX_FEAT = 7 + 11          # projected context envelope (re-PO, im, PO, fit weight) + local incidence features
_IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}


def _enriched_chunk(mid, idx, w, nu, xt, Gt, Wr, Wi, kf):
    """Extra plane waves of the enriched decoder for one RWG chunk: (re, im) (B,E,c) of
    nu_n . sum_j w_nj sum_m J_mj exp(-j k g_mj . (c_n - x_j)). mid (B,c,3), idx (B,c,K), w (B,c,K,1), nu (B,c,1,3),
    xt (B,T,3), Gt/Wr/Wi (B,T,E,M,3), kf (B,) wavenumber."""
    B, c_, K_ = idx.shape
    ar = torch.arange(B, device=idx.device)[:, None, None]
    dx = mid[:, :, None, :] - xt[ar, idx]                                       # (B,c,K,3)
    gs = Gt[ar, idx]                                                            # (B,c,K,E,M,3)
    arg = -kf[:, None, None, None, None, None] * (dx[:, :, :, None, None, :] * gs).sum(-1, keepdim=True)
    cs, sn = torch.cos(arg), torch.sin(arg)                                     # (B,c,K,E,M,1)
    jr, ji = Wr[ar, idx], Wi[ar, idx]                                           # (B,c,K,E,M,3)
    wk = w[..., None, None]                                                     # (B,c,K,1,1,1)
    gr = ((jr * cs - ji * sn) * wk).sum((2, 4))                                 # (B,c,E,3)
    gi = ((jr * sn + ji * cs) * wk).sum((2, 4))
    return (gr * nu).sum(-1).permute(0, 2, 1), (gi * nu).sum(-1).permute(0, 2, 1)


def tangent_frame(n: torch.Tensor):
    """Deterministic orthonormal tangent vectors (t1, t2) of unit normals n (..., 3); n x t1 = t2."""
    ax = torch.zeros_like(n)
    use_x = n[..., 0].abs() < 0.9
    ax[..., 0] = use_x.to(n.dtype)
    ax[..., 1] = (~use_x).to(n.dtype)
    t1 = torch.cross(n, ax, dim=-1)
    t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return t1, torch.cross(n, t1, dim=-1)


class RcsOperator(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        c = deepcopy(DEFAULT_MODEL)
        unknown = set(cfg) - set(c)
        if unknown:
            raise ValueError(f"unknown model options {sorted(unknown)}")
        c.update(cfg)
        self.cfg = c
        D = c["dim"]
        self.n_feat = len(FEATURE_NAMES) + 5          # static + derived (wavelength-relative) features
        banks = []
        if c["rff_body_scales"]:
            banks.append(("body", MultiScaleRFF(3, c["rff_dim"], c["rff_body_scales"])))
        if c["rff_lambda_scales"]:
            banks.append(("lambda", MultiScaleRFF(3, c["rff_dim"], c["rff_lambda_scales"])))
        self.rff_kind = [k for k, _ in banks]
        self.rffs = nn.ModuleList([m for _, m in banks])
        in_dim = sum(m.out_dim for m in self.rffs) + self.n_feat
        self.encoder = MLPEncoder(in_dim, D)
        self.freq = FrequencyEmbedding(D)
        if c["backbone"] not in BACKBONES:
            raise ValueError(f"unknown backbone {c['backbone']!r} (choices: {BACKBONES})")
        if c["backbone"] == "galerkin":
            self.blocks = nn.ModuleList([MassAwareBlock(D, c["n_heads"], c["dropout"]) for _ in range(c["n_blocks"])])
        else:
            self.blocks = nn.ModuleList([MixerBlock(D, make_mixer(c["backbone"], D, c["n_heads"], c["dropout"], c), c["dropout"])
                                         for _ in range(c["n_blocks"])])
        self.mps = nn.ModuleList([LocalMessagePassing(D, c["dropout"]) for _ in range(c["n_blocks"])]) if c["local_mp"] else None
        self.films = nn.ModuleList([nn.ModuleList([FiLM(D, D) for _ in range(3)]) for _ in range(c["n_blocks"])])
        self.norm = nn.LayerNorm(D)
        # excitation head
        cd = c["cond_dim"]
        self.exc_cond = nn.Sequential(nn.Linear(8 + D, cd), nn.GELU(), nn.Linear(cd, cd))
        self.exc_film = FiLM(cd, D)
        H = c["head_dim"]
        layers, d = [], D + 11
        if c["head_mix_layers"] > 0:            # z (+ incidence features) -> H, then global mixing per excitation
            self.head_in = nn.Linear(d, H)
            self.head_mix = nn.ModuleList([MixerBlock(H, SliceAttention(H, c["head_mix_heads"], c["head_mix_slices"], c["dropout"]),
                                                      c["dropout"], ffn_mult=2) for _ in range(c["head_mix_layers"])])
            d = H
        for _ in range(c["head_layers"]):
            layers += [nn.Linear(d, H), nn.GELU(), nn.Dropout(c["dropout"])]
            d = H
        self.head = nn.Sequential(*layers)
        self.head_out = nn.Linear(d, 4 + 6 * int(c["enrich_waves"]))
        nn.init.zeros_(self.head_out.weight)
        nn.init.zeros_(self.head_out.bias)
        if c["context"]:
            nh = int(c["ctx_heads"])
            if D % nh:
                raise ValueError(f"model.dim {D} must be divisible by ctx_heads {nh}")
            if c["ctx_trunk"]:          # (i) masked mean of the context encodings -> trunk input
                self.ctx_in = nn.Sequential(nn.Linear(N_CTX_FEAT, D), nn.GELU(), nn.Linear(D, D))
                self.ctx_in_out = nn.Linear(D, D)
                nn.init.zeros_(self.ctx_in_out.weight)
                nn.init.zeros_(self.ctx_in_out.bias)
            # (ii) head cross-attention: per token, the target excitation attends to the k context excitations
            self.ctx_enc = nn.Sequential(nn.Linear(D + N_CTX_FEAT, D), nn.GELU(), nn.Linear(D, D))
            self.ctx_kv = nn.Linear(D, 2 * D)
            self.ctx_q = nn.Linear(D + 11, D)
            self.ctx_bias = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, nh))
            self.ctx_null = nn.Parameter(torch.zeros(2, nh, D // nh))
            self.ctx_out = nn.Linear(D, D)
            nn.init.zeros_(self.ctx_out.weight)
            nn.init.zeros_(self.ctx_out.bias)
            if c["ctx_transfer"]:
                if c["decoder"] != "interp" or not c["phase_extraction"] or int(c["enrich_waves"]):
                    raise ValueError("ctx_transfer needs decoder=interp, phase_extraction, enrich_waves=0")
                self.tr_q = nn.Linear(D + 11, 16)
                self.tr_k = nn.Linear(D + N_CTX_FEAT, 16)
                nn.init.zeros_(self.tr_q.weight)                    # token-dependent part starts at 0
                nn.init.zeros_(self.tr_q.bias)
                self.tr_bias = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 1))
                self.tr_null = nn.Parameter(torch.tensor(6.0))      # null logit: starts as ~no transfer
        if c["decoder"] not in ("interp", "xattn"):
            raise ValueError(f"unknown decoder {c['decoder']!r} (choices: interp, xattn)")
        if c["decoder"] == "xattn":
            if not c["phase_extraction"]:
                raise ValueError("decoder=xattn needs phase_extraction=true")
            du, Hf = int(c["dec_dim"]), int(c["dec_head_dim"])
            self.dec_xattn = LocalCrossAttention(D, du, int(c["dec_heads"]), 5, c["dropout"])
            self.fine_film = FiLM(cd, du)
            self.fine_head = nn.Sequential(nn.Linear(du + 11, Hf), nn.GELU(), nn.Linear(Hf, Hf), nn.GELU())
            self.fine_out = nn.Linear(Hf, 4)
            nn.init.zeros_(self.fine_out.weight)
            nn.init.zeros_(self.fine_out.bias)

    # ------------------------------------------------------------------------------------------ helpers
    def mc_dropout(self, enabled: bool = True) -> None:
        """Keep Dropout layers active in eval mode (Monte-Carlo dropout uncertainty)."""
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train(enabled)

    @staticmethod
    def wavenumber(batch):
        return 2.0 * math.pi * batch["freq_hz"].to(torch.float64) / C0           # (B,)

    # ------------------------------------------------------------------------------------------ trunk
    def _embed(self, feat, x, logm, kL):
        """Input embedding of points with static features feat (B,P,F), positions x/L (B,P,3) and log relative mass
        logm (B,P) at k*L (B,) -> (B,P,D). Shared by the tokens and (decoder=xattn) the queries of all RWGs."""
        two_pi = 2.0 * math.pi
        sc = (kL / two_pi)[:, None]                                            # L / lambda
        f = lambda name: feat[..., _IDX[name]]                                  # noqa: E731
        derived = torch.stack([
            torch.log1p(f("d_sharp") * sc), torch.log1p(f("len") * sc), torch.log1p(f("sqrtSupport") * sc), logm,
            torch.log(kL.clamp(min=1e-3))[:, None].expand_as(f("len"))], dim=-1)
        rff = []
        for kind, m in zip(self.rff_kind, self.rffs):
            rff.append(m(x if kind == "body" else x * (kL / two_pi)[:, None, None]))
        return self.encoder(torch.cat(rff + [feat, derived], dim=-1))

    def encode(self, batch, ctx: Optional[dict] = None) -> torch.Tensor:
        """Trunk embedding h (B, T, D): once per (design, frequency) [and context set, see context_tokens]."""
        k = self.wavenumber(batch)
        kL = (k * batch["L"].to(torch.float64)).to(torch.float32)              # (B,)
        feat, x, mask = batch["tok_feat"], batch["tok_x"], batch["tok_mask"]
        logm = torch.log(batch["tok_w"].clamp(min=1e-9) * mask.sum(1, keepdim=True))
        h = self._embed(feat, x, logm, kL) * mask.unsqueeze(-1).to(feat.dtype)
        if ctx is not None and self.cfg["ctx_trunk"]:
            cm = ctx["mask"].to(h.dtype)[:, :, None, None]                     # (B,C,1,1)
            pooled = (self.ctx_in(ctx["feat"]) * cm).sum(1) / cm.sum(1).clamp(min=1.0)   # (B,T,D); 0 if k = 0
            h = h + self.ctx_in_out(pooled) * mask.unsqueeze(-1).to(h.dtype)
        cond = self.freq(kL)
        w = mass_weights(batch["tok_w"], mask)
        ckpt = self.cfg["grad_checkpoint"] and self.training and torch.is_grad_enabled()
        if self.cfg["backbone"] == "galerkin":
            ctx = w
        else:
            ctx = dict(w=w, x=x)
            if self.cfg["backbone"] == "anchor":
                ctx.update(anchor_context(x, w, mask, int(self.cfg["n_anchors"])))
        mps = self.mps if self.mps is not None else [None] * len(self.blocks)
        for blk, mp, fl in zip(self.blocks, mps, self.films):
            film = [tuple(t[:, None, :] for t in fl[i](cond)) for i in range(3)]
            if ckpt:
                h = checkpoint(blk.attn_part, h, mask, ctx, film[:2], use_reentrant=False)
                h = checkpoint(blk.ffn_part, h, mask, film[:2], use_reentrant=False)
                if mp is not None:
                    h = checkpoint(mp, h, x, batch["tok_n"], batch["tok_spacing"], batch["edge_index"], mask, film[2],
                                   use_reentrant=False)
            else:
                h = blk(h, mask, ctx, film[:2])
                if mp is not None:
                    h = mp(h, x, batch["tok_n"], batch["tok_spacing"], batch["edge_index"], mask, film[2])
        return self.norm(h) * mask.unsqueeze(-1).to(h.dtype)

    # ------------------------------------------------------------------------------------------ context
    def context_tokens(self, batch, quad, k) -> Optional[dict]:
        """Context excitations of the batch -> per-token features. None if the model is unconditioned.

        The solved coefficients I_n of context c are phase-extracted (I~_n = I_n exp(+j k khat_c . c_n)) and fitted
        per token j by weighted least squares in the token's tangent frame (t1, t2) over the RWGs that interpolate from
        it:  min_a sum_n w_nj |nu_n . (a1 t1 + a2 t2) - I~_n|^2  (2x2 normal equations, the same for every context;
        damping ctx_damp x trace/2). The fitted eta0 J~ (non-dimensional, PO amplitude 2) minus the context's PO current,
        its imaginary part, the PO current and log of the fit weight, plus the 11 local incidence features of the context
        excitation = feat (B,C,T,18). Returns dict(feat, mask (B,C), khat, e (B,C,3), pol (B,C))."""
        if not self.cfg["context"]:
            return None
        dtype = batch["tok_feat"].dtype
        B, T = batch["tok_x"].shape[:2]
        dev = batch["tok_x"].device
        if "ctx_re" in batch:
            cre, cim, cmask = batch["ctx_re"].to(dtype), batch["ctx_im"].to(dtype), batch["ctx_mask"].bool()
            th, ph, pol = batch["ctx_theta"].to(dtype), batch["ctx_phi"].to(dtype), batch["ctx_pol"]
        else:                                       # no context keys: k = 0
            N = batch["interp_idx"].shape[1]
            cre = cim = torch.zeros(B, 0, N, dtype=dtype, device=dev)
            cmask = torch.zeros(B, 0, dtype=torch.bool, device=dev)
            th = ph = torch.zeros(B, 0, dtype=dtype, device=dev)
            pol = torch.zeros(B, 0, dtype=torch.long, device=dev)
        C = cre.shape[1]
        khat, e = incident_vectors(torch.deg2rad(th), torch.deg2rad(ph), pol)          # (B,C,3)
        tn = batch["tok_n"]
        t1, t2 = tangent_frame(tn)                                                       # (B,T,3)
        idx = batch["interp_idx"].long()                                                 # (B,N,K)
        w = batch["interp_w"].to(dtype) * batch["rwg_mask"][..., None].to(dtype)
        ar = torch.arange(B, device=dev)[:, None, None]
        nu = quad.nu.to(dtype)[:, :, None, :]                                            # (B,N,1,3)
        a1, a2 = (nu * t1[ar, idx]).sum(-1), (nu * t2[ar, idx]).sum(-1)                  # (B,N,K)
        flat = (idx + T * torch.arange(B, device=dev)[:, None, None]).reshape(-1)
        def scat(v):                                                                     # (B,N,K,...) -> (B,T,...)
            out = torch.zeros((B * T,) + v.shape[3:], dtype=v.dtype, device=dev)
            return out.index_add_(0, flat, v.reshape((-1,) + v.shape[3:])).reshape((B, T) + v.shape[3:])
        M = scat(torch.stack([w * a1 * a1, w * a1 * a2, w * a2 * a2, w], dim=-1))       # (B,T,4)
        lam = float(self.cfg["ctx_damp"]) * 0.5 * (M[..., 0] + M[..., 2]) + 1e-12
        m11, m12, m22 = M[..., 0] + lam, M[..., 1], M[..., 2] + lam
        det = m11 * m22 - m12 * m12
        feat = torch.zeros(B, C, T, N_CTX_FEAT, dtype=dtype, device=dev)
        if C > 0:
            arg = k.to(dtype)[:, None, None] * torch.einsum("bnx,bcx->bcn", quad.mid.to(dtype), khat)
            cs, sn = torch.cos(arg), torch.sin(arg)
            er, ei = cre * cs - cim * sn, cre * sn + cim * cs                            # envelope I~ (B,C,N)
            env = torch.stack([er, ei], dim=-1).permute(0, 2, 1, 3)[:, :, None]          # (B,N,1,C,2)
            wa = torch.stack([w * a1, w * a2], dim=-1)[..., None, None, :]               # (B,N,K,1,1,2)
            r = scat(wa * env[..., None])                                                # (B,T,C,2,2): [ri, comp]
            r1, r2 = r[..., 0], r[..., 1]                                                # (B,T,C,2) re/im
            d = det[:, :, None, None]
            j1 = (m22[:, :, None, None] * r1 - m12[:, :, None, None] * r2) / d
            j2 = (m11[:, :, None, None] * r2 - m12[:, :, None, None] * r1) / d
            a = ETA0 * torch.stack([j1, j2], dim=-1).permute(0, 2, 1, 3, 4)              # (B,C,T,ri,comp)
            lf, po, _, _ = self._incidence(tn[:, None], batch["tok_x"][:, None], khat[:, :, None], e[:, :, None])
            po2 = 2.0 * torch.stack([(po * t1[:, None]).sum(-1), (po * t2[:, None]).sum(-1)], dim=-1)   # (B,C,T,2)
            logw = torch.log1p(M[..., 3] * T)[:, None, :, None].expand(B, C, T, 1)
            feat = torch.cat([a[..., 0, :] - po2, a[..., 1, :], po2, logw, lf], dim=-1)
            feat = feat * (cmask[:, :, None, None] & batch["tok_mask"][:, None, :, None]).to(dtype)
        return dict(feat=feat, mask=cmask, khat=khat, e=e, pol=pol)

    def _context_keys(self, h, ctx):
        """Keys/values (B,C,T,heads,hd) of the head cross-attention from the trunk embedding and the context features."""
        B, C, T, _ = ctx["feat"].shape
        u = self.ctx_enc(torch.cat([h[:, None].expand(B, C, T, h.shape[-1]), ctx["feat"]], dim=-1))
        nh = int(self.cfg["ctx_heads"])
        kk, vv = self.ctx_kv(u).view(B, C, T, 2, nh, h.shape[-1] // nh).unbind(3)
        return dict(ctx, k=kk, v=vv)

    @staticmethod
    def _ctx_relation(khat, e, pol, ctx):
        """Angular relation of E target and C context excitations (B,E,C,5): khat.khat_c, e.e_c, h.h_c, e.h_c, same pol."""
        dot = lambda a, b: torch.einsum("bex,bcx->bec", a, b)                            # noqa: E731
        hi, hc = torch.cross(khat, e, dim=-1), torch.cross(ctx["khat"], ctx["e"], dim=-1)
        return torch.stack([dot(khat, ctx["khat"]), dot(e, ctx["e"]), dot(hi, hc), dot(e, hc),
                            (pol[:, :, None] == ctx["pol"][:, None, :]).to(khat.dtype)], dim=-1)

    def _transfer_setup(self, h, batch, quad, k, kL_emb, ctx):
        """ctx_transfer: envelope residuals r (B,C,N) = solved - own (context-free) prediction of every context at every
        RWG, and the transfer keys (B,C,T,16)."""
        B, C, T, _ = ctx["feat"].shape
        N = batch["interp_idx"].shape[1]
        dev = h.device
        key = self.tr_k(torch.cat([h[:, None].expand(B, C, T, h.shape[-1]), ctx["feat"]], dim=-1))
        if C == 0:
            z = torch.zeros(B, 0, N, device=dev, dtype=torch.float32)
            return dict(key=key, r_re=z, r_im=z)
        Jre, Jim, _ = self._token_currents(h, batch, ctx["khat"], ctx["e"], ctx["pol"], kL_emb, None)
        ar = torch.arange(B, device=dev)[:, None, None]
        idx = batch["interp_idx"].long()
        w = batch["interp_w"].float()[..., None, None]
        nu = quad.nu.float()[:, :, None, :]
        env = []
        for J in (Jre, Jim):
            g = (J.float().permute(0, 2, 1, 3)[ar, idx] * w).sum(2)                    # (B,N,C,3)
            env.append((g * nu).sum(-1).permute(0, 2, 1))                               # (B,C,N)
        arg = k.float()[:, None, None] * torch.einsum("bnx,bcx->bcn", quad.mid.float(), ctx["khat"].float())
        cs, sn = torch.cos(arg), torch.sin(arg)
        cre, cim = batch["ctx_re"].float(), batch["ctx_im"].float()
        m = ctx["mask"].float()[..., None] * batch["rwg_mask"].float()[:, None]
        r_re = (cre * cs - cim * sn - env[0]) * m
        r_im = (cre * sn + cim * cs - env[1]) * m
        return dict(key=key, r_re=r_re, r_im=r_im)

    def _transfer_alpha(self, h, batch, khat, e, pol, ctx, tr):
        """Per-token transfer weights alpha (B,E,T,C) of E targets: softmax over [null, contexts] without the null."""
        B, E = khat.shape[:2]
        T = h.shape[1]
        lf, _, _, _ = self._incidence(batch["tok_n"][:, None], batch["tok_x"][:, None], khat[:, :, None], e[:, :, None])
        q = self.tr_q(torch.cat([h[:, None].expand(B, E, T, h.shape[-1]), lf], dim=-1))       # (B,E,T,16)
        s = torch.einsum("betd,bctd->betc", q, tr["key"]) / 4.0
        s = s + self.tr_bias(self._ctx_relation(khat, e, pol, ctx).to(h.dtype))[..., 0][:, :, None, :]
        s = s.masked_fill(~ctx["mask"][:, None, None, :], float("-inf"))
        s0 = self.tr_null.expand(B, E, T, 1)
        return torch.softmax(torch.cat([s0, s], dim=-1), dim=-1)[..., 1:]

    def _context_attend(self, z, lf, khat, e, pol, ctx):
        """Head cross-attention of E target excitations (z (B,E,T,D), lf (B,E,T,11)) to the C context excitations
        (+ a learned null key/value). Returns the (zero-initialised) update of z."""
        B, E, T, D = z.shape
        nh = int(self.cfg["ctx_heads"])
        hd = D // nh
        q = self.ctx_q(torch.cat([z, lf], dim=-1)).view(B, E, T, nh, hd)
        kk, vv = ctx["k"], ctx["v"]                                                      # (B,C,T,nh,hd)
        s = torch.einsum("betnd,bctnd->betnc", q, kk) / math.sqrt(hd)                    # (B,E,T,nh,C)
        rel = self._ctx_relation(khat, e, pol, ctx).to(z.dtype)
        s = s + self.ctx_bias(rel).permute(0, 1, 3, 2)[:, :, None]                       # (B,E,1,nh,C)
        s = s.masked_fill(~ctx["mask"][:, None, None, None, :], float("-inf"))
        s0 = torch.einsum("betnd,nd->betn", q, self.ctx_null[0])[..., None] / math.sqrt(hd)
        p = torch.softmax(torch.cat([s0, s], dim=-1), dim=-1)                            # (B,E,T,nh,1+C)
        o = p[..., 0:1] * self.ctx_null[1] + torch.einsum("betnc,bctnd->betnd", p[..., 1:], vv)
        return self.ctx_out(o.reshape(B, E, T, D))

    # ------------------------------------------------------------------------------------------ head
    @staticmethod
    def _incidence(n, xn, kh, ee):
        """Local incidence features of points with unit normals n and positions xn/L (broadcast against kh, ee):
        (lf (...,11), po = phase-free PO current * eta0/2 (...,3), t1, t2 tangent frame)."""
        t1, t2 = tangent_frame(n)
        ndk = (n * kh).sum(-1)
        po = po_envelope(n, kh, ee) * (ETA0 / 2.0)                              # |.| = 1 on lit facets
        dot = lambda a, b: (a * b).sum(-1)                                      # noqa: E731
        hh = torch.cross(kh, ee, dim=-1)
        lf = torch.stack([ndk, dot(ee, t1), dot(ee, t2), dot(kh, t1), dot(kh, t2), dot(po, t1), dot(po, t2),
                          (ndk < 0).to(ndk.dtype),
                          dot(xn, kh), dot(xn, ee), dot(xn, hh)], dim=-1)       # incidence-frame coordinates
        return lf, po, t1, t2

    def _exc_cond(self, khat, e, pol, kL_emb):
        """Excitation conditioning vector (B,E,cond_dim)."""
        onehot = torch.nn.functional.one_hot(pol.long(), 2).to(khat.dtype)
        return self.exc_cond(torch.cat([khat, e, onehot, kL_emb[:, None, :].expand(-1, khat.shape[1], -1)], dim=-1))

    # ------------------------------------------------------------------------------------------ learned decoder
    def _fine_context(self, batch, h):
        """decoder=xattn: per-RWG embedding u (B,N,dec_dim) by local cross-attention to the trunk tokens, plus the
        RWG normals and positions/L. Once per (design, frequency); chunked over the RWGs."""
        if "rwg_feat" not in batch:
            raise KeyError("decoder=xattn needs the per-RWG features: set data.fine_features=true")
        feat = batch["rwg_feat"].to(h.dtype)
        mask = batch["rwg_mask"]
        k = self.wavenumber(batch)
        kL = (k * batch["L"].to(torch.float64)).to(torch.float32)
        x = torch.stack([feat[..., _IDX[a]] for a in "xyz"], dim=-1)
        n = torch.stack([feat[..., _IDX["n" + a]] for a in "xyz"], dim=-1)
        sup = feat[..., _IDX["sqrtSupport"]].square() * mask.to(feat.dtype)
        logm = torch.log(sup.clamp(min=1e-12) * mask.sum(1, keepdim=True) / sup.sum(1, keepdim=True).clamp(min=1e-12))
        idx_all, w_all = batch["interp_idx"].long(), batch["interp_w"]
        ckpt = self.cfg["grad_checkpoint"] and self.training and torch.is_grad_enabled()

        def part(fc, xc, nc, lc, ic, wc):
            q = self._embed(fc, xc, lc, kL)
            rel = relative_geometry(xc, nc, batch["tok_x"], batch["tok_n"], ic, batch["tok_spacing"])
            return self.dec_xattn(q, h, ic, torch.log(wc.clamp(min=1e-4)), rel)

        N = feat.shape[1]
        step = max(1, int(self.cfg["dec_chunk"]))
        us = []
        for a in range(0, N, step):
            sl = slice(a, min(N, a + step))
            args = (feat[:, sl], x[:, sl], n[:, sl], logm[:, sl], idx_all[:, sl], w_all[:, sl].to(h.dtype))
            us.append(checkpoint(part, *args, use_reentrant=False) if ckpt else part(*args))
        u = torch.cat(us, dim=1) * mask[..., None].to(h.dtype)
        return dict(u=u, n=n, x=x)

    def _fine_chunk(self, u, n, x, nu, kh, ee, cond):
        """Per-excitation correction at the RWGs of one chunk: (re, im) (B,E,c) of nu_n . [J~_PO(n_n) + dJ~_n] / eta0.
        u (B,c,du), n/x/nu (B,c,3), kh/ee (B,E,3), cond (B,E,cd)."""
        lf, po, t1, t2 = self._incidence(n[:, None], x[:, None], kh[:, :, None, :], ee[:, :, None, :])   # (B,E,c,.)
        g, b = self.fine_film(cond)                                             # (B,E,du)
        z = u[:, None] * (1.0 + g[:, :, None, :]) + b[:, :, None, :]
        out = self.fine_out(self.fine_head(torch.cat([z, lf], dim=-1)))         # (B,E,c,4)
        a_re, a_im = out[..., 0:2], out[..., 2:4]
        if self.cfg["po_residual"]:
            a_re = a_re + 2.0 * torch.stack([(po * t1).sum(-1), (po * t2).sum(-1)], dim=-1)
        tn1, tn2 = (t1 * nu[:, None]).sum(-1), (t2 * nu[:, None]).sum(-1)       # (B,1,c)
        cr = (a_re[..., 0] * tn1 + a_re[..., 1] * tn2) / ETA0
        ci = (a_im[..., 0] * tn1 + a_im[..., 1] * tn2) / ETA0
        return cr, ci

    def _token_currents(self, h, batch, khat, e, pol, kL_emb, ctx=None):
        """Token current envelope for E excitations: returns (Jre, Jim) (B, E, T, 3) in A/m (phase extracted).
        khat, e (B, E, 3); pol (B, E); ctx: context keys (_context_keys) of a context model."""
        c = self.cfg
        n = batch["tok_n"][:, None]                                            # (B,1,T,3)
        kh, ee = khat[:, :, None, :], e[:, :, None, :]
        lf, po, t1, t2 = self._incidence(n, batch["tok_x"][:, None], kh, ee)
        dot = lambda a, b: (a * b).sum(-1)                                      # noqa: E731
        cond = self._exc_cond(khat, e, pol, kL_emb)
        g, b = self.exc_film(cond)                                              # (B,E,D)
        z = h[:, None] * (1.0 + g[:, :, None, :]) + b[:, :, None, :]
        if ctx is not None:
            z = z + self._context_attend(z, lf, khat, e, pol, ctx)
        y = torch.cat([z, lf], dim=-1)
        if c["head_mix_layers"] > 0:
            B_, E_, T_ = y.shape[:3]
            y = self.head_in(y).reshape(B_ * E_, T_, -1)
            m_ = batch["tok_mask"][:, None].expand(B_, E_, T_).reshape(B_ * E_, T_)
            hctx = dict(w=mass_weights(batch["tok_w"], batch["tok_mask"])[:, None].expand(B_, E_, T_).reshape(B_ * E_, T_))
            for blk in self.head_mix:
                y = blk(y, m_, hctx)
            y = y.reshape(B_, E_, T_, -1)
        out = self.head_out(self.head(y))                                       # (B,E,T,4)
        a_re = out[..., 0:2]
        a_im = out[..., 2:4]
        if c["po_residual"] and c["decoder"] == "interp":       # (xattn: PO is evaluated at every RWG instead)
            po2 = 2.0 * torch.stack([dot(po, t1), dot(po, t2)], dim=-1)         # eta0 * J_PO in the local frame
            if c["phase_extraction"]:
                a_re = a_re + po2
            else:   # envelope carries the full phase exp(-jk khat.x): add the PO current with its phase
                k = self.wavenumber(batch).to(po2.dtype)[:, None, None]
                xm = (batch["tok_x"] * batch["L"][:, None, None] + batch["center"][:, None, :]).to(po2.dtype)
                arg = -k * (kh * xm[:, None]).sum(-1)
                a_re = a_re + po2 * torch.cos(arg)[..., None]
                a_im = a_im + po2 * torch.sin(arg)[..., None]
        Jre = (a_re[..., 0:1] * t1 + a_re[..., 1:2] * t2) / ETA0
        Jim = (a_im[..., 0:1] * t1 + a_im[..., 1:2] * t2) / ETA0
        G = None
        M = int(c["enrich_waves"])
        if M:                                                                   # extra waves: (re, im) x 2 + g (2)
            ex = out[..., 4:].reshape(*out.shape[:-1], M, 6)                    # (B,E,T,M,6)
            t1m, t2m = t1[..., None, :], t2[..., None, :]                       # (B,1,T,1,3)
            Jmr = (ex[..., 0:1] * t1m + ex[..., 1:2] * t2m) / ETA0              # (B,E,T,M,3)
            Jmi = (ex[..., 2:3] * t1m + ex[..., 3:4] * t2m) / ETA0
            gq = c["enrich_max"] * torch.tanh(ex[..., 4:6])
            G = (gq[..., 0:1] * t1m + gq[..., 1:2] * t2m, Jmr, Jmi)              # wave vectors (unit k), amplitudes
        return Jre, Jim, G

    # ------------------------------------------------------------------------------------------ fine coefficients
    def _fine_coef_fn(self, Jre, Jim, batch, quad, k, khat, G=None, fine=None, trans=None):
        """coef_fn(a, b) for radiation_vector: coefficients (re, im) (B, E, b-a) of RWGs [a, b). G = (g, J_re, J_im)
        (B,E,T,M,3) each: the extra plane waves of the enriched decoder (None = plain interpolation). fine = dict(u, n, x
        from _fine_context, e, cond (B,E,.)) adds the learned per-RWG part of decoder=xattn."""
        B, E, T, _ = Jre.shape
        Jr = Jre.float().permute(0, 2, 1, 3).reshape(B, T, E * 3)       # the far-field part always runs in fp32/fp64
        Ji = Jim.float().permute(0, 2, 1, 3).reshape(B, T, E * 3)
        ar = torch.arange(B, device=Jre.device)[:, None, None]
        idx_all, w_all = batch["interp_idx"], batch["interp_w"]
        phase = self.cfg["phase_extraction"]

        ckpt_waves = self.cfg["grad_checkpoint"] and torch.is_grad_enabled()
        if G is not None:
            M = G[0].shape[3]
            Gt, Wr, Wi = (t.float().permute(0, 2, 1, 3, 4) for t in G)          # (B,T,E,M,3)
            xt = (batch["tok_x"] * batch["L"][:, None, None] + batch["center"][:, None, :]).float()   # (B,T,3) metres
            kf = k.float()

        def fn(a, b):
            idx = idx_all[:, a:b].long()
            w = w_all[:, a:b, :, None].to(Jr.dtype)
            nu = quad.nu[:, a:b, None, :].to(Jr.dtype)
            outs = []
            for J in (Jr, Ji):
                g = (J[ar, idx] * w).sum(2).reshape(B, b - a, E, 3)             # (B,c,E,3)
                outs.append((g * nu).sum(-1).permute(0, 2, 1))                 # (B,E,c)
            er, ei = outs
            if G is not None:
                args = (quad.mid[:, a:b].float(), idx, w, nu, xt, Gt, Wr, Wi, kf)
                if ckpt_waves:      # the (B,c,K,E,M,3) intermediates are recomputed in backward, not stored
                    dr, di = checkpoint(_enriched_chunk, *args, use_reentrant=False)
                else:
                    dr, di = _enriched_chunk(*args)
                er, ei = er + dr, ei + di
            if fine is not None:
                args = (fine["u"][:, a:b].float(), fine["n"][:, a:b].float(), fine["x"][:, a:b].float(), quad.nu[:, a:b].float(),
                        khat.float(), fine["e"].float(), fine["cond"].float())
                if ckpt_waves:      # the (B,E,c,dec_head_dim) activations are recomputed in backward
                    dr, di = checkpoint(self._fine_chunk, *args, use_reentrant=False)
                else:
                    dr, di = self._fine_chunk(*args)
                er, ei = er + dr, ei + di
            if trans is not None:          # ctx_transfer: + sum_c A_nc r_c(n), A = interpolated token weights
                al = trans["alpha"].float().permute(0, 2, 1, 3)                        # (B,T,E,C)
                A = (al[ar, idx] * w[..., None]).sum(2)                                # (B,c,E,C)
                er = er + torch.einsum("bnec,bcn->ben", A, trans["r_re"][:, :, a:b])
                ei = ei + torch.einsum("bnec,bcn->ben", A, trans["r_im"][:, :, a:b])
            if phase:
                arg = -k.to(er.dtype)[:, None, None] * torch.einsum("bcx,bex->bec", quad.mid[:, a:b].to(er.dtype), khat)
                cs, sn = torch.cos(arg), torch.sin(arg)
                er, ei = er * cs - ei * sn, er * sn + ei * cs
            return er, ei

        return fn

    # ------------------------------------------------------------------------------------------ forward
    def forward(self, batch, return_coefficients: bool = True):
        """Returns dict: F complex (B,K,2), sigma (B,K,2) [m^2], sigma_norm = sigma/lambda^2, and (if the batch has
        coefficient labels) coeff complex (B,Kc,N) for the first Kc excitations (data.py puts them first)."""
        c = self.cfg
        dev = batch["tok_feat"].device
        dtype = batch["tok_feat"].dtype
        B, K = batch["exc_theta"].shape
        k = self.wavenumber(batch)
        rwg = {key: batch[f"rwg_{key}"].long() for key in RWG_KEYS}
        quad = rwg_quadrature(batch["verts"], batch["tris"].long(), rwg, batch["rwg_mask"], c["rule_points"], dtype=dtype)
        ctx = self.context_tokens(batch, quad, k)
        h = self.encode(batch, ctx)
        if ctx is not None:
            ctx = self._context_keys(h, ctx)
        fctx = self._fine_context(batch, h) if c["decoder"] == "xattn" else None
        kL = (k * batch["L"].to(torch.float64)).to(dtype)
        kL_emb = self.freq(kL)
        tr = self._transfer_setup(h, batch, quad, k, kL_emb, ctx) if (ctx is not None and c["ctx_transfer"]) else None
        theta, phi = torch.deg2rad(batch["exc_theta"].to(dtype)), torch.deg2rad(batch["exc_phi"].to(dtype))
        khat_all, e_all = incident_vectors(theta, phi, batch["exc_pol"])
        N, Q = quad.pts.shape[1], quad.pts.shape[2]
        kc = int(batch["coef_re"].shape[1]) if (return_coefficients and "coef_re" in batch) else 0
        ck = int(batch["interp_idx"].shape[2])
        ckpt = c["grad_checkpoint"] and self.training and torch.is_grad_enabled()
        Fs, coeff = [], None
        ech = max(int(c["exc_chunk"]), kc)
        for s0 in range(0, K, ech):
            sl = slice(s0, min(K, s0 + ech))
            kh, ee, pl = khat_all[:, sl], e_all[:, sl], batch["exc_pol"][:, sl]
            E = kh.shape[1]
            if ckpt:
                Jre, Jim, G = checkpoint(self._token_currents, h, batch, kh, ee, pl, kL_emb, ctx, use_reentrant=False)
            else:
                Jre, Jim, G = self._token_currents(h, batch, kh, ee, pl, kL_emb, ctx)
            fine = None if fctx is None else dict(fctx, e=ee, cond=self._exc_cond(kh, ee, pl, kL_emb))
            trans = None if tr is None else dict(tr, alpha=self._transfer_alpha(h, batch, kh, ee, pl, ctx, tr))
            fn = self._fine_coef_fn(Jre, Jim, batch, quad, k, kh, G, fine, trans)
            store = []
            if s0 == 0 and kc > 0:
                def capture(a, b, _fn=fn, _store=store):
                    r = _fn(a, b)
                    _store.append((r[0][:, :kc], r[1][:, :kc]))
                    return r
                cfn = capture
            else:
                cfn = fn
            per = max(Q, 6 * ck, 24 * ck * int(c["enrich_waves"]), 3 * int(c["dec_head_dim"]) if fctx is not None else 0)
            chunk = c["fine_chunk"] or max(64, DEFAULT_ELEMENTS // max(1, B * E * per))
            rh, _, _ = sph_vectors(theta[:, sl], phi[:, sl])
            with torch.autocast(device_type=dev.type, enabled=False):
                nvec = radiation_vector(cfn, quad, k.to(dtype), rh.float(), chunk, c["grad_checkpoint"])
                Fs.append(far_field_from_radiation(nvec, quad, k, theta[:, sl], phi[:, sl]))
            if store:
                coeff = torch.complex(torch.cat([a for a, _ in store], dim=-1), torch.cat([b for _, b in store], dim=-1))
        F = torch.cat(Fs, dim=1)
        Fc = F.to(torch.complex64) if dtype == torch.float32 else F
        sigma = 4.0 * math.pi * (Fc.real ** 2 + Fc.imag ** 2)
        lam2 = (2.0 * math.pi / k).to(sigma.dtype) ** 2
        out = {"F": Fc, "sigma": sigma, "sigma_norm": sigma / lam2[:, None, None]}
        if coeff is not None:
            out["coeff"] = coeff
        return out

    @torch.no_grad()
    def predict_coefficients(self, batch, chunk_exc: int = 8):
        """Fine RWG coefficients (B, K, N) complex64 on the CPU for all excitations of the batch (export_guess)."""
        dtype = batch["tok_feat"].dtype
        k = self.wavenumber(batch)
        rwg = {key: batch[f"rwg_{key}"].long() for key in RWG_KEYS}
        quad = rwg_quadrature(batch["verts"], batch["tris"].long(), rwg, batch["rwg_mask"], self.cfg["rule_points"], dtype=dtype)
        ctx = self.context_tokens(batch, quad, k)
        h = self.encode(batch, ctx)
        if ctx is not None:
            ctx = self._context_keys(h, ctx)
        fctx = self._fine_context(batch, h) if self.cfg["decoder"] == "xattn" else None
        kL_emb = self.freq((k * batch["L"].to(torch.float64)).to(dtype))
        tr = self._transfer_setup(h, batch, quad, k, kL_emb, ctx) if (ctx is not None and self.cfg["ctx_transfer"]) else None
        theta, phi = torch.deg2rad(batch["exc_theta"].to(dtype)), torch.deg2rad(batch["exc_phi"].to(dtype))
        khat_all, e_all = incident_vectors(theta, phi, batch["exc_pol"])
        B, K = theta.shape
        N = quad.pts.shape[1]
        res = torch.zeros(B, K, N, dtype=torch.complex64)
        for s0 in range(0, K, chunk_exc):
            sl = slice(s0, min(K, s0 + chunk_exc))
            kh, ee = khat_all[:, sl], e_all[:, sl]
            pl = batch["exc_pol"][:, sl]
            Jre, Jim, G = self._token_currents(h, batch, kh, ee, pl, kL_emb, ctx)
            fine = None if fctx is None else dict(fctx, e=ee, cond=self._exc_cond(kh, ee, pl, kL_emb))
            trans = None if tr is None else dict(tr, alpha=self._transfer_alpha(h, batch, kh, ee, pl, ctx, tr))
            fn = self._fine_coef_fn(Jre, Jim, batch, quad, k, kh, G, fine, trans)
            per = max(24, 3 * int(self.cfg["dec_head_dim"]) if fctx is not None else 0)
            step = max(1024, DEFAULT_ELEMENTS // max(1, B * kh.shape[1] * per))
            for a in range(0, N, step):
                b = min(N, a + step)
                cr, ci = fn(a, b)
                res[:, sl, a:b] = torch.complex(cr, ci).cpu()
        return res
