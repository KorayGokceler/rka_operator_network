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
"""
from __future__ import annotations

import math
from copy import deepcopy
from types import SimpleNamespace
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
from .decoder import AnchorReadout, GeometryPool, LocalCrossAttention, relative_geometry
from .features import FEATURE_NAMES
from .rwg import RWG_KEYS, rwg_frame, rwg_quadrature

DEFAULT_MODEL = dict(
    dim=128, n_blocks=3, n_heads=4, dropout=0.0,
    rff_dim=64, rff_body_scales=[0.1, 0.3, 1.0], rff_lambda_scales=[0.5, 2.0],   # unit: L (body) / wavelength
    head_dim=128, head_layers=2, cond_dim=64,
    freq_terms=6,                    # sin/cos(2^i/2 log kL) terms of the frequency embedding (3: smoother between trained kL)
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
    # GPU efficiency (docs/research/gpu-efficiency.md; numerically equivalent, defaults off):
    # fused_head: FiLM + concat + first Linear of the excitation head as one (T,D) x (D, E*H) matmul per design
    #   (W diag(1+g) h + W b + W_lf lf), never materialising the (B,E,T,D) FiLM output and its concat copy
    # compile: torch.compile (dynamic shapes) of the far-field chunk kernel, the head MLP and the trunk blocks
    # fused_mp: local message passing with per-node projections and Linear-after-mean (layers.LocalMessagePassing)
    fused_head=False, fused_mp=False, compile=False,
)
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


def film_linear(lin: nn.Linear, h: torch.Tensor, g: torch.Tensor, b: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
    """lin(cat([h * (1 + g) + b, extra], -1)) for h (B,P,D) shared by E excitations with FiLM (g, b) (B,E,D) and
    per-excitation extra features (B,E,P,X) -> (B,E,P,H), computed as one bmm h (B,P,D) @ [(1+g_e) * W_h^T]_e
    (B,D,E*H) + (W_h b_e + bias) + W_x extra. Exact algebra; saves the (B,E,P,D) and (B,E,P,D+X) intermediates
    (and their activation memory in backward)."""
    B, P, D = h.shape
    E = g.shape[1]
    W = lin.weight
    H = W.shape[0]
    wz, wx = W[:, :D], W[:, D:]
    weff = (1.0 + g)[..., None] * wz.t()                                       # (B,E,D,H)
    y = torch.bmm(h, weff.permute(0, 2, 1, 3).reshape(B, D, E * H)).view(B, P, E, H).permute(0, 2, 1, 3)
    const = torch.nn.functional.linear(b, wz, lin.bias)                          # (B,E,H)
    return y + const[:, :, None, :] + torch.nn.functional.linear(extra, wx)


def _amp_state(device_type: str):
    """(enabled, dtype) of the autocast context the forward pass runs in (re-entered by the per-RWG learned decoder
    inside the fp32 far-field section)."""
    try:
        return torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type)
    except (TypeError, AttributeError):                                        # older torch
        return (torch.is_autocast_enabled() if device_type == "cuda" else torch.is_autocast_cpu_enabled(),
                torch.get_autocast_gpu_dtype() if device_type == "cuda" else torch.get_autocast_cpu_dtype())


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
        self.freq = FrequencyEmbedding(D, int(c["freq_terms"]))
        if c["backbone"] not in BACKBONES:
            raise ValueError(f"unknown backbone {c['backbone']!r} (choices: {BACKBONES})")
        if c["backbone"] == "galerkin":
            self.blocks = nn.ModuleList([MassAwareBlock(D, c["n_heads"], c["dropout"]) for _ in range(c["n_blocks"])])
        else:
            self.blocks = nn.ModuleList([MixerBlock(D, make_mixer(c["backbone"], D, c["n_heads"], c["dropout"], c), c["dropout"])
                                         for _ in range(c["n_blocks"])])
        self.mps = nn.ModuleList([LocalMessagePassing(D, c["dropout"], bool(c["fused_mp"])) for _ in range(c["n_blocks"])]) \
            if c["local_mp"] else None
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
        if c["decoder"] not in ("interp", "xattn", "anchored"):
            raise ValueError(f"unknown decoder {c['decoder']!r} (choices: interp, xattn, anchored)")
        if c["decoder"] != "interp":
            if not c["phase_extraction"]:
                raise ValueError("learned decoder needs phase_extraction=true")
            du, Hf = int(c["dec_dim"]), int(c["dec_head_dim"])
            self.dec_xattn = LocalCrossAttention(D, du, int(c["dec_heads"]), 5, c["dropout"])
            if c["decoder"] == "anchored":
                if c["backbone"] != "anchor":
                    raise ValueError("decoder=anchored requires backbone=anchor")
                self.pool = GeometryPool(len(FEATURE_NAMES), D)
                self.readout = AnchorReadout(D, du, int(c["dec_heads"]), c["rope"])
            self.fine_film = FiLM(cd, du)
            self.fine_head = nn.Sequential(nn.Linear(du + 11, Hf), nn.GELU(), nn.Linear(Hf, Hf), nn.GELU())
            self.fine_out = nn.Linear(Hf, 4)
            nn.init.zeros_(self.fine_out.weight)
            nn.init.zeros_(self.fine_out.bias)
        self._amp = (False, torch.bfloat16)
        self._ff_kernel = None                      # far-field chunk kernel (None = farfield._chunk_nvec)
        self._head_compiled = None
        if c["compile"]:
            self._compile_parts()

    def _compile_parts(self) -> None:
        """model.compile: torch.compile the elementwise-heavy pure-tensor parts (dynamic shapes: N and T vary per
        design). The far-field kernel (phase -> cos/sin -> complex product -> weighted sum) fuses into one kernel
        instead of ~8 passes over B*E*chunk*Q elements (CPU inductor: 3.3x on fwd+bwd). Compilation takes ~1 min per
        part on first use."""
        from .farfield import _chunk_nvec
        self._ff_kernel = torch.compile(_chunk_nvec, dynamic=True)
        self._head_compiled = torch.compile(self._head_mlp_eager, dynamic=True)
        for blk in self.blocks:
            blk.compile(dynamic=True)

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
        logm (B,P) at k*L (B,) -> (B,P,D). Shared by the tokens and (learned decoders) the queries of all RWGs."""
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

    def _anchors(self, batch, w):
        x = batch["tok_x"]
        A = int(self.cfg["n_anchors"])
        pre = None
        if "anchor_idx" in batch and batch["anchor_idx"].shape[1] == A and A < x.shape[1]:
            pre = (batch["anchor_idx"], batch["anchor_valid"], batch["anchor_mass"])
        return anchor_context(x, w, batch["tok_mask"], A, pre)

    def encode(self, batch) -> torch.Tensor:
        """Trunk embedding h (B, T, D): once per (design, frequency)."""
        k = self.wavenumber(batch)
        kL = (k * batch["L"].to(torch.float64)).to(torch.float32)              # (B,)
        feat, x, mask = batch["tok_feat"], batch["tok_x"], batch["tok_mask"]
        logm = torch.log(batch["tok_w"].clamp(min=1e-9) * mask.sum(1, keepdim=True))
        h = self._embed(feat, x, logm, kL) * mask.unsqueeze(-1).to(feat.dtype)
        cond = self.freq(kL)
        w = mass_weights(batch["tok_w"], mask)
        ckpt = self.cfg["grad_checkpoint"] and self.training and torch.is_grad_enabled()
        if self.cfg["backbone"] == "galerkin":
            ctx = w
        else:
            ctx = dict(w=w, x=x)
            if self.cfg["backbone"] == "anchor":
                ctx.update(self._anchors(batch, w))
                if self.cfg["decoder"] == "anchored":
                    h = h + self.pool(batch, _IDX["sqrtSupport"], max(1, int(self.cfg["dec_chunk"])), ckpt)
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
        """Per-RWG embedding u (B,N,dec_dim) by local and optional anchor attention, plus the
        RWG normals and positions/L. Once per (design, frequency); chunked over the RWGs."""
        if "rwg_feat" not in batch:
            raise KeyError("learned decoder needs the per-RWG features: set data.fine_features=true")
        feat = batch["rwg_feat"].to(h.dtype)
        mask = batch["rwg_mask"]
        k = self.wavenumber(batch)
        kL = (k * batch["L"].to(torch.float64)).to(torch.float32)
        x = torch.stack([feat[..., _IDX[a]] for a in "xyz"], dim=-1)
        n = torch.stack([feat[..., _IDX["n" + a]] for a in "xyz"], dim=-1)
        sup = feat[..., _IDX["sqrtSupport"]].square() * mask.to(feat.dtype)
        # Keep normalization independent of which RWGs are being decoded.
        scale = batch.get("support_scale")
        if scale is None:
            scale = mask.sum(1, keepdim=True) / sup.sum(1, keepdim=True).clamp(min=1e-12)
        logm = torch.log(sup.clamp(min=1e-12) * scale)
        idx_all, w_all = batch["interp_idx"].long(), batch["interp_w"]
        ckpt = self.cfg["grad_checkpoint"] and self.training and torch.is_grad_enabled()

        if self.cfg["decoder"] == "anchored":
            w = mass_weights(batch["tok_w"], batch["tok_mask"])
            bank = self.readout.bank(h, self._anchors(batch, w))
        else:
            bank = None

        def part(fc, xc, nc, lc, ic, wc):
            q = self._embed(fc, xc, lc, kL)
            rel = relative_geometry(xc, nc, batch["tok_x"], batch["tok_n"], ic, batch["tok_spacing"])
            local = self.dec_xattn(q, h, ic, torch.log(wc.clamp(min=1e-4)), rel)
            return self.readout(local, xc, bank) if bank is not None else local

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
        amp, amp_dtype = self._amp            # the MLP may run in bf16/fp16; geometry and output stay fp32
        with torch.autocast(device_type=u.device.type, dtype=amp_dtype, enabled=amp):
            g, b = self.fine_film(cond)                                         # (B,E,du)
            if self.cfg["fused_head"]:
                out = self.fine_out(self.fine_head[1:](film_linear(self.fine_head[0], u, g, b, lf)))
            else:
                z = u[:, None] * (1.0 + g[:, :, None, :]) + b[:, :, None, :]
                out = self.fine_out(self.fine_head(torch.cat([z, lf], dim=-1)))     # (B,E,c,4)
        out = out.float()
        a_re, a_im = out[..., 0:2], out[..., 2:4]
        if self.cfg["po_residual"]:
            a_re = a_re + 2.0 * torch.stack([(po * t1).sum(-1), (po * t2).sum(-1)], dim=-1)
        tn1, tn2 = (t1 * nu[:, None]).sum(-1), (t2 * nu[:, None]).sum(-1)       # (B,1,c)
        cr = (a_re[..., 0] * tn1 + a_re[..., 1] * tn2) / ETA0
        ci = (a_im[..., 0] * tn1 + a_im[..., 1] * tn2) / ETA0
        return cr, ci

    def _head_mlp_eager(self, y, skip_first: bool = False):
        """head_out(head(y)); skip_first: y is already the output of head[0] (fused_head)."""
        return self.head_out((self.head[1:] if skip_first else self.head)(y))

    def _token_currents(self, h, batch, khat, e, pol, kL_emb):
        """Token current envelope for E excitations: returns (Jre, Jim) (B, E, T, 3) in A/m (phase extracted).
        khat, e (B, E, 3); pol (B, E)."""
        c = self.cfg
        n = batch["tok_n"][:, None]                                            # (B,1,T,3)
        kh, ee = khat[:, :, None, :], e[:, :, None, :]
        lf, po, t1, t2 = self._incidence(n, batch["tok_x"][:, None], kh, ee)
        dot = lambda a, b: (a * b).sum(-1)                                      # noqa: E731
        cond = self._exc_cond(khat, e, pol, kL_emb)
        g, b = self.exc_film(cond)                                              # (B,E,D)
        first = self.head_in if c["head_mix_layers"] > 0 else (self.head[0] if len(self.head) else None)
        fused = bool(c["fused_head"]) and first is not None
        if fused:       # y = first(cat([FiLM(h), lf])) without the (B,E,T,D) intermediates
            y = film_linear(first, h, g, b, lf)
        else:
            z = h[:, None] * (1.0 + g[:, :, None, :]) + b[:, :, None, :]
            y = torch.cat([z, lf], dim=-1)
        if c["head_mix_layers"] > 0:
            B_, E_, T_ = y.shape[:3]
            y = (y if fused else self.head_in(y)).reshape(B_ * E_, T_, -1)
            m_ = batch["tok_mask"][:, None].expand(B_, E_, T_).reshape(B_ * E_, T_)
            hctx = dict(w=mass_weights(batch["tok_w"], batch["tok_mask"])[:, None].expand(B_, E_, T_).reshape(B_ * E_, T_))
            for blk in self.head_mix:
                y = blk(y, m_, hctx)
            y = y.reshape(B_, E_, T_, -1)
            fused = False                                                       # head_in done; run the full head
        out = (self._head_compiled or self._head_mlp_eager)(y, fused)          # (B,E,T,4)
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
    def _fine_coef_fn(self, Jre, Jim, batch, quad, k, khat, G=None, fine=None):
        """coef_fn(a, b) for radiation_vector: coefficients (re, im) (B, E, b-a) of RWGs [a, b). G = (g, J_re, J_im)
        (B,E,T,M,3) each: the extra plane waves of the enriched decoder (None = plain interpolation). fine = dict(u, n, x
        from _fine_context, e, cond (B,E,.)) adds the learned per-RWG part of xattn and anchored."""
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
            with torch.autocast(device_type=Jr.device.type, enabled=False):    # phases k r ~ 1e2 rad: fp32 only
                return fn32(a, b)

        def fn32(a, b):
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
        self._amp = _amp_state(dev.type)
        h = self.encode(batch)
        fctx = self._fine_context(batch, h) if c["decoder"] != "interp" else None
        B, K = batch["exc_theta"].shape
        k = self.wavenumber(batch)
        kL = (k * batch["L"].to(torch.float64)).to(dtype)
        kL_emb = self.freq(kL)
        theta, phi = torch.deg2rad(batch["exc_theta"].to(dtype)), torch.deg2rad(batch["exc_phi"].to(dtype))
        khat_all, e_all = incident_vectors(theta, phi, batch["exc_pol"])
        rwg = {key: batch[f"rwg_{key}"].long() for key in RWG_KEYS}
        quad = rwg_quadrature(batch["verts"], batch["tris"].long(), rwg, batch["rwg_mask"], c["rule_points"], dtype=dtype)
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
                Jre, Jim, G = checkpoint(self._token_currents, h, batch, kh, ee, pl, kL_emb, use_reentrant=False)
            else:
                Jre, Jim, G = self._token_currents(h, batch, kh, ee, pl, kL_emb)
            fine = None if fctx is None else dict(fctx, e=ee, cond=self._exc_cond(kh, ee, pl, kL_emb))
            fn = self._fine_coef_fn(Jre, Jim, batch, quad, k, kh, G, fine)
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
                nvec = radiation_vector(cfn, quad, k.to(dtype), rh.float(), chunk, c["grad_checkpoint"], self._ff_kernel)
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

    def current_coefficients(self, batch, query_idx=None, chunk_exc=None, to_cpu=False):
        """Differentiable current-only path. Queries read the same fixed geometry as full forward.

        query_idx: optional [B, S] indices in the padded RWG axis.
        No radiation quadrature or field computation is needed, even for validation.
        """
        dtype = batch["tok_feat"].dtype
        self._amp = _amp_state(batch["tok_feat"].device.type)
        h = self.encode(batch)
        if query_idx is not None:
            ar = torch.arange(h.shape[0], device=h.device)[:, None]
            batch = dict(batch)
            if "rwg_feat" in batch:
                sup = batch["rwg_feat"][..., _IDX["sqrtSupport"]].square() * batch["rwg_mask"]
                batch["support_scale"] = batch["rwg_mask"].sum(1, keepdim=True) / sup.sum(1, keepdim=True).clamp_min(1e-12)
            for key in ("interp_idx", "interp_w", "rwg_feat", "rwg_mask", "rwg_edge_v0", "rwg_edge_v1", "rwg_vert_plus"):
                if key in batch:
                    batch[key] = batch[key][ar, query_idx]
        fctx = self._fine_context(batch, h) if self.cfg["decoder"] != "interp" else None
        k = self.wavenumber(batch)
        kL_emb = self.freq((k * batch["L"].to(torch.float64)).to(dtype))
        theta, phi = torch.deg2rad(batch["exc_theta"].to(dtype)), torch.deg2rad(batch["exc_phi"].to(dtype))
        khat_all, e_all = incident_vectors(theta, phi, batch["exc_pol"])
        rwg = {key: batch[f"rwg_{key}"].long() for key in ("edge_v0", "edge_v1", "vert_plus")}
        mid, nu, _ = rwg_frame(batch["verts"], rwg)
        frame = SimpleNamespace(mid=mid.to(dtype), nu=nu.to(dtype))
        B, K = theta.shape
        N = mid.shape[1]
        res = torch.empty(B, K, N, dtype=torch.complex64, device="cpu" if to_cpu else h.device)
        chunk_exc = chunk_exc or int(self.cfg["exc_chunk"])
        ckpt = self.cfg["grad_checkpoint"] and self.training and torch.is_grad_enabled()
        for s0 in range(0, K, chunk_exc):
            sl = slice(s0, min(K, s0 + chunk_exc))
            kh, ee, pl = khat_all[:, sl], e_all[:, sl], batch["exc_pol"][:, sl]
            args = h, batch, kh, ee, pl, kL_emb
            if ckpt:
                Jre, Jim, G = checkpoint(self._token_currents, *args, use_reentrant=False)
            else:
                Jre, Jim, G = self._token_currents(*args)
            fine = None if fctx is None else dict(fctx, e=ee, cond=self._exc_cond(kh, ee, pl, kL_emb))
            fn = self._fine_coef_fn(Jre, Jim, batch, frame, k, kh, G, fine)
            per = max(24, 3 * int(self.cfg["dec_head_dim"]) if fctx is not None else 0)
            step = self.cfg["fine_chunk"] or max(64, DEFAULT_ELEMENTS // max(1, B * kh.shape[1] * per))
            for a in range(0, N, step):
                b = min(N, a + step)
                cr, ci = fn(a, b)
                res[:, sl, a:b] = torch.complex(cr, ci)
        return res

    @torch.no_grad()
    def predict_coefficients(self, batch, chunk_exc: int = 8):
        """Fine RWG coefficients (B, K, N) complex64 on the CPU for all excitations of the batch."""
        return self.current_coefficients(batch, chunk_exc=chunk_exc, to_cpu=True)
