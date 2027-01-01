"""Alternative token mixers for the trunk and the excitation head (docs/arsiv/SURROGATE_RESEARCH.md).

All mixers see the same inputs: tokens h [B, T, D], a validity mask [B, T] and quadrature (mass) weights w [B, T]
(sum w = 1 over the valid tokens, = surface share of the token). Every global reduction over tokens is weighted with
w, so a mixer approximates a surface integral and does not depend on how densely the surface was sampled.

    galerkin    : layers.LinearAttention (ELU+1 kernel, mass-aware)                   O(T D^2)     -- the phase-0 model
    transolver  : SliceAttention, Transolver / Transolver++ physics attention          O(T M D)
                  (Wu et al. ICML 2024; Luo et al. ICML 2025): tokens are softly assigned to M learned "physical
                  states" (slices) with a per-token adaptive temperature, the M slice tokens exchange information with
                  full softmax attention, and the result is scattered back with the same assignment.
    anchor      : AnchorAttention, AB-UPT anchor attention (Alkin et al. 2025): A anchor tokens (farthest-point
                  subset of the tokens) are the keys/values, every token is a query; softmax with log-mass bias (the
                  anchors carry the mass of their Voronoi cells), optional 3-D rotary position encoding so the
                  attention scores can depend on x_i - x_j (Green's-function-like coupling).       O(T A D)

`MixerBlock` wraps any of them in the pre-LN residual block (+ FiLM on both LayerNorm outputs) used by the trunk.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import gather_rows

BACKBONES = ("galerkin", "transolver", "anchor")


# ------------------------------------------------------------------------------------------------ geometry helpers
@torch.no_grad()
def batched_fps(x: torch.Tensor, mask: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Farthest-point sampling of n of the valid points of every batch item. x [B, T, 3], mask [B, T] ->
    idx [B, n] (long), valid [B, n] (False where an item has fewer than n valid points; those slots repeat a point).
    Deterministic: starts from the valid point farthest from the item's centroid."""
    B, T, _ = x.shape
    xf = x.float()
    m = mask.bool()
    cnt = m.sum(1).clamp(min=1)
    cen = (xf * m[..., None]).sum(1) / cnt[:, None]
    d0 = ((xf - cen[:, None]) ** 2).sum(-1).masked_fill(~m, -1.0)
    cur = d0.argmax(1)
    dist = torch.full((B, T), float("inf"), device=x.device).masked_fill(~m, -1.0)
    ar = torch.arange(B, device=x.device)
    idx = torch.empty(B, n, dtype=torch.long, device=x.device)
    for a in range(n):
        idx[:, a] = cur
        d = ((xf - xf[ar, cur][:, None]) ** 2).sum(-1)
        dist = torch.minimum(dist, d).masked_fill(~m, -1.0)
        cur = dist.argmax(1)
    valid = torch.arange(n, device=x.device)[None] < m.sum(1)[:, None]
    return idx, valid


def precompute_anchors(tok_x, tok_w, n_anchors: int):
    """Per-design anchors for the data pipeline (numpy in, numpy out): (idx (A,) i64, valid (A,) bool, mass (A,) f32)
    with exactly the computation of `anchor_context` (same FPS start and tie breaking), or None if A >= T (then every
    token is an anchor and nothing needs precomputing)."""
    x = torch.as_tensor(tok_x, dtype=torch.float32)[None]
    T = x.shape[1]
    if n_anchors >= T:
        return None
    mask = torch.ones(1, T, dtype=torch.bool)
    w = torch.as_tensor(tok_w, dtype=torch.float32)[None]
    w = w / w.sum().clamp(min=1e-30)
    idx = torch.from_numpy(fps_indices(x[0].numpy(), int(n_anchors)))[None]
    valid = torch.ones(1, int(n_anchors), dtype=torch.bool)
    mass = anchor_mass(x, w, mask, idx, valid)
    return idx[0].numpy(), valid[0].numpy(), mass[0].numpy().astype("float32")


def fps_indices(x, n: int):
    """batched_fps of one point set (T, 3) float32 on the CPU for many anchors. No point is farther from the chosen set
    than the newest anchor was, so only the points inside that radius can change: ~1 s for 16k of 65k points
    instead of ~25 s."""
    import numpy as np
    from scipy.spatial import cKDTree
    tree = cKDTree(x)
    cur = int((((x - torch.from_numpy(x).sum(0).numpy() / np.float32(len(x))) ** 2).sum(-1)).argmax())
    dist = np.full(len(x), np.inf, np.float32)
    idx = np.empty(n, np.int64)
    for a in range(n):
        idx[a] = cur
        r2 = dist[cur]
        near = slice(None) if a == 0 else \
            np.asarray(tree.query_ball_point(x[cur], float(r2) ** 0.5 * 1.001 + 1e-12), np.int64)
        dist[near] = np.minimum(dist[near], ((x[near] - x[cur]) ** 2).sum(-1))
        cur = int(dist.argmax())
    return idx


@torch.no_grad()
def anchor_mass(x: torch.Tensor, w: torch.Tensor, mask: torch.Tensor, idx: torch.Tensor, valid: torch.Tensor,
                chunk: int = 4096) -> torch.Tensor:
    """Mass of the Voronoi cell of every anchor: sum of the token weights w [B, T] whose nearest (valid) anchor it is.
    Returns [B, A] (0 for invalid anchors); sums to sum(w * mask)."""
    B, T, _ = x.shape
    ar = torch.arange(B, device=x.device)[:, None]
    xa = x[ar, idx].float()                                                   # [B, A, 3]
    big = torch.zeros_like(valid, dtype=torch.float32).masked_fill(~valid, 1e30)
    out = torch.zeros(B, idx.shape[1], device=x.device, dtype=torch.float32)
    for s in range(0, T, chunk):
        d = torch.cdist(x[:, s:s + chunk].float(), xa) + big[:, None]
        near = d.argmin(-1)                                                  # [B, c]
        out.scatter_add_(1, near, (w[:, s:s + chunk] * mask[:, s:s + chunk]).float())
    return out


class Rope3d(nn.Module):
    """3-D rotary position encoding (Su et al. 2021, axial variant used by AB-UPT). The first 6 * n_freq channels of
    every head are rotated pairwise by angles omega_f * x_axis, omega_f log-spaced between 2 pi / l_max and
    2 pi / l_min (lengths in the unit of x, here the body size L); the remaining channels are left untouched. After
    rotation q_i . k_j depends on x_i - x_j only through cos/sin(omega (x_i - x_j))."""

    def __init__(self, head_dim: int, l_min: float = 0.01, l_max: float = 2.0):
        super().__init__()
        self.n_freq = head_dim // 6
        if self.n_freq == 0:
            raise ValueError(f"rope needs head_dim >= 6, got {head_dim}")
        om = 2.0 * math.pi / torch.logspace(math.log10(l_max), math.log10(l_min), self.n_freq)
        self.register_buffer("om", om.float())

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """t [B, h, N, hd], x [B, N, 3] -> rotated t."""
        nf = self.n_freq
        r = 6 * nf
        ang = (x[..., None] * self.om.to(x.dtype)).reshape(x.shape[0], 1, x.shape[1], 3 * nf)       # [B,1,N,3nf]
        cos, sin = torch.cos(ang).to(t.dtype), torch.sin(ang).to(t.dtype)
        a, b = t[..., 0:r:2], t[..., 1:r:2]
        rot = torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)
        return torch.cat([rot, t[..., r:]], dim=-1)


# ------------------------------------------------------------------------------------------------ mixers
class SliceAttention(nn.Module):
    """Transolver++ physics attention with mass-weighted slice aggregation.

        s_i   = softmax_m( W_s f_i / tau_i ),  tau_i = tau_0 + softplus-free linear(f_i)  (local adaptive temperature)
        z_m   = sum_i w_i s_im v_i / sum_i w_i s_im          (slice tokens: weighted means of physical states)
        z'    = MHA(z)                                       (full softmax attention among the M slices)
        out_i = sum_m s_im z'_m                              (deslice with the same assignment)
    per head (f, v: head_dim channels). Cost O(T M D)."""

    def __init__(self, dim: int, n_heads: int, n_slices: int = 32, dropout: float = 0.0, adaptive_temp: bool = True):
        super().__init__()
        self.h, self.hd, self.M = n_heads, dim // n_heads, n_slices
        self.in_f = nn.Linear(dim, dim)
        self.in_v = nn.Linear(dim, dim)
        self.slice = nn.Linear(self.hd, n_slices)
        nn.init.orthogonal_(self.slice.weight)
        self.tau0 = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.5))
        self.ada = nn.Linear(self.hd, 1) if adaptive_temp else None
        if self.ada is not None:
            nn.init.zeros_(self.ada.weight)
            nn.init.zeros_(self.ada.bias)
        self.qkv = nn.Linear(self.hd, 3 * self.hd, bias=False)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, ctx: dict) -> torch.Tensor:
        B, T, D = x.shape
        w = ctx["w"]
        f = self.in_f(x).view(B, T, self.h, self.hd).transpose(1, 2)                       # [B,h,T,hd]
        v = self.in_v(x).view(B, T, self.h, self.hd).transpose(1, 2)
        tau = self.tau0 + (self.ada(f) if self.ada is not None else 0.0)
        s = torch.softmax(self.slice(f) / tau.clamp(min=0.05), dim=-1)                      # [B,h,T,M]
        s = s * mask[:, None, :, None].to(s.dtype)
        sw = s.float() * w[:, None, :, None].float()             # fp32: s*w ~ 1/(M T) underflows in fp16
        z = (torch.einsum("bhtm,bhtd->bhmd", sw, v.float()) / (sw.sum(2)[..., None] + 1e-12)).to(v.dtype)   # [B,h,M,hd]
        q, k, vv = self.qkv(z).chunk(3, dim=-1)
        z = F.scaled_dot_product_attention(q, k, vv)
        o = torch.einsum("bhmd,bhtm->bhtd", z, s).transpose(1, 2).reshape(B, T, D)
        return self.drop(self.out(o))


class AnchorAttention(nn.Module):
    """AB-UPT anchor attention: queries = all tokens, keys/values = the anchor tokens ctx['anchor_idx'] [B, A];
    logits + log(anchor mass) (mesh-independent quadrature), invalid anchors masked; optional 3-D RoPE."""

    def __init__(self, dim: int, n_heads: int, dropout: float = 0.0, rope: bool = True, flash: bool = False):
        super().__init__()
        self.h, self.hd, self.flash = n_heads, dim // n_heads, flash
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)
        self.rope = Rope3d(self.hd) if rope else None
        self.drop = nn.Dropout(dropout)
        self.p = dropout

    def forward(self, x: torch.Tensor, mask: torch.Tensor, ctx: dict) -> torch.Tensor:
        xa = gather_rows(x, ctx["anchor_idx"])                                             # [B,A,D]
        k, v = self.anchor_kv(xa, ctx["anchor_x"])
        return self.cross(x, ctx["x"], k, v, ctx["anchor_logw"])

    def anchor_kv(self, xa: torch.Tensor, anchor_x: torch.Tensor):
        """Keys / values (B, h, A, hd) of the (normalised) anchor inputs xa [B, A, D] at positions anchor_x [B, A, 3]
        (RoPE applied to the keys)."""
        B, A, _ = xa.shape
        k, v = self.kv(xa).view(B, A, 2, self.h, self.hd).permute(2, 0, 3, 1, 4)
        if self.rope is not None:
            k = self.rope(k, anchor_x)
        return k, v

    def cross(self, xq: torch.Tensor, pos_q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              anchor_logw: torch.Tensor) -> torch.Tensor:
        """Attention of arbitrary query points xq [B, Q, D] at positions pos_q [B, Q, 3] to the anchors (k, v from
        anchor_kv; anchor_logw [B, A] log-mass bias, -inf = invalid anchor). Every query row is independent of the
        others (the AB-UPT query path: queries never attend to each other, so chunking them is exact)."""
        B, Q, D = xq.shape
        q = self.q(xq).view(B, Q, self.h, self.hd).transpose(1, 2)
        if self.rope is not None:
            q = self.rope(q, pos_q)
        p = self.p if self.training else 0.0
        if self.flash:
            # the log-mass bias as one more feature, q' = [q, sqrt(hd)], k' = [k, log w]: q'.k' / sqrt(hd) = q.k / sqrt(hd)
            # + log w. Without a mask SDPA can take the flash kernel on GPU. Padded to a multiple of 8 for that kernel;
            # an invalid anchor (-inf) becomes -1e4, weight 0.
            pad = 8 - self.hd % 8
            lw = anchor_logw.clamp(min=-1e4).to(k.dtype)[:, None, :, None].expand(B, self.h, -1, 1)
            k = torch.cat([k, lw, k.new_zeros(*k.shape[:3], pad - 1)], dim=-1)
            v = F.pad(v, (0, pad))
            q = torch.cat([q, q.new_full((*q.shape[:3], 1), math.sqrt(self.hd)), q.new_zeros(*q.shape[:3], pad - 1)], dim=-1)
            o = F.scaled_dot_product_attention(q, k, v, dropout_p=p, scale=1.0 / math.sqrt(self.hd))[..., :self.hd]
        else:                                     # float bias: SDPA picks the memory-efficient kernel on GPU
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=anchor_logw[:, None, None, :].to(q.dtype), dropout_p=p)
        return self.drop(self.out(o.transpose(1, 2).reshape(B, Q, D)))


class MixerBlock(nn.Module):
    """Pre-LN residual block x += Mixer(LN x); x += FFN(LN x) with optional FiLM (gamma, beta) [B, 1, D] pairs on the
    two LayerNorm outputs (same contract as layers.MassAwareBlock)."""

    def __init__(self, dim: int, mixer: nn.Module, dropout: float = 0.0, ffn_mult: int = 4):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.mixer = mixer
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_mult * dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ffn_mult * dim, dim), nn.Dropout(dropout))

    def forward(self, x, mask, ctx, film=None):
        return self.ffn_part(self.attn_part(x, mask, ctx, film), mask, film)

    def attn_part(self, x, mask, ctx, film=None):
        h = self.norm1(x)
        if film is not None:
            h = h * (1.0 + film[0][0]) + film[0][1]
        return x + self.mixer(h, mask, ctx)

    def anchor_kv(self, x, ctx, film=None):
        """AnchorAttention keys / values of this block for the block input x [B, T, D] (tokens): LN1 + FiLM of the
        anchor rows only (LayerNorm is per row, so this equals gathering the normalised mixer input)."""
        xa = gather_rows(x, ctx["anchor_idx"])
        h = self.norm1(xa)
        if film is not None:
            h = h * (1.0 + film[0][0]) + film[0][1]
        return self.mixer.anchor_kv(h, ctx["anchor_x"])

    def attn_part_query(self, u, pos_q, kv, anchor_logw, film=None):
        """u += AnchorAttention-cross(LN1(u) FiLM) for query points u [B, Q, D] at pos_q [B, Q, 3]; kv = anchor_kv(...)
        of the tokens (same weights as the token path)."""
        h = self.norm1(u)
        if film is not None:
            h = h * (1.0 + film[0][0]) + film[0][1]
        return u + self.mixer.cross(h, pos_q, kv[0], kv[1], anchor_logw)

    def ffn_part(self, x, mask, film=None):
        h = self.norm2(x)
        if film is not None:
            h = h * (1.0 + film[1][0]) + film[1][1]
        return (x + self.ffn(h)) * mask.unsqueeze(-1).to(x.dtype)


def make_mixer(kind: str, dim: int, n_heads: int, dropout: float, cfg: dict) -> nn.Module:
    if kind == "transolver":
        return SliceAttention(dim, n_heads, int(cfg["n_slices"]), dropout, bool(cfg["adaptive_temp"]))
    if kind == "anchor":
        return AnchorAttention(dim, n_heads, dropout, bool(cfg["rope"]), bool(cfg.get("attn_flash", False)))
    raise ValueError(f"unknown mixer {kind!r} (choices: transolver, anchor; galerkin uses layers.MassAwareBlock)")


def anchor_context(x: torch.Tensor, w: torch.Tensor, mask: torch.Tensor, n_anchors: int, pre: Optional[tuple] = None) -> dict:
    """Anchors (farthest-point subset) + their Voronoi masses as attention log-bias. With n_anchors >= T every
    valid token is an anchor with its own mass (plain mass-aware softmax attention).
    pre = (idx [B, A], valid [B, A], mass [B, A]) precomputed once per design by the data pipeline (data.anchors):
    the farthest-point loop costs ~8 small kernels per anchor, i.e. thousands of kernel launches per GPU step."""
    B, T, _ = x.shape
    if pre is not None:
        idx, valid, mass = pre[0].long(), pre[1].bool(), pre[2].float()
    elif n_anchors >= T:
        idx = torch.arange(T, device=x.device)[None].expand(B, T)
        valid, mass = mask.bool(), (w * mask).float()
    else:
        idx, valid = batched_fps(x, mask, n_anchors)
        mass = anchor_mass(x, w, mask, idx, valid)
    valid = valid.clone()
    valid[:, 0] |= ~valid.any(1)                                  # an item without tokens: no all -inf row (NaN)
    logw = torch.log(mass.clamp(min=1e-12)).masked_fill(~valid, float("-inf"))
    ar = torch.arange(B, device=x.device)[:, None]
    return dict(anchor_idx=idx, anchor_logw=logw, anchor_x=x[ar, idx], anchor_valid=valid)
