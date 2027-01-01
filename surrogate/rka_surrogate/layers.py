"""Network building blocks.

Adapted from rf_cavity_neural_operator@48c60b6 src/models/layers.py: RandomFourierFeatures, MLPEncoder, LinearAttention,
mass_weights (now takes the token weights directly), MassAwareBlock (+ optional FiLM modulation). New here:
MultiScaleRFF, FiLM, FrequencyEmbedding and LocalMessagePassing (sparse, scatter-based, no torch_geometric).
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def gather_rows(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x[b, idx[b, ...]] for x (B,T,...), idx (B,...): (B,...) + x.shape[2:]. Through index_select, whose backward is an
    index_add_; the backward of advanced indexing sorts the indices on CUDA."""
    B, T = x.shape[:2]
    idx = idx.long()
    if B > 1:
        idx = idx + (torch.arange(B, device=idx.device) * T).view(B, *([1] * (idx.dim() - 1)))
    return x.reshape(B * T, *x.shape[2:]).index_select(0, idx.reshape(-1)).view(*idx.shape, *x.shape[2:])


# --------------------------------------------------------------------------------------------- copied layers
class RandomFourierFeatures(nn.Module):
    """Random Fourier Features (Rahimi & Recht 2007) of the Gaussian kernel
    k(x, y) = exp(-|x - y|^2 / (2 l^2)):  phi(x) = sqrt(2/D) [cos(Bx), sin(Bx)],  B_ij ~ N(0, 1/l^2).
    B is sampled once and frozen (a buffer)."""

    def __init__(self, in_dim, out_dim, length_scale=0.1):
        super().__init__()
        if out_dim % 2 != 0:
            raise ValueError(f"out_dim must be even (split into sin/cos), got {out_dim}.")
        self.in_dim, self.out_dim, self.length_scale = in_dim, out_dim, length_scale
        self.register_buffer('B', torch.randn(in_dim, out_dim // 2) / length_scale)
        self.register_buffer('scale', torch.tensor((2.0 / out_dim) ** 0.5))

    def forward(self, x):
        # The projection is a PHASE (|Bx| reaches ~10^2 rad for the wavelength-scaled bank at kL ~ 300): under bf16/fp16
        # autocast `x @ B` would run in half precision (bf16 phase error ~ |Bx| * 2^-8 ~ 1 rad), so it is pinned to
        # fp32 (a no-op in fp32 runs). The cos/sin features (|.| <= 1) are then returned in fp32; the next Linear casts.
        with torch.autocast(device_type=x.device.type, enabled=False):
            proj = x.float() @ self.B.float()
        return self.scale * torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


class MLPEncoder(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(),
                                 nn.Linear(out_dim, out_dim))

    def forward(self, x):
        return self.net(x)


class LinearAttention(nn.Module):
    """Linear attention with the ELU+1 kernel. Optional key weights w [B, N_k] make it mass-aware
    (NEO): kv = sum w phi(k) v^T, z = sum w phi(k), a quadrature of a global integral operator; with sum w = 1
    over the valid nodes it does not depend on how the domain is discretised."""

    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.eps = 1e-6

    def forward(self, query, key, value, mask=None, weights=None):
        b, n_q, d = query.shape
        n_k = key.shape[1]
        q = self.q_proj(query).view(b, n_q, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(key).view(b, n_k, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(value).view(b, n_k, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        lowp = q.dtype in (torch.float16, torch.bfloat16)
        with torch.autocast(device_type=q.device.type, enabled=False):
            out = self._kernel(q.float(), k.float(), v.float(), mask, weights) if lowp else self._kernel(q, k, v, mask, weights)
        return self.dropout(self.out_proj(out))

    def _kernel(self, q, k, v, mask, weights):
        """The global reductions over the tokens. Under bf16/fp16 autocast they run in fp32 (a no-op in fp32 runs):
        the key factor phi(k) * w has w ~ 1/T (1.5e-5 at T = 66k), below the fp16 normal range."""
        b, _, n_q, _ = q.shape
        d = self.num_heads * self.head_dim
        q, k = F.elu(q) + 1.0, F.elu(k) + 1.0
        kw = None                                                  # key factor: mask and quadrature weight
        if mask is not None:
            kw = mask.view(b, 1, -1, 1).to(k.dtype)
            v = v * kw
        if weights is not None:                                    # enters kv and sum k alike
            w = weights.view(b, 1, -1, 1).to(k.dtype)
            kw = w if kw is None else w * kw
        if kw is not None:
            k = k * kw
        kv = torch.einsum('bhnd,bhne->bhde', k, v)
        z = torch.einsum('bhnd,bhde->bhne', q, kv)
        z_norm = torch.einsum('bhnd,bhmd->bhn', q, k.sum(dim=2, keepdim=True)).unsqueeze(-1)
        return (z / (z_norm + self.eps)).permute(0, 2, 1, 3).contiguous().reshape(b, n_q, d)


def mass_weights(area: torch.Tensor | None, mask: torch.Tensor) -> torch.Tensor:
    """Quadrature weights [B, N]: node area normalised to sum w = 1 over the valid nodes (uniform when `area` is
    None); padding gets 0. (Adapted: the source version read batch['Area'].)"""
    m = mask.to(torch.float32 if area is None else area.dtype)
    w = m if area is None else area.clamp(min=0.0) * m
    return w / w.sum(dim=1, keepdim=True).clamp(min=1e-30)


class MassAwareBlock(nn.Module):
    """Pre-LN residual block: x += A_w(LN x);  x += FFN(LN x). `film` = optional (gamma, beta) pairs [B, 1, D]
    modulating the two LayerNorm outputs (frequency conditioning, added in this package)."""

    def __init__(self, dim, n_heads, dropout=0.0):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = LinearAttention(dim, n_heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(4 * dim, dim), nn.Dropout(dropout))

    def forward(self, x, mask, weights, film=None):
        return self.ffn_part(self.attn_part(x, mask, weights, film), mask, film)

    def attn_part(self, x, mask, weights, film=None):
        h = self.norm1(x)
        if film is not None:
            h = h * (1.0 + film[0][0]) + film[0][1]
        return x + self.attn(h, h, h, mask=mask, weights=weights)

    def ffn_part(self, x, mask, film=None):
        h = self.norm2(x)
        if film is not None:
            h = h * (1.0 + film[1][0]) + film[1][1]
        return (x + self.ffn(h)) * mask.unsqueeze(-1).to(x.dtype)


# --------------------------------------------------------------------------------------------- new layers
class MultiScaleRFF(nn.Module):
    """Concatenation of RFFs with several length scales. Each scale gets out_dim / n_scales features.
    `scales` are length scales in the unit of the input coordinates; the caller decides the unit (body size L or
    wavelength, see model.py)."""

    def __init__(self, in_dim: int, out_dim: int, scales: Sequence[float]):
        super().__init__()
        n = len(scales)
        per = 2 * max(1, (out_dim // n) // 2)
        self.out_dim = per * n
        self.rffs = nn.ModuleList([RandomFourierFeatures(in_dim, per, float(s)) for s in scales])

    def forward(self, x):
        return torch.cat([r(x) for r in self.rffs], dim=-1)


class FiLM(nn.Module):
    """cond [..., C] -> (gamma, beta) [..., D]; zero-initialised so the layer starts as the identity."""

    def __init__(self, cond_dim: int, dim: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, cond):
        g, b = self.proj(cond).chunk(2, dim=-1)
        return g, b


class FrequencyEmbedding(nn.Module):
    """Embedding of the dimensionless kL: [log kL, sin/cos(2^j log kL) ..., kL/100] -> MLP -> out_dim."""

    def __init__(self, out_dim: int, n_freq: int = 6):
        super().__init__()
        self.register_buffer('om', 2.0 ** torch.arange(n_freq).float() * 0.5)
        self.mlp = nn.Sequential(nn.Linear(2 + 2 * n_freq, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))

    def forward(self, kL):                                           # kL [B]
        lg = torch.log(kL.clamp(min=1e-3))[:, None]
        x = torch.cat([lg, kL[:, None] / 100.0, torch.sin(lg * self.om), torch.cos(lg * self.om)], dim=-1)
        return self.mlp(x)


class LocalMessagePassing(nn.Module):
    """Sparse message passing on a token graph: m_ij = MLP([h_i, h_j, geometry_ij]); h_j += MLP([LN h_j, mean_i m_ij]).
    h [B, T, D] is flattened to [B*T, D]; edge_index [2, E] (src, dst) holds indices into the flattened axis (the
    collate function offsets them per design, padded tokens have no edges). geometry_ij = (x_i - x_j)/spacing, its
    norm and n_i . n_j. Implemented with index_add_ (scatter), memory O(E*D)."""

    def __init__(self, dim: int, dropout: float = 0.0, fused: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.msg = nn.Sequential(nn.Linear(2 * dim + 5, dim), nn.GELU(), nn.Linear(dim, dim))
        self.upd = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim))
        # fused (model.fused_mp; same parameters, exact algebra): the first message Linear is split into per-NODE
        # projections W_s h, W_d h gathered on the edges (+ W_g geo) instead of a Linear over the (E, 2D+5) concat,
        # and the second (linear) layer is applied after the mean aggregation: mean_i W2 a_i + b2 = W2 mean_i a_i + b2.
        # Edge-level work drops from two (E,.)x(.,D) matmuls + the concat to gathers/adds; E = knn * T edges.
        self.fused = fused

    def forward(self, h, x, n, spacing, edge_index, mask, film=None):
        B, T, D = h.shape
        hn = self.norm(h)
        if film is not None:
            hn = hn * (1.0 + film[0]) + film[1]
        hf = hn.reshape(B * T, D)
        if edge_index.numel() == 0:
            return h
        src, dst = edge_index[0], edge_index[1]
        xf, nf = x.reshape(B * T, 3), n.reshape(B * T, 3)
        sp = spacing[:, None].expand(B, T).reshape(B * T)
        rel = (xf[src] - xf[dst]) / sp[dst, None]
        geo = torch.cat([rel, rel.norm(dim=-1, keepdim=True), (nf[src] * nf[dst]).sum(-1, keepdim=True)], dim=-1)
        deg = torch.zeros(B * T, dtype=hf.dtype, device=hf.device).index_add_(0, dst, torch.ones_like(dst, dtype=hf.dtype))
        if self.fused:
            l1, l2 = self.msg[0], self.msg[2]
            w = l1.weight
            ps, pd = F.linear(hf, w[:, :D]), F.linear(hf, w[:, D:2 * D])                  # (B*T, D) per node
            a = self.msg[1](ps.index_select(0, src) + pd.index_select(0, dst) + F.linear(geo, w[:, 2 * D:], l1.bias))        # (E, D)
            agg = torch.zeros_like(hf).index_add_(0, dst, a.to(hf.dtype)) / deg.clamp(min=1.0)[:, None]
            agg = F.linear(agg, l2.weight) + l2.bias * (deg > 0).to(hf.dtype)[:, None]      # isolated node: 0
        else:
            m = self.msg(torch.cat([hf[src], hf[dst], geo], dim=-1))
            agg = torch.zeros_like(hf).index_add_(0, dst, m.to(hf.dtype))     # mixed precision: m is bf16/fp16, sum in fp32
            agg = agg / deg.clamp(min=1.0)[:, None]
        out = self.upd(torch.cat([hf, agg], dim=-1)).reshape(B, T, D)
        return h + out * mask.unsqueeze(-1).to(h.dtype)

    def source(self, h, film=None):
        """Normalised (+ FiLM) node states [B, T, D] = the message inputs of forward() (per token)."""
        hn = self.norm(h)
        if film is not None:
            hn = hn * (1.0 + film[0]) + film[1]
        return hn

    def cross(self, hq, xq, nq, src, x_tok, n_tok, spacing, nbr_idx, mask, film=None):
        """Messages from tokens to arbitrary query points with the SAME weights as forward() (src = token j, dst =
        query q): hq [B, Q, D] query states at xq / nq [B, Q, 3]; src = source(h_tok, film) [B, T, D] of the tokens at
        x_tok / n_tok [B, T, 3]; spacing [B]; nbr_idx [B, Q, K] token indices (each query's K nearest tokens); mask
        [B, Q]. m_qj = msg([src_j, LN q, geo_jq]) with geo = ((x_j - x_q)/spacing, |.|, n_j . n_q), mean over the K
        neighbours, hq += upd([LN q, agg]). Queries are independent of each other (chunking is exact)."""
        B, Q, D = hq.shape
        qn = self.source(hq, film)
        nbr = nbr_idx.long()
        rel = (gather_rows(x_tok, nbr) - xq[:, :, None, :]) / spacing.clamp(min=1e-6)[:, None, None, None]
        geo = torch.cat([rel, rel.norm(dim=-1, keepdim=True), (gather_rows(n_tok, nbr) * nq[:, :, None, :]).sum(-1, keepdim=True)], dim=-1)
        if self.fused:
            l1, l2 = self.msg[0], self.msg[2]
            w = l1.weight
            ps = gather_rows(F.linear(src, w[:, :D]), nbr)                             # (B,Q,K,D)
            pd = F.linear(qn, w[:, D:2 * D])[:, :, None, :]
            a = self.msg[1](ps + pd + F.linear(geo.to(ps.dtype), w[:, 2 * D:], l1.bias))
            agg = F.linear(a.float().mean(2).to(qn.dtype), l2.weight, l2.bias)
        else:
            K = nbr.shape[2]
            m = self.msg(torch.cat([gather_rows(src, nbr), qn[:, :, None, :].expand(B, Q, K, D), geo.to(qn.dtype)], dim=-1))
            agg = m.float().mean(2).to(qn.dtype)
        out = self.upd(torch.cat([qn, agg.to(qn.dtype)], dim=-1))
        return hq + out * mask.unsqueeze(-1).to(hq.dtype)
