"""Learned token -> RWG decoder (model.decoder = "xattn" or "anchored"; GNOT / AB-UPT style encoder-processor-decoder).

The fixed decoder of the default model is a sparse inverse-distance interpolation of the token currents
(I~_n = nu_n . sum_j w_nj J~_j).  Its accuracy floor is the token "oracle" (tools/token_study.py): the best a model
with T tokens can do.  The learned decoder removes that floor:

  once per (design, frequency)        u_n = CrossAttn( q = Enc(features of RWG n),  k/v = trunk tokens j in N_K(n)
                                                     + relative geometry (c_n - x_j, n_n . n_j) )      (N, dec_dim)
  per excitation (inside the far-field chunk loop)
                                      dJ~_n = MLP( FiLM(u_n; excitation) (+) incidence features at RWG n )
                                      I~_n  = nu_n . [ J~_PO(n_n) + sum_j w_nj dJ~_tok,j + dJ~_n ]

XAttn queries the K nearest tokens at each RWG. Anchored also pools area-weighted messages from the complete
mesh and reads A global anchors. For S queries the attention costs are O(S K) and O(S (K + A)) respectively.
The per-excitation work is a small MLP per RWG (chunked, recomputed in backward with model.grad_checkpoint).  The PO
current is evaluated at every RWG (not interpolated) and the output layer is zero-initialised, so an untrained
learned decoder equals collocation PO on the full solver mesh.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class LocalCrossAttention(nn.Module):
    """Each query point attends to its K neighbour tokens (multi-head softmax with the interpolation weights as a
    log-prior: at initialisation the attention ~ the inverse-distance stencil).

    q_in (B,c,D) query features; h (B,T,D) token embeddings; idx (B,c,K) neighbour ids; logw (B,c,K) log prior;
    rel (B,c,K,R) relative geometry. Returns (B,c,du)."""

    def __init__(self, D: int, du: int, n_heads: int, n_rel: int, dropout: float = 0.0):
        super().__init__()
        if du % n_heads:
            raise ValueError(f"dec_dim {du} not divisible by dec_heads {n_heads}")
        self.h, self.dh = n_heads, du // n_heads
        self.q = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, du))
        self.kv = nn.Linear(D, 2 * du)
        self.rel = nn.Sequential(nn.Linear(n_rel, du), nn.GELU(), nn.Linear(du, 2 * du))
        self.skip = nn.Linear(D, du)
        self.out = nn.Linear(du, du)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.LayerNorm(du), nn.Linear(du, 2 * du), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * du, du))
        self.norm = nn.LayerNorm(du)

    def forward(self, q_in, h, idx, logw, rel):
        B, c, K = idx.shape
        ar = torch.arange(B, device=idx.device)[:, None, None]
        kr, vr = self.rel(rel).chunk(2, dim=-1)                               # (B,c,K,du)
        k, v = self.kv(h[ar, idx]).chunk(2, dim=-1)
        k, v = (k + kr).reshape(B, c, K, self.h, self.dh), (v + vr).reshape(B, c, K, self.h, self.dh)
        q = self.q(q_in).reshape(B, c, self.h, self.dh)
        s = torch.einsum("bchd,bckhd->bckh", q, k) / math.sqrt(self.dh) + logw[..., None]
        a = self.drop(torch.softmax(s, dim=2))
        o = torch.einsum("bckh,bckhd->bchd", a, v).reshape(B, c, -1)
        u = self.skip(q_in) + self.out(o)
        return self.norm(u + self.ffn(u))


def relative_geometry(x_q, n_q, x_t, n_t, idx, spacing):
    """(B,c,K,5): (c_n - x_j)/spacing (3), |.|, n_n . n_j  for query points x_q/n_q (B,c,3) and tokens x_t/n_t (B,T,3)
    (positions in units of L; spacing (B,) the token spacing / L)."""
    B = idx.shape[0]
    ar = torch.arange(B, device=idx.device)[:, None, None]
    d = (x_q[:, :, None, :] - x_t[ar, idx]) / spacing.clamp(min=1e-6)[:, None, None, None]
    nd = (n_q[:, :, None, :] * n_t[ar, idx]).sum(-1, keepdim=True)
    return torch.cat([d, d.norm(dim=-1, keepdim=True), nd], dim=-1)


class GeometryPool(nn.Module):
    """Area-weighted messages from the solver mesh to its nearest geometry tokens.

    The geometry bank is independent of the decoder query set. Keep the wide
    edge activations local to one chunk, including during checkpoint replay.
    """

    def __init__(self, features, dim):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(features + 3, 32), nn.GELU(), nn.Linear(32, 32))
        self.out = nn.Linear(32, dim, bias=False)

    def forward(self, batch, support_col, chunk, checkpointed):
        from torch.utils.checkpoint import checkpoint

        feat = batch["rwg_feat"]
        x = batch["tok_x"]
        B, T = x.shape[:2]
        owner = batch["interp_idx"][..., 0].long() + torch.arange(B, device=x.device)[:, None] * T
        weight = feat[..., support_col].float().square() * batch["rwg_mask"]
        mass = weight.new_zeros(B * T).index_add_(0, owner.flatten(), weight.flatten())
        spacing = batch["tok_spacing"].clamp_min(1e-6)[:, None, None]

        def messages(f, ids, area):
            delta = (f[..., :3] - x.reshape(-1, 3)[ids]) / spacing
            raw = self.message(torch.cat((f, delta), -1))
            return (raw.float() * area[..., None]).reshape(-1, 32)

        pooled = weight.new_zeros(B * T, 32)
        for a in range(0, feat.shape[1], chunk):
            sl = slice(a, a + chunk)
            args = feat[:, sl], owner[:, sl], weight[:, sl]
            values = checkpoint(messages, *args, use_reentrant=False) if checkpointed else messages(*args)
            pooled.index_add_(0, owner[:, sl].reshape(-1), values)
        return self.out((pooled / mass[:, None].clamp_min(1e-12)).view(B, T, 32))


class AnchorReadout(nn.Module):
    """Add global, position-aware context to a local RWG query, never writing back to the bank."""

    def __init__(self, dim, width, heads, rope):
        super().__init__()
        from .backbones import Rope3d

        self.heads, self.dh = heads, width // heads
        self.rope = Rope3d(self.dh) if rope else None
        self.kv = nn.Linear(dim, 2 * width)
        self.q = nn.Linear(width, width)
        self.proj = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def bank(self, h, ctx):
        B = h.shape[0]
        anchors = h[torch.arange(B, device=h.device)[:, None], ctx["anchor_idx"]]
        k, v = self.kv(anchors).view(B, -1, 2, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        if self.rope is not None:
            k = self.rope(k, ctx["anchor_x"])
        return k, v, ctx["anchor_logw"][:, None, None, :].to(k.dtype)

    def forward(self, local, pos, bank):
        k, v, bias = bank
        q = self.q(local).view(*local.shape[:2], self.heads, self.dh).transpose(1, 2)
        if self.rope is not None:
            q = self.rope(q, pos)
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.norm(local + self.proj(y.transpose(1, 2).reshape_as(local)))
