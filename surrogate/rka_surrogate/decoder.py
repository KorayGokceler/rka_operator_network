"""Learned token -> RWG decoder (model.decoder = "xattn"; GNOT / AB-UPT style encoder-processor-decoder).

The fixed decoder of the default model is a sparse inverse-distance interpolation of the token currents
(I~_n = nu_n . sum_j w_nj J~_j).  Its accuracy floor is the token "oracle" (tools/token_study.py): the best a model
with T tokens can do.  The learned decoder removes that floor:

  once per (design, frequency)        u_n = CrossAttn( q = Enc(features of RWG n),  k/v = trunk tokens j in N_K(n)
                                                     + relative geometry (c_n - x_j, n_n . n_j) )      (N, dec_dim)
  per excitation (inside the far-field chunk loop)
                                      dJ~_n = MLP( FiLM(u_n; excitation) (+) incidence features at RWG n )
                                      I~_n  = nu_n . [ J~_PO(n_n) + sum_j w_nj dJ~_tok,j + dJ~_n ]

Every RWG queries only its K nearest tokens (the interpolation stencil, data.interp_k), so the cost is O(N K) and the
per-excitation work is a small MLP per RWG (chunked, recomputed in backward with model.grad_checkpoint).  The PO
current is evaluated at every RWG (not interpolated) and the output layer is zero-initialised, so an untrained
xattn model equals collocation PO on the full solver mesh.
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
