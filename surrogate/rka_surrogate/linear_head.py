"""Excitation head that is complex linear in the incident field (model.head: linear).

At a fixed geometry and frequency the surface current of a PEC body is a linear functional of the incident field. The
default head (model.ExcitationHead, FiLM + MLP) has to learn that; here it holds by construction. The trunk embedding h
(geometry + frequency, no excitation) only GENERATES the coefficients of linear maps, and the incident field is a wave
state W that passes through them without bias, activation or normalisation:

    u_t = [E_tan, n x H] (6 complex Cartesian components at token t, E0 = 1, eta0 H, phase exp(-j kL khat.x/L) included)
    W_t = D(h_t) u_t                                                          lift, C complex channels
    n_blocks times:
      W += Phi S Psi^T (w * W)        global low-rank coupling per head, Psi_tr = a_r(h_t) exp(+j kL d_r . x_t/L),
                                      Phi_tr = b_r(h_t) exp(-j kL d_r . x_t/L): learned plane-wave directions d_r
      W += mean_s a(edge) (W_s - W_t)  neighbour differences, a from k * distance, directions and normals
      W += U2 (c(h_t) * (U1 W))        pointwise channel map
    eta0 J_t = P_tan [O(h_t) W_t  (+ n x H without the PO residual)]

so J(a u1 + b u2) = a J(u1) + b J(u2) for complex a, b. Conventions: docs/CONVENTIONS.md (exp(+j w t), incident phase
exp(-j k khat.r)). The low-rank quadrature weights w sum to 1 per design. The last layer is zero-initialised.

model.po_residual selects what the map is added to:
  true   J = J_PO + linear map. The PO current has a lit / shadow switch that depends on the angle, so the SUM is linear
         only in the polarisation at one angle, not across angles; the network part alone is linear.
  false  fully linear. The untrained head returns n x H on every token, the angle-independent (linear) half of PO:
         J_PO = n x H (1 + sign(-n.khat)).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .layers import mass_weights

DEFAULT_LINEAR = dict(lin_dim=32, lin_blocks=3, lin_heads=4, lin_rank=16)
N_EDGE = 10


def sphere_directions(n: int) -> torch.Tensor:
    """(n, 3) nearly uniform unit vectors (Fibonacci lattice)."""
    i = torch.arange(n, dtype=torch.float64) + 0.5
    z = 1.0 - 2.0 * i / n
    a = math.pi * (1.0 + 5.0 ** 0.5) * i
    r = torch.sqrt(1.0 - z * z)
    return torch.stack([r * torch.cos(a), r * torch.sin(a), z], dim=-1).float()


def _cplx(x: torch.Tensor) -> torch.Tensor:
    """(..., 2 n) real -> (..., n) complex."""
    a, b = x.chunk(2, dim=-1)
    return torch.complex(a, b)


def incident_state(n: torch.Tensor, khat: torch.Tensor, e: torch.Tensor, arg: torch.Tensor) -> torch.Tensor:
    """Tangential incident field [E_tan, n x H] exp(j arg) at points with unit normals n (B,T,3) for excitations
    khat, e (B,E,3), arg (B,T,E) -> complex (B,T,E,6). E0 = 1, H in units of E0/eta0."""
    n, kh, ee = n[:, :, None, :], khat[:, None], e[:, None]
    et = ee - (ee * n).sum(-1, keepdim=True) * n                                # (B,T,E,3)
    nn_, hh = torch.broadcast_tensors(n, torch.cross(kh, ee, dim=-1))
    amp = torch.cat([et, torch.cross(nn_, hh, dim=-1)], dim=-1)
    return torch.complex(amp * torch.cos(arg)[..., None], amp * torch.sin(arg)[..., None])


class LinearBlock(nn.Module):
    def __init__(self, D: int, C: int, heads: int, rank: int, edge_dim: int = 32):
        super().__init__()
        self.C, self.M, self.R = C, heads, rank
        self.phi, self.psi = nn.Linear(D, 2 * heads * rank), nn.Linear(D, 2 * heads * rank)
        self.dirs = nn.Parameter(sphere_directions(heads * rank).view(rank, heads, 3).transpose(0, 1).contiguous())
        self.core = nn.Parameter(torch.stack([torch.eye(rank), torch.zeros(rank, rank)]).expand(heads, 2, rank, rank).clone())
        self.edge = nn.Sequential(nn.Linear(N_EDGE, edge_dim), nn.GELU(), nn.Linear(edge_dim, 2 * C))
        self.gate = nn.Linear(D, 2 * C)
        self.u1, self.u2 = (nn.Parameter(torch.randn(2, C, C) / math.sqrt(2 * C)) for _ in range(2))
        for m in (self.phi, self.edge[2], self.gate):        # start near the identity
            nn.init.normal_(m.weight, std=0.1 / math.sqrt(m.in_features))
            nn.init.zeros_(m.bias)

    def forward(self, W, h, xk, w, edges):
        """W complex (B,T,E,C), h (B,T,D), xk = kL x/L (B,T,3), w (B,T) weights (0 at padding), edges = (src, dst, geo,
        1/degree) on the flattened (B*T) axis or None."""
        B, T, E, C = W.shape
        M, R = self.M, self.R
        arg = torch.einsum("btx,mrx->bmtr", xk, self.dirs)
        wave = torch.complex(torch.cos(arg), torch.sin(arg))                      # (B,M,T,R)
        gen = lambda lin: _cplx(lin(h)).view(B, T, M, R).transpose(1, 2)        # noqa: E731
        psi = gen(self.psi) * wave * w[:, None, :, None]
        phi = gen(self.phi) * wave.conj()
        Wh = W.view(B, T, E, M, C // M).permute(0, 3, 1, 2, 4).reshape(B, M, T, -1)
        z = torch.complex(self.core[:, 0], self.core[:, 1]) @ (psi.transpose(-1, -2) @ Wh)
        W = W + (phi @ z).view(B, M, T, E, C // M).permute(0, 2, 3, 1, 4).reshape(B, T, E, C)
        if edges is not None:
            src, dst, geo, ideg = edges
            a = _cplx(self.edge(geo)) * ideg[dst, None]                          # (edges, C)
            Wf = W.reshape(B * T, E, C)
            m = torch.view_as_real(a[:, None, :] * (Wf[src] - Wf[dst]))
            W = W + torch.view_as_complex(torch.zeros_like(torch.view_as_real(Wf)).index_add_(0, dst, m)).view(B, T, E, C)
        y = (W @ torch.complex(self.u1[0], self.u1[1])) * _cplx(self.gate(h))[:, :, None, :]
        return W + y @ torch.complex(self.u2[0], self.u2[1])


class LinearHead(nn.Module):
    """u (B,T,E,6) complex -> eta0 J (B,T,E,3) complex, tangential; complex linear in u."""

    def __init__(self, D: int, dim: int = 32, n_blocks: int = 3, heads: int = 4, rank: int = 16, base: bool = False):
        super().__init__()
        if dim % heads:
            raise ValueError(f"model.lin_dim ({dim}) must be divisible by model.lin_heads ({heads})")
        self.C, self.base = dim, bool(base)
        self.lift = nn.Linear(D, 12 * dim)
        self.blocks = nn.ModuleList([LinearBlock(D, dim, heads, rank) for _ in range(n_blocks)])
        self.out = nn.Linear(D, 6 * dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @staticmethod
    def edge_geometry(xk, n, spacing_k, edge_index):
        """(src, dst, features, 1/degree) of the token graph. spacing_k (B,) = kL * token spacing / L."""
        if edge_index.numel() == 0:
            return None
        B, T, _ = xk.shape
        src, dst = edge_index[0], edge_index[1]
        xf, nf = xk.reshape(-1, 3), n.reshape(-1, 3)
        sp = spacing_k[:, None].expand(B, T).reshape(-1)[dst].clamp(min=1e-9)
        rel = xf[src] - xf[dst]
        kr = rel.norm(dim=-1)
        u = rel / kr.clamp(min=1e-9)[:, None]
        geo = torch.cat([rel / sp[:, None], torch.stack([
            kr / sp, torch.log(sp), torch.cos(kr), torch.sin(kr), (nf[src] * nf[dst]).sum(-1), (u * nf[dst]).sum(-1),
            (u * nf[src]).sum(-1)], dim=-1)], dim=-1)
        deg = torch.zeros(B * T, dtype=xk.dtype, device=xk.device).index_add_(0, dst, torch.ones_like(kr))
        return src, dst, geo, 1.0 / deg.clamp(min=1.0)

    def forward(self, u, h, n, xk, spacing_k, edge_index, area, mask):
        B, T, E, _ = u.shape
        m = mask.to(h.dtype)[:, :, None]
        D = _cplx(self.lift(h) * m).view(B, T, 6, self.C)
        W = u @ D
        w = mass_weights(area, mask).to(h.dtype)
        edges = self.edge_geometry(xk, n, spacing_k, edge_index)
        for blk in self.blocks:
            W = blk(W, h, xk, w, edges)
        J = W @ _cplx(self.out(h) * m).view(B, T, self.C, 3)
        if self.base:
            J = J + u[..., 3:]
        nc = torch.complex(n, torch.zeros_like(n))[:, :, None, :]
        return J - (J * nc).sum(-1, keepdim=True) * nc
