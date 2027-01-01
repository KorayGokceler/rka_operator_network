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

Queries (model.decoder: query): any other RWG q reads the same wave state with the same weights. It carries its own
W_q = D(h_q) u_q, takes the global term from the token sums S Psi^T (w * W) and the local term from its nearest tokens,
and ends with O(h_q). Queries never write to the tokens or see each other, so a random subset in training and all RWGs in
chunks at inference are the same function, and J_q stays complex linear in the incident field.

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
from torch.utils.checkpoint import checkpoint

from .layers import gather_rows, mass_weights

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

    def _waves(self, lin, h, xk, sign: float):
        """Generated amplitudes times the plane waves exp(sign j d . xk): complex (B,M,P,R)."""
        arg = torch.einsum("btx,mrx->bmtr", xk, self.dirs)
        wave = torch.complex(torch.cos(arg), sign * torch.sin(arg))
        return _cplx(lin(h)).view(*h.shape[:2], self.M, self.R).transpose(1, 2) * wave

    def forward(self, W, h, xk, w, edges):
        """W complex (B,T,E,C), h (B,T,D), xk = kL x/L (B,T,3), w (B,T) weights (0 at padding), edges = (src, dst, geo,
        1/degree) on the flattened (B*T) axis or None. Returns the new W and what queries read: the collected waves z
        (B,M,R,E C/M) and the token state before the neighbour step."""
        B, T, E, C = W.shape
        M = self.M
        psi = self._waves(self.psi, h, xk, 1.0) * w[:, None, :, None]
        phi = self._waves(self.phi, h, xk, -1.0)
        Wh = W.view(B, T, E, M, C // M).permute(0, 3, 1, 2, 4).reshape(B, M, T, -1)
        z = torch.complex(self.core[:, 0], self.core[:, 1]) @ (psi.transpose(-1, -2) @ Wh)
        W = W + (phi @ z).view(B, M, T, E, C // M).permute(0, 2, 3, 1, 4).reshape(B, T, E, C)
        W0 = W
        if edges is not None:
            src, dst, geo, ideg = edges
            a = _cplx(self.edge(geo)) * ideg[dst, None]                          # (edges, C)
            Wf = W.reshape(B * T, E, C)
            # sum_src a (W_src - W_dst) = sum_src a W_src - (sum_src a) W_dst: one gather of wave states, not two
            s = Wf.new_zeros(B * T, C).index_add(0, dst, a)
            W = W + (Wf.new_zeros(B * T, E, C).index_add(0, dst, a[:, None, :] * Wf.index_select(0, src))
                     - s[:, None, :] * Wf).view(B, T, E, C)
        return self._mix(W, h), z, W0

    def _mix(self, W, h):
        y = (W @ torch.complex(self.u1[0], self.u1[1])) * _cplx(self.gate(h))[:, :, None, :]
        return W + y @ torch.complex(self.u2[0], self.u2[1])

    def query(self, W, h, xk, z, W_tok, nbr, geo):
        """The same map at query points: W (B,Q,E,C), h (B,Q,D), xk (B,Q,3); z, W_tok from forward() of the tokens;
        nbr (B,Q,K) token indices with edge features geo (B,Q,K,N_EDGE)."""
        B, Q, E, C = W.shape
        phi = self._waves(self.phi, h, xk, -1.0)
        W = W + (phi @ z).view(B, self.M, Q, E, C // self.M).permute(0, 2, 3, 1, 4).reshape(B, Q, E, C)
        a = _cplx(self.edge(geo)) / nbr.shape[2]                                # (B,Q,K,C)
        m = -a.sum(2)[:, :, None, :] * W
        for j in range(nbr.shape[2]):                                          # one neighbour at a time: memory
            m = m + a[:, :, j, None, :] * gather_rows(W_tok, nbr[:, :, j])
        return self._mix(W + m, h)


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
        geo = LinearHead._edge_features(xf[src] - xf[dst], nf[src], nf[dst], sp)
        deg = torch.zeros(B * T, dtype=xk.dtype, device=xk.device).index_add_(0, dst, torch.ones_like(sp))
        return src, dst, geo, 1.0 / deg.clamp(min=1.0)

    @staticmethod
    def _edge_features(rel, n_src, n_dst, sp):
        """(..., N_EDGE) features of the step rel = k (x_src - x_dst) between points with normals n_src, n_dst."""
        kr = rel.norm(dim=-1)
        u = rel / kr.clamp(min=1e-9)[..., None]
        return torch.cat([rel / sp[..., None], torch.stack([
            kr / sp, torch.log(sp), torch.cos(kr), torch.sin(kr), (n_src * n_dst).sum(-1), (u * n_dst).sum(-1),
            (u * n_src).sum(-1)], dim=-1)], dim=-1)

    def _output(self, W, u, h, n, m):
        J = W @ _cplx(self.out(h) * m).view(*h.shape[:2], self.C, 3)
        if self.base:
            J = J + u[..., 3:]
        nc = torch.complex(n, torch.zeros_like(n))[:, :, None, :]
        return J - (J * nc).sum(-1, keepdim=True) * nc

    def forward(self, u, h, n, xk, spacing_k, edge_index, area, mask, ckpt: bool = False):
        """Returns (eta0 J, src): src = [(z, W_tok)] per block is what query() reads. ckpt recomputes every block in the
        backward pass."""
        B, T, E, _ = u.shape
        m = mask.to(h.dtype)[:, :, None]
        W = u @ _cplx(self.lift(h) * m).view(B, T, 6, self.C)
        w = mass_weights(area, mask).to(h.dtype)
        edges = self.edge_geometry(xk, n, spacing_k, edge_index)
        src = []
        for blk in self.blocks:
            W, z, W0 = checkpoint(blk, W, h, xk, w, edges, use_reentrant=False) if ckpt else blk(W, h, xk, w, edges)
            src.append((z, W0))
        return self._output(W, u, h, n, m), src

    def query(self, u, h, n, xk, mask, tok_n, tok_xk, spacing_k, nbr, src):
        """eta0 J (B,Q,E,3) at query points (incident state u (B,Q,E,6), trunk state h (B,Q,D), normals n, xk = kL x/L) from
        the token states src of forward(); nbr (B,Q,K) = nearest tokens."""
        B, Q = h.shape[:2]
        m = mask.to(h.dtype)[:, :, None]
        ar = torch.arange(B, device=h.device)[:, None, None]
        nbr = nbr.long()
        sp = spacing_k.clamp(min=1e-9)[:, None, None].expand(nbr.shape)
        nq = n[:, :, None, :].expand(*nbr.shape, 3)
        geo = self._edge_features(tok_xk[ar, nbr] - xk[:, :, None, :], tok_n[ar, nbr], nq, sp)
        W = u @ _cplx(self.lift(h) * m).view(B, Q, 6, self.C)
        for blk, (z, W0) in zip(self.blocks, src):
            W = blk.query(W, h, xk, z, W0, nbr, geo)
        return self._output(W, u, h, n, m)
