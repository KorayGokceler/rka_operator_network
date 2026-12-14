"""Differentiable far field of RWG currents (docs/CONVENTIONS.md):

    F(r) = -(j k eta0 / 4 pi) (I - r r) . sum_n I_n sum_q wf_nq exp(+j k r . r_q),     sigma_p = 4 pi |F_p|^2.

Batched over designs x excitations (x observation directions == one direction per excitation, e.g. monostatic) and
chunked over the RWG axis: the (B, E, N, Q) phase tensor is never materialised (memory ~ B*E*chunk*Q elements), and
with `grad_checkpoint` the backward recomputes each chunk, so N = 1e6 with hundreds of excitations fits a GPU.
Complex numbers are carried as (re, im) pairs; accumulation over chunks is in float64.
"""
from __future__ import annotations

from typing import Callable, Tuple

import math
import torch
from torch.utils.checkpoint import checkpoint

from .constants import ETA0
from .rwg import RwgQuadrature

Pair = Tuple[torch.Tensor, torch.Tensor]
DEFAULT_ELEMENTS = 1 << 24      # B*E*chunk*Q elements per chunk (~64 MB per float32 temp)


def sph_vectors(theta: torch.Tensor, phi: torch.Tensor):
    """(r_hat, theta_hat, phi_hat), each (..., 3); angles in radians."""
    st, ct, sp, cp = torch.sin(theta), torch.cos(theta), torch.sin(phi), torch.cos(phi)
    rh = torch.stack([st * cp, st * sp, ct], dim=-1)
    th = torch.stack([ct * cp, ct * sp, -st], dim=-1)
    ph = torch.stack([-sp, cp, torch.zeros_like(sp)], dim=-1)
    return rh, th, ph


def _chunk_nvec(cr: torch.Tensor, ci: torch.Tensor, pts: torch.Tensor, wf: torch.Tensor, k: torch.Tensor,
                rhat: torch.Tensor) -> torch.Tensor:
    """sum_{n in chunk, q} I_n wf_nq exp(j k rhat . r_q) -> (2, B, E, 3) [re, im]."""
    arg = k[:, None, None, None] * torch.einsum("bcqx,bex->becq", pts, rhat)
    cs, sn = torch.cos(arg), torch.sin(arg)
    wr = cr[..., None] * cs - ci[..., None] * sn
    wi = cr[..., None] * sn + ci[..., None] * cs
    return torch.stack([torch.einsum("becq,bcqx->bex", wr, wf), torch.einsum("becq,bcqx->bex", wi, wf)])


def radiation_vector(coef_fn: Callable[[int, int], Pair], quad: RwgQuadrature, k: torch.Tensor, rhat: torch.Tensor,
                     chunk: int | None = None, grad_checkpoint: bool = False, kernel: Callable | None = None) -> Pair:
    """N(rhat_e) = sum_n I_n sum_q wf_nq exp(jk rhat_e . (r_q - c)) as float64 (re, im) (B,E,3), c = quad.center.

    coef_fn(a, b) returns the coefficients (re, im), each (B, E, b-a), of RWGs [a, b). kernel: replacement of
    `_chunk_nvec` (e.g. its torch.compile'd version, model.compile). Callers keep this section in fp32: the phase
    k rhat . r_q reaches k L / 2 ~ 150 rad (fp32 error ~1e-5 rad; bf16 would be ~0.6 rad)."""
    kernel = kernel or _chunk_nvec
    B, E = rhat.shape[0], rhat.shape[1]
    N, Q = quad.pts.shape[1], quad.pts.shape[2]
    if chunk is None:
        chunk = max(64, DEFAULT_ELEMENTS // max(1, B * E * Q))
    chunk = max(1, min(chunk, N))
    acc = torch.zeros(2, B, E, 3, dtype=torch.float64, device=rhat.device)
    use_ckpt = grad_checkpoint and torch.is_grad_enabled()
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        cr, ci = coef_fn(a, b)
        pts, wf = quad.pts[:, a:b], quad.wf[:, a:b]
        if use_ckpt:
            part = checkpoint(kernel, cr, ci, pts, wf, k, rhat, use_reentrant=False)
        else:
            part = kernel(cr, ci, pts, wf, k, rhat)
        acc = acc + part.to(torch.float64)
    return acc[0], acc[1]


def far_field_from_radiation(nvec: Pair, quad: RwgQuadrature, k: torch.Tensor, theta: torch.Tensor,
                             phi: torch.Tensor) -> torch.Tensor:
    """Complex F = (F_theta, F_phi) (B, E, 2) from the radiation vector (adds the centre phase exp(jk rhat.c))."""
    rh, th, ph = sph_vectors(theta.to(torch.float64), phi.to(torch.float64))
    kk = k.to(torch.float64)
    c = quad.center.to(torch.float64).reshape(-1, 1, 3)                      # (B,1,3)
    gl = kk[:, None] * (rh * c).sum(-1)                                       # (B,E)
    cg, sg = torch.cos(gl), torch.sin(gl)
    nr, ni = nvec
    nr, ni = nr * cg[..., None] - ni * sg[..., None], nr * sg[..., None] + ni * cg[..., None]
    s = (kk * ETA0 / (4.0 * math.pi))[:, None]                                # (B,1)
    out = []
    for p in (th, ph):                                                        # F_p = -j s p . N = s (p.Ni - j p.Nr)
        out.append(torch.complex(s * (p * ni).sum(-1), -s * (p * nr).sum(-1)))
    return torch.stack(out, dim=-1)


def far_field(coef: torch.Tensor, quad: RwgQuadrature, k: torch.Tensor, theta: torch.Tensor, phi: torch.Tensor,
              chunk: int | None = None, grad_checkpoint: bool = False) -> torch.Tensor:
    """Far field of explicit RWG coefficients.

    coef: complex (B, E, N); k: (B,) rad/m; theta, phi: (B, E) observation angles in radians (monostatic: the
    incidence angles). Returns complex (B, E, 2) = (F_theta, F_phi) in V (E0 = 1 V/m)."""
    rh, _, _ = sph_vectors(theta.to(quad.pts.dtype), phi.to(quad.pts.dtype))
    cr, ci = coef.real.to(quad.pts.dtype), coef.imag.to(quad.pts.dtype)
    nvec = radiation_vector(lambda a, b: (cr[..., a:b], ci[..., a:b]), quad, k.to(quad.pts.dtype), rh, chunk,
                            grad_checkpoint)
    return far_field_from_radiation(nvec, quad, k, theta, phi)


def sigma_from_far_field(F: torch.Tensor) -> torch.Tensor:
    """sigma = 4 pi |F|^2 (m^2), same shape as F (real)."""
    return 4.0 * math.pi * (F.real ** 2 + F.imag ** 2)
