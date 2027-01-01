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

head=linear (linear_head.py): the head above is replaced by a map that is complex linear in the incident field; its
coefficients depend on the trunk embedding only. Decoders interp and query; with query every RWG reads the wave state of
the tokens with its own trunk state (no interpolation), still complex linear in the incident field.

decoder=query (AB-UPT query path, backbone=anchor): RWGs are queries that pass through every trunk block with the
token weights (attention to the anchors only, FFN, messages from the interp_k nearest tokens) and the same head at
their own normal: I_q = nu_q . J~(q) exp(-j k khat . c_q) without interpolation (untrained: collocation PO on the full
mesh). Training batches carry a random query subset (q_idx; far field from the token interp path); without q_idx all
N RWGs are decoded in chunks (exact) and, with query_farfield, the far field comes from the query coefficients.
"""
from __future__ import annotations

import math
from copy import deepcopy

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .constants import ETA0, C0
from .farfield import DEFAULT_ELEMENTS, far_field_from_radiation, radiation_vector, sph_vectors
from .layers import (FiLM, FrequencyEmbedding, LocalMessagePassing, MassAwareBlock, MLPEncoder, MultiScaleRFF,
                     gather_rows, mass_weights)
from .physics import incident_vectors, po_envelope
from .backbones import BACKBONES, MixerBlock, SliceAttention, anchor_context, make_mixer
from .decoder import LocalCrossAttention, relative_geometry
from .linear_head import DEFAULT_LINEAR, LinearHead, incident_state
from .features import FEATURE_NAMES
from .rwg import RWG_KEYS, rwg_quadrature

DEFAULT_MODEL = dict(
    dim=128, n_blocks=3, n_heads=4, dropout=0.0,
    rff_dim=64, rff_body_scales=[0.1, 0.3, 1.0], rff_lambda_scales=[0.5, 2.0],   # unit: L (body) / wavelength
    head_dim=128, head_layers=2, cond_dim=64,
    freq_terms=6,                    # sin/cos(2^i/2 log kL) terms of the frequency embedding (3: smoother between trained kL)
    exc_chunk=16, fine_chunk=None, grad_checkpoint=False,
    eval_elements="auto",            # chunk size of the decode without gradients (validation, inference): see decode_elements
    po_residual=True, phase_extraction=True, rule_points=6,
    # token mixer of the trunk (backbones.py, docs/arsiv/SURROGATE_RESEARCH.md): galerkin | transolver | anchor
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
    # decoder=query (AB-UPT query path, needs backbone=anchor): every RWG is a query that runs through every trunk
    # block with the SAME weights as the tokens but attends only to the anchors (+ local messages from its interp_k
    # nearest tokens), then the same excitation head at its own normal -> RWG coefficient without interpolation.
    # Training: random query RWGs per item (batch q_idx / q_feat, pointwise current loss), far field from the tokens
    # (interp path). Eval / inference (no q_idx): all N RWGs, decoded in chunks of query_chunk (exact: queries never
    # see each other); query_farfield: far field from the query coefficients of all RWGs (else from the interp path)
    query_chunk=8192, query_farfield=True,
    # GPU efficiency (docs/arsiv/gpu-efficiency.md; numerically equivalent, defaults off):
    # fused_head: FiLM + concat + first Linear of the excitation head as one (T,D) x (D, E*H) matmul per design
    #   (W diag(1+g) h + W b + W_lf lf), never materialising the (B,E,T,D) FiLM output and its concat copy
    # compile: torch.compile (dynamic shapes) of the far-field chunk kernel, the head MLP and the trunk blocks
    # fused_mp: local message passing with per-node projections and Linear-after-mean (layers.LocalMessagePassing)
    # attn_flash: the anchor log-mass bias as an extra key feature instead of a mask (backbones.AnchorAttention.cross)
    fused_head=False, fused_mp=False, attn_flash=False, compile=False,
    # excitation head: film (the FiLM + MLP head above) | linear (linear_head.py: complex linear in the incident field;
    # lin_dim complex channels, lin_blocks blocks of a low-rank coupling (lin_heads x lin_rank plane waves) + neighbour
    # differences; po_residual=true adds PO, false = fully linear). linear ignores head_dim / head_layers / cond_dim.
    head="film", **DEFAULT_LINEAR,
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


EVAL_ELEMENTS_MAX = 1 << 27      # ~512 MB per float32 temporary: largest automatic no-grad chunk budget


def decode_elements(spec, device) -> int:
    """Element budget of one decode chunk WITHOUT gradients (validation, inference; model.eval_elements).

    The full decode of one item (K excitations x N RWGs) runs in chunks of DEFAULT_ELEMENTS (~64 MB) elements; with
    66k RWGs and 362 excitations that is ~1000 small chunks per item, i.e. kernel-launch bound on a large GPU. "auto":
    on CUDA, total memory / 192 rounded down to a power of two, between DEFAULT_ELEMENTS and EVAL_ELEMENTS_MAX (80 GB:
    2^27, 16-24 GB: 2^26), otherwise DEFAULT_ELEMENTS; an int: that budget. The result is the same up to the float
    summation order (the far field sums the RWG chunks)."""
    if spec not in (None, "auto"):
        return max(1 << 16, int(spec))
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return DEFAULT_ELEMENTS
    total = int(torch.cuda.get_device_properties(dev).total_memory)
    return int(min(EVAL_ELEMENTS_MAX, max(DEFAULT_ELEMENTS, 1 << max(0, (total // 192).bit_length() - 1))))


class ExcitationHead:
    """Excitation head shared by RcsOperator and abupt.AbuptOperator (mixin; the parameters stay attributes of the
    model, so the RcsOperator parameter names are unchanged): per (point, excitation) FiLM by the excitation
    (khat, e, pol, kL) on the point latent + local incidence features -> MLP -> tangential envelope correction,
    PO residual (2 n x H_inc on the lit side), projection onto the RWG (nu_n) and phase extraction exp(-j k khat.c_n).
    The last layer is zero-initialised: an untrained head returns the (collocation) PO coefficients.
    Needs self.cfg with head_dim, head_layers, cond_dim, dropout, fused_head, phase_extraction, po_residual,
    grad_checkpoint, dim (head_mix_layers / enrich_waves: RcsOperator only, default 0) and self._amp,
    self._head_compiled."""

    def _build_head(self, D: int, c: dict) -> None:
        """exc_cond, exc_film, [head_in, head_mix], head, head_out (D = point latent and kL embedding width)."""
        cd = c["cond_dim"]
        self.exc_cond = nn.Sequential(nn.Linear(8 + D, cd), nn.GELU(), nn.Linear(cd, cd))
        self.exc_film = FiLM(cd, D)
        H = c["head_dim"]
        layers, d = [], D + 11
        if c.get("head_mix_layers", 0) > 0:            # z (+ incidence features) -> H, then global mixing per excitation
            self.head_in = nn.Linear(d, H)
            self.head_mix = nn.ModuleList([MixerBlock(H, SliceAttention(H, c["head_mix_heads"], c["head_mix_slices"], c["dropout"]),
                                                      c["dropout"], ffn_mult=2) for _ in range(c.get("head_mix_layers", 0))])
            d = H
        for _ in range(c["head_layers"]):
            layers += [nn.Linear(d, H), nn.GELU(), nn.Dropout(c["dropout"])]
            d = H
        self.head = nn.Sequential(*layers)
        self.head_out = nn.Linear(d, 4 + 6 * int(c.get("enrich_waves", 0)))
        nn.init.zeros_(self.head_out.weight)
        nn.init.zeros_(self.head_out.bias)

    @staticmethod
    def wavenumber(batch):
        return 2.0 * math.pi * batch["freq_hz"].to(torch.float64) / C0           # (B,)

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

    def _head_mlp_eager(self, y, skip_first: bool = False):
        """head_out(head(y)); skip_first: y is already the output of head[0] (fused_head)."""
        return self.head_out((self.head[1:] if skip_first else self.head)(y))

    def _head_currents(self, h, n_pts, x_pts, khat, e, pol, kL_emb, add_po: bool, batch=None):
        """The excitation head on arbitrary points: states h (B,P,D) with unit normals n_pts and positions x_pts/L
        (B,P,3) -> (Jre, Jim) (B,E,P,3) [A/m, phase extracted] and G (enriched waves or None). `batch` (token
        path only) is needed by head_mix_layers and by po_residual without phase_extraction."""
        c = self.cfg
        n = n_pts[:, None]                                                     # (B,1,P,3)
        kh, ee = khat[:, :, None, :], e[:, :, None, :]
        lf, po, t1, t2 = self._incidence(n, x_pts[:, None], kh, ee)
        dot = lambda a, b: (a * b).sum(-1)                                      # noqa: E731
        cond = self._exc_cond(khat, e, pol, kL_emb)
        g, b = self.exc_film(cond)                                              # (B,E,D)
        first = self.head_in if c.get("head_mix_layers", 0) > 0 else (self.head[0] if len(self.head) else None)
        fused = bool(c["fused_head"]) and first is not None
        if fused:       # y = first(cat([FiLM(h), lf])) without the (B,E,T,D) intermediates
            y = film_linear(first, h, g, b, lf)
        else:
            z = h[:, None] * (1.0 + g[:, :, None, :]) + b[:, :, None, :]
            y = torch.cat([z, lf], dim=-1)
        if c.get("head_mix_layers", 0) > 0:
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
        if add_po:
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
        M = int(c.get("enrich_waves", 0))
        if M:                                                                   # extra waves: (re, im) x 2 + g (2)
            ex = out[..., 4:].reshape(*out.shape[:-1], M, 6)                    # (B,E,T,M,6)
            t1m, t2m = t1[..., None, :], t2[..., None, :]                       # (B,1,T,1,3)
            Jmr = (ex[..., 0:1] * t1m + ex[..., 1:2] * t2m) / ETA0              # (B,E,T,M,3)
            Jmi = (ex[..., 2:3] * t1m + ex[..., 3:4] * t2m) / ETA0
            gq = c["enrich_max"] * torch.tanh(ex[..., 4:6])
            G = (gq[..., 0:1] * t1m + gq[..., 1:2] * t2m, Jmr, Jmi)              # wave vectors (unit k), amplitudes
        return Jre, Jim, G

    def _query_coef(self, u, n, x, nu, mid, k, kh, ee, pl, kL_emb, mask):
        """Query RWG coefficients (re, im) (B,E,c) fp32: I = nu . J~(q) exp(-j k khat . mid), J~ = head at the query's
        own normal / position (+ PO). u (B,c,D), n/x/nu/mid (B,c,3), kh/ee (B,E,3), pl (B,E), mask (B,c)."""
        amp, amp_dtype = self._amp            # the head may run in bf16/fp16 (re-entered inside the fp32 far field)
        with torch.autocast(device_type=u.device.type, dtype=amp_dtype, enabled=amp):
            Jre, Jim, _ = self._head_currents(u, n, x, kh, ee, pl, kL_emb, bool(self.cfg["po_residual"]))
        with torch.autocast(device_type=u.device.type, enabled=False):         # phases k r ~ 1e2 rad: fp32 only
            nu32, m = nu.float()[:, None], mask[:, None].float()
            er, ei = (Jre.float() * nu32).sum(-1) * m, (Jim.float() * nu32).sum(-1) * m
            arg = -k.float()[:, None, None] * torch.einsum("bcx,bex->bec", mid.float(), kh.float())
            cs, sn = torch.cos(arg), torch.sin(arg)
            return er * cs - ei * sn, er * sn + ei * cs

    def _query_coef_fn(self, qctx, nu, mid, k, kh, ee, pl, kL_emb):
        """coef_fn(a, b) for radiation_vector from the query states of all RWGs: (re, im) (B,E,b-a). The head runs
        per RWG chunk, so memory stays bounded; grad_checkpoint recomputes it in backward."""
        ckpt = self.cfg["grad_checkpoint"] and torch.is_grad_enabled()

        def fn(a, b):
            args = (qctx["u"][:, a:b], qctx["n"][:, a:b], qctx["x"][:, a:b], nu[:, a:b], mid[:, a:b], k, kh,
                    ee, pl, kL_emb, qctx["mask"][:, a:b])
            return checkpoint(self._query_coef, *args, use_reentrant=False) if ckpt else self._query_coef(*args)
        return fn

    def _elements(self) -> int:
        """Elements per decode chunk: DEFAULT_ELEMENTS while gradients are recorded (training), else
        decode_elements(model.eval_elements) (validation / inference: larger chunks on a large GPU)."""
        if torch.is_grad_enabled():
            return DEFAULT_ELEMENTS
        p = next(self.parameters(), None)
        return decode_elements(self.cfg.get("eval_elements", "auto"), p.device if p is not None else "cpu")

    def _query_per(self) -> int:
        """Elements per query RWG and excitation of the head (chunk sizes)."""
        if self.cfg.get("head") == "linear":
            return 8 * int(self.cfg["lin_dim"])
        return 2 * (int(self.cfg["dim"]) + int(self.cfg["head_dim"]))

    def _query_chunk_len(self, B, E) -> int:
        return max(256, self._elements() // max(1, B * E * self._query_per()))

    def _query_coeff_all(self, qctx, quad, k, kh, ee, pl, kL_emb) -> torch.Tensor:
        """Query coefficients of all RWGs, complex (B,E,N)."""
        fn = self._query_coef_fn(qctx, quad.nu, quad.mid, k, kh, ee, pl, kL_emb)
        N = qctx["u"].shape[1]
        step = self._query_chunk_len(kh.shape[0], kh.shape[1])
        parts = [fn(a, min(N, a + step)) for a in range(0, N, step)]
        return torch.complex(torch.cat([p[0] for p in parts], -1), torch.cat([p[1] for p in parts], -1))

    def _points_farfield(self, qctx, quad, k, theta, phi, khat_all, e_all, pol, kL_emb, kc: int, dtype):
        """Exact far field of the head coefficients of ALL RWGs (point latents qctx = dict(u, x, n, mask) (B,N,.)),
        chunked over excitations (model.exc_chunk) and RWGs (the head runs per chunk inside the fp32 radiation
        integral, as RcsOperator's decoder=query + query_farfield path). Returns (F complex (B,K,2), coeff complex
        (B,kc,N) of the first kc excitations or None)."""
        c = self.cfg
        B, K = theta.shape
        Q = quad.pts.shape[2]
        Fs, coeff = [], None
        ech = max(int(c["exc_chunk"]), kc)
        for s0 in range(0, K, ech):
            sl = slice(s0, min(K, s0 + ech))
            kh, ee, pl = khat_all[:, sl], e_all[:, sl], pol[:, sl]
            fn = self._query_coef_fn(qctx, quad.nu, quad.mid, k, kh, ee, pl, kL_emb)
            store = []
            if s0 == 0 and kc > 0:
                def cfn(a, b, _fn=fn, _store=store):
                    r = _fn(a, b)
                    _store.append((r[0][:, :kc], r[1][:, :kc]))
                    return r
            else:
                cfn = fn
            per = max(Q, self._query_per())
            chunk = c.get("fine_chunk") or max(64, self._elements() // max(1, B * kh.shape[1] * per))
            rh, _, _ = sph_vectors(theta[:, sl], phi[:, sl])
            with torch.autocast(device_type=theta.device.type, enabled=False):
                nvec = radiation_vector(cfn, quad, k.to(dtype), rh.float(), chunk, c["grad_checkpoint"],
                                        getattr(self, "_ff_kernel", None))
                Fs.append(far_field_from_radiation(nvec, quad, k, theta[:, sl], phi[:, sl]))
            if store:
                coeff = torch.complex(torch.cat([a for a, _ in store], dim=-1), torch.cat([b for _, b in store], dim=-1))
        return torch.cat(Fs, dim=1), coeff

    @staticmethod
    def _sigma_outputs(F, k, dtype) -> dict:
        """dict(F, sigma = 4 pi |F|^2, sigma_norm = sigma / lambda^2) with RcsOperator's dtype conventions."""
        Fc = F.to(torch.complex64) if dtype == torch.float32 else F
        sigma = 4.0 * math.pi * (Fc.real ** 2 + Fc.imag ** 2)
        lam2 = (2.0 * math.pi / k).to(sigma.dtype) ** 2
        return {"F": Fc, "sigma": sigma, "sigma_norm": sigma / lam2[:, None, None]}


_ABUPT_ONLY = ("geo_blocks", "geo_max_degree", "mlp_ratio")   # ignored here (base configs may set them)


def build_model(model_cfg: dict) -> nn.Module:
    """The network selected by model.arch: "abupt" -> abupt.AbuptOperator, anything else ("rcs", default) ->
    RcsOperator. Keys that only the AB-UPT operator knows are dropped for RcsOperator (one schema for both)."""
    cfg = dict(model_cfg or {})
    arch = str(cfg.pop("arch", None) or "rcs").lower()
    if arch == "abupt":
        from .abupt import AbuptOperator
        return AbuptOperator(**cfg)
    if arch != "rcs":
        raise ValueError(f"unknown model.arch {arch!r} (choices: rcs, abupt)")
    return RcsOperator(**{k: v for k, v in cfg.items() if k not in _ABUPT_ONLY})


class RcsOperator(ExcitationHead, nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        if str(cfg.pop("arch", "rcs") or "rcs").lower() != "rcs":
            raise ValueError("RcsOperator is model.arch=rcs; use model.build_model for other architectures")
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
        if c["head"] not in ("film", "linear"):
            raise ValueError(f"unknown head {c['head']!r} (choices: film, linear)")
        if c["head"] == "linear":
            if c["decoder"] == "xattn" or c["head_mix_layers"] or c["enrich_waves"]:     # nonlinear in the incident field
                raise ValueError("head=linear needs decoder=interp or query, head_mix_layers=0 and enrich_waves=0")
            self.lin_head = LinearHead(D, int(c["lin_dim"]), int(c["lin_blocks"]), int(c["lin_heads"]), int(c["lin_rank"]),
                                       base=not c["po_residual"])
        else:
            self._build_head(D, c)
        if c["decoder"] not in ("interp", "xattn", "query"):
            raise ValueError(f"unknown decoder {c['decoder']!r} (choices: interp, xattn, query)")
        if c["decoder"] == "query":
            if c["backbone"] != "anchor":
                raise ValueError(f"decoder=query needs backbone=anchor (got {c['backbone']!r})")
            if not c["phase_extraction"]:
                raise ValueError("decoder=query needs phase_extraction=true")
            if c["head_mix_layers"] or c["enrich_waves"]:   # both couple / interpolate tokens: no per-point meaning
                raise ValueError("decoder=query needs head_mix_layers=0 and enrich_waves=0")
        if c["decoder"] == "xattn":
            if not c["phase_extraction"]:
                raise ValueError("decoder=xattn needs phase_extraction=true")
            du, Hf = int(c["dec_dim"]), int(c["dec_head_dim"])
            self.dec_xattn = LocalCrossAttention(D, du, int(c["dec_heads"]), 5, c["dropout"])
            self.fine_film = FiLM(c["cond_dim"], du)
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

    def encode(self, batch, keep_states: bool = False):
        """Trunk embedding h (B, T, D): once per (design, frequency). keep_states: return (h, states) with what the
        query path (decoder=query) needs from every block: the block input (anchor keys / values) and the message
        passing input (token message sources) — references to tensors the trunk keeps anyway (also under
        grad_checkpoint, where they are the checkpoint inputs) — the FiLM tuples, and the shared anchor context."""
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
                A = int(self.cfg["n_anchors"])
                pre = None
                if "anchor_idx" in batch and batch["anchor_idx"].shape[1] == A and A < x.shape[1]:
                    pre = (batch["anchor_idx"], batch["anchor_valid"], batch["anchor_mass"])
                ctx.update(anchor_context(x, w, mask, A, pre))
        mps = self.mps if self.mps is not None else [None] * len(self.blocks)
        rec = []
        for blk, mp, fl in zip(self.blocks, mps, self.films):
            film = [tuple(t[:, None, :] for t in fl[i](cond)) for i in range(3)]
            if keep_states:
                rec.append(dict(h_att=h, film=film))
            if ckpt:
                h = checkpoint(blk.attn_part, h, mask, ctx, film[:2], use_reentrant=False)
                h = checkpoint(blk.ffn_part, h, mask, film[:2], use_reentrant=False)
                if keep_states:
                    rec[-1]["h_mp"] = h
                if mp is not None:
                    h = checkpoint(mp, h, x, batch["tok_n"], batch["tok_spacing"], batch["edge_index"], mask, film[2],
                                   use_reentrant=False)
            else:
                h = blk(h, mask, ctx, film[:2])
                if keep_states:
                    rec[-1]["h_mp"] = h
                if mp is not None:
                    h = mp(h, x, batch["tok_n"], batch["tok_spacing"], batch["edge_index"], mask, film[2])
        out = self.norm(h) * mask.unsqueeze(-1).to(h.dtype)
        if keep_states:
            return out, dict(h=out, blocks=rec, ctx=ctx, kL=kL, x=x, n=batch["tok_n"], spacing=batch["tok_spacing"])
        return out

    # ------------------------------------------------------------------------------------------ head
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

    def _token_currents(self, h, batch, khat, e, pol, kL_emb):
        """Token current envelope for E excitations: returns (Jre, Jim) (B, E, T, 3) in A/m (phase extracted).
        khat, e (B, E, 3); pol (B, E)."""
        # PO residual on the tokens for interp and query (query: the training far field comes from this token path);
        # xattn evaluates PO at every RWG instead
        add_po = bool(self.cfg["po_residual"]) and self.cfg["decoder"] != "xattn"
        if self.cfg["head"] == "linear":
            return self._linear_currents(h, batch, khat, e, add_po)
        return self._head_currents(h, batch["tok_n"], batch["tok_x"], khat, e, pol, kL_emb, add_po, batch)

    def linear_map(self, h, batch, u, sources: bool = False):
        """head=linear: incident state u complex (B,T,E,6) at the tokens (linear_head.incident_state, phase relative to the
        design centre) -> eta0 J complex (B,T,E,3) with the same phase reference; complex linear in u. sources: also the
        token states that the queries read (decoder=query)."""
        with torch.autocast(device_type=h.device.type, enabled=False):         # phases and complex products: fp32/fp64
            kL = (self.wavenumber(batch) * batch["L"].to(torch.float64)).to(u.real.dtype)
            ckpt = bool(self.cfg["grad_checkpoint"]) and self.training and torch.is_grad_enabled()
            J, src = self.lin_head(u, h.to(u.real.dtype), batch["tok_n"], batch["tok_x"] * kL[:, None, None],
                                   kL * batch["tok_spacing"], batch["edge_index"], batch["tok_w"], batch["tok_mask"], ckpt)
            return (J, src) if sources else J

    def _query_coef_fn(self, qctx, nu, mid, k, kh, ee, pl, kL_emb):
        """head=linear: the token pass runs once per excitation chunk, then every RWG chunk reads its states."""
        if self.cfg["head"] != "linear":
            return super()._query_coef_fn(qctx, nu, mid, k, kh, ee, pl, kL_emb)
        batch = qctx["batch"]
        src = qctx["src"] if "src" in qctx else \
            self._linear_currents(qctx["h"], batch, kh, ee, False, sources=True)[2]
        ckpt = self.cfg["grad_checkpoint"] and torch.is_grad_enabled()

        def fn(a, b):
            args = (qctx["u"][:, a:b], qctx["n"][:, a:b], qctx["x"][:, a:b], qctx["nbr"][:, a:b], qctx["mask"][:, a:b],
                    nu[:, a:b], mid[:, a:b], k, kh, ee, batch, src)
            return checkpoint(self._query_coef_linear, *args, use_reentrant=False) if ckpt else self._query_coef_linear(*args)
        return fn

    def _query_coef_linear(self, h, n, x, nbr, mask, nu, mid, k, khat, e, batch, src):
        """Coefficients (re, im) (B,E,c) of the linear head at query RWGs: I = nu . J(q) with the phase of the design centre
        put back; po_residual adds the PO envelope with the phase of the RWG midpoint."""
        with torch.autocast(device_type=h.device.type, enabled=False):
            dt = khat.dtype
            kL = (self.wavenumber(batch) * batch["L"].to(torch.float64)).to(dt)
            n, x, nu = n.to(dt), x.to(dt), nu.to(dt)
            arg = -kL[:, None, None] * torch.einsum("bcx,bex->bce", x, khat)
            s = kL[:, None, None]
            J = self.lin_head.query(incident_state(n, khat, e, arg), h.to(dt), n, x * s, mask, batch["tok_n"],
                                    batch["tok_x"] * s, kL * batch["tok_spacing"], nbr, src)
            c0 = -k.to(dt)[:, None] * torch.einsum("bx,bex->be", batch["center"].to(dt), khat)
            cur = (J * torch.complex(nu, torch.zeros_like(nu))[:, :, None, :]).sum(-1).permute(0, 2, 1) / ETA0
            cur = cur * torch.complex(torch.cos(c0), torch.sin(c0))[:, :, None]
            if self.cfg["po_residual"]:
                po = (po_envelope(n[:, None], khat[:, :, None, :], e[:, :, None, :]) * nu[:, None]).sum(-1)
                a = -k.to(dt)[:, None, None] * torch.einsum("bcx,bex->bec", mid.to(dt), khat)
                cur = cur + torch.complex(po * torch.cos(a), po * torch.sin(a))
            m = mask[:, None].to(dt)
            return cur.real * m, cur.imag * m

    def _linear_currents(self, h, batch, khat, e, add_po: bool, sources: bool = False):
        """_token_currents of head=linear. The map works on the full (phase-carrying) field; the decoder expects the
        incident-phase envelope, so the phase at the token is taken out again (phase_extraction)."""
        with torch.autocast(device_type=h.device.type, enabled=False):
            kL = (self.wavenumber(batch) * batch["L"].to(torch.float64)).to(khat.dtype)
            arg = -kL[:, None, None] * torch.einsum("btx,bex->bte", batch["tok_x"], khat)
            J, src = self.linear_map(h, batch, incident_state(batch["tok_n"], khat, e, arg), sources=True)
            if self.cfg["phase_extraction"]:
                J = J * torch.complex(torch.cos(arg), -torch.sin(arg))[..., None]
            else:                                                              # phase of the design centre
                k = self.wavenumber(batch).to(khat.dtype)
                c0 = -k[:, None] * torch.einsum("bx,bex->be", batch["center"].to(khat.dtype), khat)
                J = J * torch.complex(torch.cos(c0), torch.sin(c0))[:, None, :, None]
            J = J.permute(0, 2, 1, 3) / ETA0                                    # (B,E,T,3)
            Jre, Jim = J.real, J.imag
            if add_po:
                po = po_envelope(batch["tok_n"][:, None], khat[:, :, None, :], e[:, :, None, :])
                if self.cfg["phase_extraction"]:
                    Jre = Jre + po
                else:
                    a = (arg + c0[:, None]).permute(0, 2, 1)[..., None]
                    Jre, Jim = Jre + po * torch.cos(a), Jim + po * torch.sin(a)
            return (Jre, Jim, src) if sources else (Jre, Jim, None)

    # ------------------------------------------------------------------------------------------ fine coefficients
    def _fine_coef_fn(self, Jre, Jim, batch, quad, k, khat, G=None, fine=None):
        """coef_fn(a, b) for radiation_vector: coefficients (re, im) (B, E, b-a) of RWGs [a, b). G = (g, J_re, J_im)
        (B,E,T,M,3) each: the extra plane waves of the enriched decoder (None = plain interpolation). fine = dict(u, n, x
        from _fine_context, e, cond (B,E,.)) adds the learned per-RWG part of decoder=xattn."""
        B, E, T, _ = Jre.shape
        Jr = Jre.float().permute(0, 2, 1, 3).reshape(B, T, E * 3)       # the far-field part always runs in fp32/fp64
        Ji = Jim.float().permute(0, 2, 1, 3).reshape(B, T, E * 3)
        idx_all, w_all = batch["interp_idx"], batch["interp_w"]
        phase = self.cfg["phase_extraction"]

        ckpt_waves = self.cfg["grad_checkpoint"] and torch.is_grad_enabled()
        if G is not None:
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
                g = (gather_rows(J, idx) * w).sum(2).reshape(B, b - a, E, 3)             # (B,c,E,3)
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

    # ------------------------------------------------------------------------------------------ query decoder
    @staticmethod
    def _mean_support(batch) -> torch.Tensor:
        """(B,) mean RWG support area (A+ + A-)/3 over the valid RWGs in units of L^2, from the mesh: training with a
        random query subset and full decoding normalise the query log-mass identically (cf. _fine_context). Compact
        training batches, which hold a part of the mesh, bring the value."""
        if "mean_support" in batch:
            return batch["mean_support"]
        v = batch["verts"].to(torch.float64)
        tri = batch["tris"].long()
        ar = torch.arange(v.shape[0], device=v.device)[:, None]
        p0, p1, p2 = v[ar, tri[..., 0]], v[ar, tri[..., 1]], v[ar, tri[..., 2]]
        area = 0.5 * torch.cross(p1 - p0, p2 - p0, dim=-1).norm(dim=-1)                  # (B,Nt); padding: 0
        sup = (area.gather(1, batch["rwg_tri_plus"].long()) + area.gather(1, batch["rwg_tri_minus"].long())) / 3.0
        m = batch["rwg_mask"].to(sup.dtype)
        mean = (sup * m).sum(1) / m.sum(1).clamp(min=1.0)
        return (mean / batch["L"].to(torch.float64) ** 2).to(torch.float32)

    @staticmethod
    def _query_points(feat, mean_sup):
        """Positions x/L, unit normals (B,Q,3) and log relative mass (B,Q) of query RWGs from their static features."""
        x = torch.stack([feat[..., _IDX[a]] for a in "xyz"], dim=-1)
        n = torch.stack([feat[..., _IDX["n" + a]] for a in "xyz"], dim=-1)
        sup = feat[..., _IDX["sqrtSupport"]].square()
        logm = torch.log(sup.clamp(min=1e-12) / mean_sup.to(sup.dtype).clamp(min=1e-12)[:, None])
        return x, n, logm

    def _query_prep(self, i: int, st: dict):
        """Token-side inputs of block i for the queries: anchor (k, v) and the message sources (or None)."""
        rec = st["blocks"][i]
        kv = self.blocks[i].anchor_kv(rec["h_att"], st["ctx"], rec["film"][:2])
        src = self.mps[i].source(rec["h_mp"], rec["film"][2]) if self.mps is not None else None
        return kv, src

    def _query_block(self, i, u, xq, nq, qmask, nbr, st, prep=None):
        """Block i of the trunk applied to query states u (B,Q,D), same weights as the tokens: attention to the
        anchors, FFN, messages from the K nearest tokens nbr (B,Q,K)."""
        kv, src = self._query_prep(i, st) if prep is None else prep
        film = st["blocks"][i]["film"]
        blk = self.blocks[i]
        u = blk.attn_part_query(u, xq, kv, st["ctx"]["anchor_logw"], film[:2])
        u = blk.ffn_part(u, qmask, film[:2])
        if self.mps is not None:
            u = self.mps[i].cross(u, xq, nq, src, st["x"], st["n"], st["spacing"], nbr, qmask, film[2])
        return u

    def query_states(self, st, feat, nbr, qmask, mean_sup, preps=None):
        """Query trunk: static RWG features feat (B,Q,F), K nearest tokens nbr (B,Q,K), mask (B,Q) -> (u (B,Q,D),
        x/L (B,Q,3), n (B,Q,3)). st = encode(batch, keep_states=True)[1]. Queries never see each other."""
        xq, nq, logm = self._query_points(feat, mean_sup)
        qm = qmask.unsqueeze(-1).to(feat.dtype)
        u = self._embed(feat, xq, logm, st["kL"]) * qm
        ckpt = self.cfg["grad_checkpoint"] and self.training and torch.is_grad_enabled()
        for i in range(len(self.blocks)):
            if ckpt:
                u = checkpoint(self._query_block, i, u, xq, nq, qmask, nbr, st, None, use_reentrant=False)
            else:
                u = self._query_block(i, u, xq, nq, qmask, nbr, st, None if preps is None else preps[i])
        return self.norm(u) * qm, xq, nq

    def decode_queries(self, batch, st) -> dict:
        """All N RWGs as queries (chunks of model.query_chunk; exact): dict(u (B,N,D), x, n (B,N,3), mask (B,N)).
        Once per (design, frequency)."""
        if "rwg_feat" not in batch:
            raise KeyError("decoder=query decodes all RWGs without q_idx: needs the per-RWG features (data.fine_features=true)")
        feat = batch["rwg_feat"].to(batch["tok_feat"].dtype)
        mask, nbr = batch["rwg_mask"], batch["interp_idx"]
        mean_sup = self._mean_support(batch)
        ckpt = self.cfg["grad_checkpoint"] and self.training and torch.is_grad_enabled()
        preps = None if ckpt else [self._query_prep(i, st) for i in range(len(self.blocks))]
        N = feat.shape[1]
        step = max(1, int(self.cfg["query_chunk"]))
        us, xs, ns = [], [], []
        for a in range(0, N, step):
            sl = slice(a, min(N, a + step))
            u, x, n = self.query_states(st, feat[:, sl], nbr[:, sl], mask[:, sl], mean_sup, preps)
            us.append(u), xs.append(x), ns.append(n)
        return dict(u=torch.cat(us, 1), x=torch.cat(xs, 1), n=torch.cat(ns, 1), mask=mask, nbr=nbr, h=st["h"], batch=batch)

    def _query_coeff_train(self, batch, st, quad, k, khat, e, pol, kL_emb, src=None) -> torch.Tensor:
        """Training batch with q_idx: query coefficients complex (B,E,Q) of the excitations khat/e/pol (B,E,.). src
        (head=linear): token states of at least these excitations, already computed for the far field."""
        q_idx = batch["q_idx"].long()
        B, Q = q_idx.shape
        ar = torch.arange(B, device=q_idx.device)[:, None]
        qmask = batch["q_mask"].bool() if "q_mask" in batch else torch.ones(B, Q, dtype=torch.bool, device=q_idx.device)
        feat = batch["q_feat"] if "q_feat" in batch else batch["rwg_feat"][ar, q_idx]
        nbr = batch["interp_idx"][ar, q_idx]                                   # (B,Q,K)
        u, xq, nq = self.query_states(st, feat.to(batch["tok_feat"].dtype), nbr, qmask, self._mean_support(batch))
        qctx = dict(u=u, x=xq, n=nq, mask=qmask, nbr=nbr, h=st["h"], batch=batch)
        nu, mid = quad.nu[ar, q_idx], quad.mid[ar, q_idx]
        ech = max(1, int(self.cfg["exc_chunk"]))
        res = []
        for s0 in range(0, khat.shape[1], ech):
            sl = slice(s0, min(khat.shape[1], s0 + ech))
            if src is not None:
                C = src[0][1].shape[-1]
                qctx["src"] = [(z.unflatten(-1, (-1, C // z.shape[1]))[..., sl, :].flatten(-2), W[:, :, sl]) for z, W in src]
            fn = self._query_coef_fn(qctx, nu, mid, k, khat[:, sl], e[:, sl], pol[:, sl], kL_emb)
            res.append(fn(0, Q))
        return torch.complex(torch.cat([r[0] for r in res], 1), torch.cat([r[1] for r in res], 1))

    def _token_coeff(self, Jre, Jim, batch, quad, k, khat) -> torch.Tensor:
        """Token-path coefficients at the token RWGs (batch tok_rwg): nu . J~_tok exp(-j k khat . mid), complex
        (B,E,T), no interpolation; 0 at padded tokens."""
        with torch.autocast(device_type=Jre.device.type, enabled=False):
            tr = batch["tok_rwg"].long()
            ar = torch.arange(tr.shape[0], device=tr.device)[:, None]
            nu, mid = quad.nu[ar, tr].float()[:, None], quad.mid[ar, tr].float()
            m = batch["tok_mask"][:, None].float()
            er, ei = (Jre.float() * nu).sum(-1) * m, (Jim.float() * nu).sum(-1) * m
            arg = -k.float()[:, None, None] * torch.einsum("bcx,bex->bec", mid, khat.float())
            cs, sn = torch.cos(arg), torch.sin(arg)
            return torch.complex(er * cs - ei * sn, er * sn + ei * cs)

    # ------------------------------------------------------------------------------------------ forward
    def forward(self, batch, return_coefficients: bool = True):
        """Returns dict: F complex (B,K,2), sigma (B,K,2) [m^2], sigma_norm = sigma/lambda^2, and (if the batch has
        coefficient labels) coeff complex (B,Kc,N) for the first Kc excitations (data.py puts them first).

        decoder=query: a batch with q_idx (training) adds coeff_q complex (B,Kq,Q) at the query RWGs and (with
        tok_rwg) coeff_tok complex (B,Kq,T) of the token path at the token RWGs for the first Kq excitations
        (Kq = q_coef_re.shape[1], else coef_mask.shape[1]); the far field comes from the token interp path. Without
        q_idx all RWGs are decoded as queries: coeff (B,Kc,N) from the query path, far field from the query
        coefficients (model.query_farfield) or from the interp path. A compact training batch (data.compact) gives
        coeff_q and coeff_tok only, no far field."""
        c = self.cfg
        dev = batch["tok_feat"].device
        dtype = batch["tok_feat"].dtype
        self._amp = _amp_state(dev.type)
        query = c["decoder"] == "query"
        h, st = self.encode(batch, keep_states=True) if query else (self.encode(batch), None)
        fctx = self._fine_context(batch, h) if c["decoder"] == "xattn" else None
        B, K = batch["exc_theta"].shape
        k = self.wavenumber(batch)
        kL = (k * batch["L"].to(torch.float64)).to(dtype)
        kL_emb = self.freq(kL)
        theta, phi = torch.deg2rad(batch["exc_theta"].to(dtype)), torch.deg2rad(batch["exc_phi"].to(dtype))
        khat_all, e_all = incident_vectors(theta, phi, batch["exc_pol"])
        rwg = {key: batch[f"rwg_{key}"].long() for key in RWG_KEYS}
        quad = rwg_quadrature(batch["verts"], batch["tris"].long(), rwg, batch["rwg_mask"], c["rule_points"], dtype=dtype)
        _, Q = quad.pts.shape[1], quad.pts.shape[2]
        kc = int(batch["coef_re"].shape[1]) if (return_coefficients and "coef_re" in batch) else 0
        has_q = query and "q_idx" in batch
        kq = 0                                   # excitations with query / token coefficients (training batch)
        if has_q and return_coefficients:
            kq = int(batch["q_coef_re"].shape[1]) if "q_coef_re" in batch else \
                int(batch["coef_mask"].shape[1]) if "coef_mask" in batch else 0
        no_ff = has_q and "mean_support" in batch    # compact training batch (no loss on the far field): currents only
        if no_ff:
            K = kq
        full_q = query and not has_q             # eval / inference: all RWGs are queries
        q_ff = full_q and bool(c["query_farfield"])
        qctx = self.decode_queries(batch, st) if (full_q and (q_ff or kc > 0)) else None
        ck = int(batch["interp_idx"].shape[2])
        ckpt = c["grad_checkpoint"] and self.training and torch.is_grad_enabled()
        Fs, coeff, tokJ, src = [], None, None, None
        ech = max(int(c["exc_chunk"]), kc, kq)
        for s0 in range(0, K, ech):
            sl = slice(s0, min(K, s0 + ech))
            kh, ee, pl = khat_all[:, sl], e_all[:, sl], batch["exc_pol"][:, sl]
            E = kh.shape[1]
            if q_ff:
                fn = self._query_coef_fn(qctx, quad.nu, quad.mid, k, kh, ee, pl, kL_emb)
            else:
                if c["head"] == "linear":    # recomputes per block; its token states also serve the queries
                    Jre, Jim, s = self._linear_currents(h, batch, kh, ee, bool(c["po_residual"]), sources=True)
                    G, src = None, s if s0 == 0 and kq > 0 else src
                elif ckpt:
                    Jre, Jim, G = checkpoint(self._token_currents, h, batch, kh, ee, pl, kL_emb, use_reentrant=False)
                else:
                    Jre, Jim, G = self._token_currents(h, batch, kh, ee, pl, kL_emb)
                if s0 == 0 and kq > 0 and "tok_rwg" in batch:
                    tokJ = (Jre[:, :kq], Jim[:, :kq], kh[:, :kq])
                if no_ff:
                    continue
                fine = None if fctx is None else dict(fctx, e=ee, cond=self._exc_cond(kh, ee, pl, kL_emb))
                fn = self._fine_coef_fn(Jre, Jim, batch, quad, k, kh, G, fine)
            store = []
            if s0 == 0 and kc > 0 and (q_ff or not full_q):     # full_q without q_ff: coeff from the queries below
                def capture(a, b, _fn=fn, _store=store):
                    r = _fn(a, b)
                    _store.append((r[0][:, :kc], r[1][:, :kc]))
                    return r
                cfn = capture
            else:
                cfn = fn
            per = max(Q, 6 * ck, 24 * ck * int(c["enrich_waves"]), 3 * int(c["dec_head_dim"]) if fctx is not None else 0,
                      self._query_per() if q_ff else 0)
            chunk = c["fine_chunk"] or max(64, self._elements() // max(1, B * E * per))
            rh, _, _ = sph_vectors(theta[:, sl], phi[:, sl])
            with torch.autocast(device_type=dev.type, enabled=False):
                nvec = radiation_vector(cfn, quad, k.to(dtype), rh.float(), chunk, c["grad_checkpoint"], self._ff_kernel)
                Fs.append(far_field_from_radiation(nvec, quad, k, theta[:, sl], phi[:, sl]))
            if store:
                coeff = torch.complex(torch.cat([a for a, _ in store], dim=-1), torch.cat([b for _, b in store], dim=-1))
        if full_q and not q_ff and kc > 0:
            coeff = self._query_coeff_all(qctx, quad, k, khat_all[:, :kc], e_all[:, :kc], batch["exc_pol"][:, :kc], kL_emb)
        out = {}
        if not no_ff:
            F = torch.cat(Fs, dim=1)
            Fc = F.to(torch.complex64) if dtype == torch.float32 else F
            sigma = 4.0 * math.pi * (Fc.real ** 2 + Fc.imag ** 2)
            lam2 = (2.0 * math.pi / k).to(sigma.dtype) ** 2
            out = {"F": Fc, "sigma": sigma, "sigma_norm": sigma / lam2[:, None, None]}
        if coeff is not None:
            out["coeff"] = coeff
        if kq > 0:
            out["coeff_q"] = self._query_coeff_train(batch, st, quad, k, khat_all[:, :kq], e_all[:, :kq],
                                                     batch["exc_pol"][:, :kq], kL_emb, src)
            if tokJ is not None:
                out["coeff_tok"] = self._token_coeff(tokJ[0], tokJ[1], batch, quad, k, tokJ[2])
        return out

    @torch.no_grad()
    def predict_coefficients(self, batch, chunk_exc: int = 8):
        """Fine RWG coefficients (B, K, N) complex64 on the CPU for all excitations of the batch (export_guess);
        decoder=query: the query-path coefficients (needs batch rwg_feat)."""
        dtype = batch["tok_feat"].dtype
        self._amp = _amp_state(batch["tok_feat"].device.type)
        query = self.cfg["decoder"] == "query"
        h, st = self.encode(batch, keep_states=True) if query else (self.encode(batch), None)
        fctx = self._fine_context(batch, h) if self.cfg["decoder"] == "xattn" else None
        k = self.wavenumber(batch)
        kL_emb = self.freq((k * batch["L"].to(torch.float64)).to(dtype))
        theta, phi = torch.deg2rad(batch["exc_theta"].to(dtype)), torch.deg2rad(batch["exc_phi"].to(dtype))
        khat_all, e_all = incident_vectors(theta, phi, batch["exc_pol"])
        rwg = {key: batch[f"rwg_{key}"].long() for key in RWG_KEYS}
        quad = rwg_quadrature(batch["verts"], batch["tris"].long(), rwg, batch["rwg_mask"], self.cfg["rule_points"], dtype=dtype)
        B, K = theta.shape
        N = quad.pts.shape[1]
        res = torch.zeros(B, K, N, dtype=torch.complex64)
        qctx = self.decode_queries(batch, st) if query else None
        for s0 in range(0, K, chunk_exc):
            sl = slice(s0, min(K, s0 + chunk_exc))
            kh, ee = khat_all[:, sl], e_all[:, sl]
            pl = batch["exc_pol"][:, sl]
            if query:                    # query path: every RWG decoded by the network itself (no interpolation)
                fn = self._query_coef_fn(qctx, quad.nu, quad.mid, k, kh, ee, pl, kL_emb)
                step = self._query_chunk_len(B, kh.shape[1])
                for a in range(0, N, step):
                    cr, ci = fn(a, min(N, a + step))
                    res[:, sl, a:a + cr.shape[-1]] = torch.complex(cr, ci).cpu()
                continue
            Jre, Jim, G = self._token_currents(h, batch, kh, ee, pl, kL_emb)
            fine = None if fctx is None else dict(fctx, e=ee, cond=self._exc_cond(kh, ee, pl, kL_emb))
            fn = self._fine_coef_fn(Jre, Jim, batch, quad, k, kh, G, fine)
            per = max(24, 3 * int(self.cfg["dec_head_dim"]) if fctx is not None else 0)
            step = max(1024, self._elements() // max(1, B * kh.shape[1] * per))
            for a in range(0, N, step):
                b = min(N, a + step)
                cr, ci = fn(a, b)
                res[:, sl, a:b] = torch.complex(cr, ci).cpu()
        return res
