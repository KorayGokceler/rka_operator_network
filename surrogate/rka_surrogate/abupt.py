"""AbuptOperator (model.arch = abupt): Anchored-Branched Universal Physics Transformer (AB-UPT, Alkin et al., TMLR
2025) for RWG currents, as close to the reference implementation as the problem allows (docs/arsiv/SURROGATE_RESEARCH.md
section 4f).

    geometry branch : G random RWG midpoints, S of them supernodes -> supernode pooling (radius graph, <= K neighbours,
                      "relpos" messages MLP([sincos(dx, dy, dz, |d|), n_nbr]), mean over the neighbours, concat
                      sincos(abs pos of the supernode), Linear(2D -> D)) -> geo_blocks self-attention blocks = Z_g
    anchor branch   : A uniformly sampled RWGs (resampled per item and call in training): MLP([sincos(x), rwg
                      features]) -> "p" block (cross-attention to Z_g) -> (n_blocks - 1) self-attention blocks
                      (full attention among the anchors)
    queries         : any other RWGs, through the SAME blocks with the SAME weights; in the self-attention blocks they
                      only attend to the anchors (q from the query, k / v from the anchors) -> never influence anchors
                      or each other, so all N RWGs are decoded in chunks of query_chunk (exact)
    head            : model.ExcitationHead (shared with RcsOperator): per (point, excitation) FiLM by (khat, e, pol, kL)
                      -> MLP -> tangential envelope + PO residual -> nu_n projection -> exp(-j k khat.c_n) -> I_n
    far field       : exact over all N RWGs from the decoded coefficients (full mode only)

Faithful to the reference: pre-norm ViT blocks (LayerNorm eps 1e-6, MLP ratio 4, GELU), 3-D RoPE in every attention
(positions mapped to [0, 1000] as their PositionNormalization), Transformer sincos position embedding, both in fp32;
trunc_normal(0.02) init of the Linear weights, zero biases; the perceiver block first, no final norm before the decoder.
Ours: per-RWG features next to sincos(x) at the input, the neighbour normal in the geometry messages, adaLN-style
FiLM (zero-init) of every pre-norm by the kL embedding, the excitation head instead of a single Linear.
"""
from __future__ import annotations

import math
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .farfield import DEFAULT_ELEMENTS
from .features import FEATURE_NAMES
from .layers import FiLM, FrequencyEmbedding
from .model import DEFAULT_MODEL, ExcitationHead, _amp_state, _IDX
from .physics import incident_vectors
from .rwg import RWG_KEYS, rwg_quadrature

DEFAULT_ABUPT = dict(
    dim=192, n_heads=3, n_blocks=12, mlp_ratio=4,      # ViT-tiny; block 0 = perceiver ("p"), 1.. = anchor attention
    geo_blocks=1, geo_max_degree=32,                    # geometry branch: 1 self-attention block; <= 32 neighbours
    dropout=0.0,
    # shared with RcsOperator (same meaning): frequency embedding, excitation head, far-field quadrature, chunking
    cond_dim=64, freq_terms=6, head_dim=128, head_layers=2, po_residual=True, phase_extraction=True,
    exc_chunk=16, fine_chunk=None, rule_points=6, grad_checkpoint=False, fused_head=False, compile=False,
    eval_elements="auto",                               # no-grad decode chunk budget (model.decode_elements)
    query_chunk=8192,                                   # RWGs decoded per query chunk (full mode; memory O(A + chunk))
)
# RcsOperator keys accepted and ignored (the base yamls set them); these must keep their neutral value
_NEUTRAL = dict(head_mix_layers=0, enrich_waves=0, head="film")
_POS = [_IDX[a] for a in "xyz"]
_NRM = [_IDX["n" + a] for a in "xyz"]
N_EXTRA = len(FEATURE_NAMES) - 3                         # per-RWG features besides the position (normals, len, ...)
POS_SCALE = 1000.0                                       # reference PositionNormalization: positions in [0, 1000]


def to_pos1000(x: torch.Tensor) -> torch.Tensor:
    """Normalised positions (x - centre) / L in [-1, 1] -> [0, 1000] in fp32 (the reference position scale)."""
    return ((x.float() + 1.0) * (0.5 * POS_SCALE)).clamp(0.0, POS_SCALE)


# ------------------------------------------------------------------------------------------------ embeddings (fp32)
class SincosEmbed(nn.Module):
    """ContinuousSincosEmbed of the reference: per input dimension sin/cos(x omega_j), omega_j = 1e4^(-2j/d'),
    zero padding to dim. Always fp32 (App. A.6)."""

    def __init__(self, dim: int, ndim: int, max_wavelength: float = 10000.0):
        super().__init__()
        self.dim, self.ndim = dim, ndim
        ndim_padding = dim % ndim
        sincos_padding = ((dim - ndim_padding) // ndim) % 2
        self.padding = ndim_padding + sincos_padding * ndim
        eff = (dim - self.padding) // ndim
        if eff <= 0:
            raise ValueError(f"sincos embedding: dim {dim} too small for {ndim} coordinates")
        self.register_buffer("omega", 1.0 / max_wavelength ** (torch.arange(0, eff, 2, dtype=torch.float32) / eff))

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=coords.device.type, enabled=False):
            out = coords.float().unsqueeze(-1) * self.omega                        # (..., ndim, eff/2)
            emb = torch.cat([torch.sin(out), torch.cos(out)], dim=-1).flatten(-2)  # (..., ndim * eff)
            if self.padding:
                emb = F.pad(emb, (0, self.padding))
        return emb


class RopeFrequency(nn.Module):
    """RopeFrequency of the reference (axial 3-D RoPE): angles x_axis * omega_j for head_dim // 2 rotation pairs
    (unused pairs: angle 0). Returns (cos, sin) (B, P, head_dim // 2) in fp32."""

    def __init__(self, head_dim: int, ndim: int = 3, max_wavelength: float = 10000.0):
        super().__init__()
        ndim_padding = head_dim % ndim
        sincos_padding = ((head_dim - ndim_padding) // ndim) % 2
        self.padding = ndim_padding + sincos_padding * ndim
        eff = (head_dim - self.padding) // ndim
        if eff <= 0 or head_dim % 2:
            raise ValueError(f"RoPE needs an even head_dim >= {2 * ndim}, got {head_dim}")
        self.register_buffer("omega", 1.0 / max_wavelength ** (torch.arange(0, eff, 2, dtype=torch.float32) / eff))

    def forward(self, coords: torch.Tensor):
        with torch.autocast(device_type=coords.device.type, enabled=False):
            ang = (coords.float().unsqueeze(-1) * self.omega).flatten(-2)          # (B, P, ndim * eff/2)
            if self.padding:
                ang = F.pad(ang, (0, self.padding // 2))
            return torch.cos(ang), torch.sin(ang)


def apply_rope(x: torch.Tensor, rope) -> torch.Tensor:
    """Rotate adjacent channel pairs of x (B, h, P, hd) by the angles of rope = (cos, sin) (B, P, hd/2); fp32 math,
    result in x's dtype (the reference's complex multiplication)."""
    cos, sin = rope[0][:, None], rope[1][:, None]
    xf = x.float().reshape(*x.shape[:-1], -1, 2)
    a, b = xf[..., 0], xf[..., 1]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2).type_as(x)


def _attend(q, k, v, key_mask, p: float):
    """softmax(q k^T / sqrt(hd)) v with an optional key padding mask (B, Lk) (None = all valid: flash kernel)."""
    m = None if key_mask is None else key_mask[:, None, None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=m, dropout_p=p)


def _film(h: torch.Tensor, gb) -> torch.Tensor:
    return h * (1.0 + gb[0]) + gb[1]


# ------------------------------------------------------------------------------------------------ blocks
class Mlp(nn.Module):
    def __init__(self, dim: int, ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, ratio * dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(ratio * dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class _Conditioned(nn.Module):
    """adaLN-style frequency conditioning: FiLM (zero-init) of each of the block's n_norms pre-norm outputs."""

    def _init_film(self, dim: int, n_norms: int):
        self.n_norms = n_norms
        self.film = FiLM(dim, n_norms * dim)

    def modulation(self, cond: torch.Tensor):
        """[(gamma, beta) (B, 1, D)] * n_norms from the kL embedding cond (B, D)."""
        g, b = self.film(cond)
        return [(gi[:, None], bi[:, None]) for gi, bi in zip(g.chunk(self.n_norms, -1), b.chunk(self.n_norms, -1))]


class AnchorBlock(_Conditioned):
    """Pre-norm Transformer block with anchor attention (reference TransformerBlock + AnchorAttention): forward() =
    full self-attention among the tokens (anchors, geometry tokens); query() = the same weights for other points that
    attend only to the anchors' keys / values (kv())."""

    def __init__(self, dim: int, n_heads: int, mlp_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        self.dim, self.h, self.hd = dim, n_heads, dim // n_heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, mlp_ratio, dropout)
        self.drop = nn.Dropout(dropout)
        self.p = dropout
        self._init_film(dim, 2)

    def _heads(self, t):
        B, P, _ = t.shape
        return t.view(B, P, -1, self.h, self.hd).permute(2, 0, 3, 1, 4)        # (n, B, h, P, hd)

    def _out(self, x, o, mod):
        B, _, P, _ = o.shape
        x = x + self.drop(self.proj(o.transpose(1, 2).reshape(B, P, self.dim)))
        return x + self.mlp(_film(self.norm2(x), mod[1]))

    def forward(self, x, cond, rope, key_mask=None):
        mod = self.modulation(cond)
        q, k, v = self._heads(self.qkv(_film(self.norm1(x), mod[0])))
        o = _attend(apply_rope(q, rope), apply_rope(k, rope), v, key_mask, self.p if self.training else 0.0)
        return self._out(x, o, mod)

    def kv(self, x, cond, rope):
        """Anchor keys (RoPE applied) and values (B, h, A, hd) from the block input x (B, A, D) of the anchors."""
        mod = self.modulation(cond)
        D = self.dim
        k, v = self._heads(F.linear(_film(self.norm1(x), mod[0]), self.qkv.weight[D:], self.qkv.bias[D:]))
        return apply_rope(k, rope), v

    def query(self, u, cond, rope, kv, key_mask=None):
        """Query points u (B, Q, D) at rope angles of their positions; kv = kv(anchor block input)."""
        mod = self.modulation(cond)
        D = self.dim
        q = self._heads(F.linear(_film(self.norm1(u), mod[0]), self.qkv.weight[:D], self.qkv.bias[:D]))[0]
        o = _attend(apply_rope(q, rope), kv[0], kv[1], key_mask, self.p if self.training else 0.0)
        return self._out(u, o, mod)


class PerceiverBlock(_Conditioned):
    """Reference PerceiverBlock: q = anchors / queries (norm1q), k / v = geometry tokens (norm1kv), RoPE on both."""

    def __init__(self, dim: int, n_heads: int, mlp_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        self.dim, self.h, self.hd = dim, n_heads, dim // n_heads
        self.norm1q = nn.LayerNorm(dim, eps=1e-6)
        self.norm1kv = nn.LayerNorm(dim, eps=1e-6)
        self.q = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, mlp_ratio, dropout)
        self.drop = nn.Dropout(dropout)
        self.p = dropout
        self._init_film(dim, 3)

    def kv(self, z, cond, rope):
        """Keys (RoPE) / values (B, h, S, hd) of the geometry tokens z (B, S, D)."""
        mod = self.modulation(cond)
        B, S, _ = z.shape
        k, v = self.kv_proj(_film(self.norm1kv(z), mod[1])).view(B, S, 2, self.h, self.hd).permute(2, 0, 3, 1, 4)
        return apply_rope(k, rope), v

    def query(self, x, cond, rope, kv, key_mask=None):
        mod = self.modulation(cond)
        B, P, D = x.shape
        q = self.q(_film(self.norm1q(x), mod[0])).view(B, P, self.h, self.hd).transpose(1, 2)
        o = _attend(apply_rope(q, rope), kv[0], kv[1], key_mask, self.p if self.training else 0.0)
        x = x + self.drop(self.proj(o.transpose(1, 2).reshape(B, P, D)))
        return x + self.mlp(_film(self.norm2(x), mod[2]))

    def forward(self, x, z, cond, rope_x, rope_z, key_mask=None):
        return self.query(x, cond, rope_x, self.kv(z, cond, rope_z), key_mask)


class SupernodePooling(nn.Module):
    """Reference SupernodePoolingPosonly, mode "relpos", on a precomputed radius graph: message_e = MLP([sincos(
    x_sn - x_nbr, |x_sn - x_nbr|), n_nbr]) (ours: + the neighbour's mean normal), mean over the <= K neighbours of
    each supernode, concat sincos(x_sn) -> Linear(2D -> D). Positions in the [0, 1000] scale."""

    def __init__(self, dim: int, n_extra: int = 3):
        super().__init__()
        self.pos_embed = SincosEmbed(dim, 3)
        self.rel_pos_embed = SincosEmbed(dim, 4)
        self.message = nn.Sequential(nn.Linear(dim + n_extra, dim), nn.GELU(), nn.Linear(dim, dim))
        self.proj = nn.Linear(2 * dim, dim)

    def forward(self, pos, extra, sn_idx, nbr, nbr_mask):
        """pos (B, G, 3) [0, 1000], extra (B, G, n_extra), sn_idx (B, S), nbr (B, S, K) indices into the G points,
        nbr_mask (B, S, K) -> supernode tokens (B, S, D)."""
        B, S, K = nbr.shape
        ar = torch.arange(B, device=pos.device)
        sn_pos = pos[ar[:, None], sn_idx]                                          # (B, S, 3)
        bi, si, ki = nbr_mask.nonzero(as_tuple=True)                               # edges (sparse: radius graph)
        src = nbr[bi, si, ki]
        d = sn_pos[bi, si] - pos[bi, src]
        msg = self.message(torch.cat([self.rel_pos_embed(torch.cat([d, d.norm(dim=-1, keepdim=True)], -1)),
                                      extra[bi, src].float()], dim=-1))
        dst = bi * S + si
        D = msg.shape[-1]
        agg = torch.zeros(B * S, D, device=pos.device, dtype=torch.float32).index_add_(0, dst, msg.float())
        cnt = torch.zeros(B * S, device=pos.device, dtype=torch.float32).index_add_(
            0, dst, torch.ones_like(dst, dtype=torch.float32))
        agg = (agg / cnt.clamp(min=1.0)[:, None]).view(B, S, D)
        return self.proj(torch.cat([agg, self.pos_embed(sn_pos)], dim=-1))


# ------------------------------------------------------------------------------------------------ model
class AbuptOperator(ExcitationHead, nn.Module):
    """AB-UPT for RWG current coefficients (module docstring). Batch keys (data.py, data.abupt): rwg_feat, rwg_mask,
    a_idx/a_mask, geo_idx/geo_mask, sn_idx/sn_mask, sn_nbr/sn_nbr_mask (+ q_idx/q_mask, a_coef_*/q_coef_*, coef_*)
    and the usual geometry / excitation keys."""

    def __init__(self, **cfg):
        super().__init__()
        cfg = dict(cfg)
        if str(cfg.pop("arch", "abupt") or "abupt").lower() != "abupt":
            raise ValueError("AbuptOperator is model.arch=abupt")
        unknown = set(cfg) - set(DEFAULT_ABUPT) - set(DEFAULT_MODEL)
        if unknown:
            raise ValueError(f"unknown model options {sorted(unknown)}")
        self.ignored = sorted(k for k in cfg if k not in DEFAULT_ABUPT)       # RcsOperator-only keys (base yamls)
        for key, neutral in _NEUTRAL.items():
            if key in cfg and cfg[key] != neutral:
                raise ValueError(f"model.arch=abupt needs {key}={neutral} (per-point head; got {cfg[key]!r})")
        c = deepcopy(DEFAULT_ABUPT)
        c.update({k: v for k, v in cfg.items() if k in DEFAULT_ABUPT})
        if not c["phase_extraction"]:
            raise ValueError("model.arch=abupt needs phase_extraction=true")
        D, H = int(c["dim"]), int(c["n_heads"])
        if D % H or (D // H) % 2:
            raise ValueError(f"dim {D} must be divisible by n_heads {H} with an even head dim")
        if int(c["n_blocks"]) < 1:
            raise ValueError("n_blocks must be >= 1 (block 0 is the cross-attention to the geometry tokens)")
        self.cfg = c
        mr, p = int(c["mlp_ratio"]), float(c["dropout"])
        self.rope = RopeFrequency(D // H, 3)
        # geometry branch
        self.geo_encoder = SupernodePooling(D, 3)
        self.geo_blocks = nn.ModuleList([AnchorBlock(D, H, mr, p) for _ in range(int(c["geo_blocks"]))])
        # anchor / query branch
        self.pos_embed = SincosEmbed(D, 3)
        self.token_encoder = nn.Sequential(nn.Linear(D + N_EXTRA, D), nn.GELU(), nn.Linear(D, D))
        self.blocks = nn.ModuleList([PerceiverBlock(D, H, mr, p)] +
                                    [AnchorBlock(D, H, mr, p) for _ in range(int(c["n_blocks"]) - 1)])

        def init_weights(m):                       # reference init (only Linear + LayerNorm in AB-UPT)
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        for mod in (self.geo_encoder, self.geo_blocks, self.token_encoder, self.blocks):
            mod.apply(init_weights)
        for m in self.modules():                    # FiLM stays zero-initialised (identity conditioning at start)
            if isinstance(m, FiLM):
                nn.init.zeros_(m.proj.weight)
                nn.init.zeros_(m.proj.bias)
        # ours: kL conditioning + excitation head (shared code and init with RcsOperator)
        self.freq = FrequencyEmbedding(D, int(c["freq_terms"]))
        self._build_head(D, c)
        self._amp = (False, torch.bfloat16)
        self._ff_kernel = None
        self._head_compiled = None
        if c["compile"]:
            from .farfield import _chunk_nvec
            self._ff_kernel = torch.compile(_chunk_nvec, dynamic=True)
            self._head_compiled = torch.compile(self._head_mlp_eager, dynamic=True)

    # ------------------------------------------------------------------------------------------ helpers
    def mc_dropout(self, enabled: bool = True) -> None:
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train(enabled)

    def _ckpt(self) -> bool:
        return bool(self.cfg["grad_checkpoint"]) and self.training and torch.is_grad_enabled()

    def _run(self, fn, *args):
        return checkpoint(fn, *args, use_reentrant=False) if self._ckpt() else fn(*args)

    def _embed(self, feat):
        """Anchor / query input tokens from rwg features (B, P, F): MLP([sincos(x), features]) (B, P, D)."""
        return self.token_encoder(torch.cat([self.pos_embed(to_pos1000(feat[..., :3])), feat[..., 3:].float()], -1))

    @staticmethod
    def _key_mask(m: torch.Tensor):
        """Key padding mask for SDPA, or None when every key is valid (no mask: fastest kernel)."""
        m = m.bool()
        return None if bool(m.all()) else m

    @staticmethod
    def _gather(t, idx):
        return t[torch.arange(idx.shape[0], device=idx.device)[:, None], idx]

    # ------------------------------------------------------------------------------------------ encoder
    def encode(self, batch) -> dict:
        """Geometry branch + anchor branch, once per (design, frequency). ctx: cond (kL embedding), geometry tokens
        geo (B,S,D) with rope_g / geo_kmask, the anchors' block inputs hs (for the queries' keys / values), rope_a,
        a_kmask, the final anchor latents u (B,A,D) with x/L, n (B,A,3) and mask (B,A), a_idx."""
        for key in ("rwg_feat", "a_idx", "geo_idx", "sn_idx", "sn_nbr"):
            if key not in batch:
                raise KeyError(f"model.arch=abupt needs batch[{key!r}] (data.abupt, set by config.resolve_derived)")
        c = self.cfg
        feat = batch["rwg_feat"]
        B = feat.shape[0]
        dev = feat.device
        k = self.wavenumber(batch)
        kL = (k * batch["L"].to(torch.float64)).to(feat.dtype)
        cond = self.freq(kL)
        # geometry branch
        geo_idx = batch["geo_idx"].long()
        gf = self._gather(feat, geo_idx)
        pos_g = to_pos1000(gf[..., :3])
        sn_idx = batch["sn_idx"].long()
        sn_mask = batch["sn_mask"].bool() if "sn_mask" in batch else torch.ones_like(sn_idx, dtype=torch.bool)
        Kmax = int(c["geo_max_degree"])
        nbr = batch["sn_nbr"].long()[..., :Kmax]
        nmask = (batch["sn_nbr_mask"].bool()[..., :Kmax] if "sn_nbr_mask" in batch else torch.ones_like(nbr, dtype=torch.bool))
        nmask = nmask & sn_mask[..., None]
        z = self._run(self.geo_encoder, pos_g, gf[..., _NRM], sn_idx, nbr, nmask)
        rope_g = self.rope(self._gather(pos_g, sn_idx))
        geo_kmask = self._key_mask(sn_mask)
        for blk in self.geo_blocks:
            z = self._run(blk, z, cond, rope_g, geo_kmask)
        # anchor branch
        a_idx = batch["a_idx"].long()
        a_mask = batch["a_mask"].bool() if "a_mask" in batch else torch.ones_like(a_idx, dtype=torch.bool)
        fa = self._gather(feat, a_idx)
        rope_a = self.rope(to_pos1000(fa[..., :3]))
        a_kmask = self._key_mask(a_mask)
        h = self._embed(fa)
        h = self._run(self.blocks[0], h, z, cond, rope_a, rope_g, geo_kmask)
        hs = []
        for blk in self.blocks[1:]:
            hs.append(h)
            h = self._run(blk, h, cond, rope_a, a_kmask)
        u = h * a_mask[..., None].to(h.dtype)
        return dict(cond=cond, kL=kL, geo=z, rope_g=rope_g, geo_kmask=geo_kmask, hs=hs, rope_a=rope_a,
                    a_kmask=a_kmask, a_idx=a_idx, u=u, x=fa[..., _POS], n=fa[..., _NRM], mask=a_mask, B=B, device=dev)

    def _query_kv(self, ctx) -> list:
        """Keys / values of every block for the queries: geometry tokens (block 0), anchor block inputs (others).
        Cached in ctx when no graph is recorded (inference: once per (design, frequency))."""
        if "kv" in ctx:
            return ctx["kv"]
        kvs = [self.blocks[0].kv(ctx["geo"], ctx["cond"], ctx["rope_g"])]
        kvs += [blk.kv(hi, ctx["cond"], ctx["rope_a"]) for blk, hi in zip(self.blocks[1:], ctx["hs"])]
        if not torch.is_grad_enabled():
            ctx["kv"] = kvs
        return kvs

    def _query_block(self, i, u, cond, rope_q, kv, kmask):
        return self.blocks[i].query(u, cond, rope_q, kv, kmask)

    def _query_states(self, fq, mq, ctx, kvs):
        """Query trunk for points with features fq (B,P,F), mask mq (B,P) -> u (B,P,D)."""
        rope_q = self.rope(to_pos1000(fq[..., :3]))
        u = self._embed(fq)
        for i in range(len(self.blocks)):
            kmask = ctx["geo_kmask"] if i == 0 else ctx["a_kmask"]
            u = self._run(self._query_block, i, u, ctx["cond"], rope_q, kvs[i], kmask)
        return u * mq[..., None].to(u.dtype)

    def decode_queries(self, batch, ctx, idx=None, mask=None) -> dict:
        """Query latents dict(u (B,P,D), x/L (B,P,3), n (B,P,3), mask (B,P)) of the RWGs idx (B,P) (mask: their
        validity, default rwg_mask[idx]) or, idx None, of ALL N RWGs in chunks of model.query_chunk (exact: a query
        attends only to the geometry tokens and the anchors)."""
        feat = batch["rwg_feat"]
        kvs = self._query_kv(ctx)
        if idx is not None:
            idx = idx.long()
            fq = self._gather(feat, idx)
            mq = (mask.bool() if mask is not None else self._gather(batch["rwg_mask"].bool(), idx))
            return dict(u=self._query_states(fq, mq, ctx, kvs), x=fq[..., _POS], n=fq[..., _NRM], mask=mq)
        rmask = batch["rwg_mask"].bool()
        N = feat.shape[1]
        step = max(1, int(self.cfg["query_chunk"]))
        us = [self._query_states(feat[:, a:a + step], rmask[:, a:a + step], ctx, kvs) for a in range(0, N, step)]
        return dict(u=torch.cat(us, 1), x=feat[..., _POS], n=feat[..., _NRM], mask=rmask)

    # ------------------------------------------------------------------------------------------ outputs
    def _excitations(self, batch, dtype):
        theta, phi = torch.deg2rad(batch["exc_theta"].to(dtype)), torch.deg2rad(batch["exc_phi"].to(dtype))
        khat, e = incident_vectors(theta, phi, batch["exc_pol"])
        return theta, phi, khat, e

    def _quad(self, batch, dtype, idx=None):
        """RWG quadrature of all RWGs, or only nu / mid of the RWGs idx (B,P) (per-RWG quantities: same values)."""
        rwg = {key: batch[f"rwg_{key}"].long() for key in RWG_KEYS}
        mask = batch["rwg_mask"]
        if idx is not None:
            rwg = {key: self._gather(v, idx.long()) for key, v in rwg.items()}
            mask = None
        return rwg_quadrature(batch["verts"], batch["tris"].long(), rwg, mask, self.cfg["rule_points"], dtype=dtype)

    def _point_coeff(self, pts, batch, k, khat, e, pol, cond, idx, dtype):
        """Head coefficients complex (B,E,P) at the points pts = dict(u, x, n, mask) that are the RWGs idx (B,P)."""
        quad = self._quad(batch, dtype, idx)
        ech = max(1, int(self.cfg["exc_chunk"]))
        P = pts["u"].shape[1]
        res = []
        for s0 in range(0, khat.shape[1], ech):
            sl = slice(s0, min(khat.shape[1], s0 + ech))
            res.append(self._query_coef_fn(pts, quad.nu, quad.mid, k, khat[:, sl], e[:, sl], pol[:, sl], cond)(0, P))
        return torch.complex(torch.cat([r[0] for r in res], 1), torch.cat([r[1] for r in res], 1))

    def forward(self, batch, mode: str = "auto", return_coefficients: bool = True):
        """mode "train": coeff_a (B,Kc,A) at the anchors (+ coeff_q (B,Kc,Q) with q_idx), no far field.
        mode "full": all N RWGs decoded as queries -> F, sigma, sigma_norm (all excitations), coeff (B,Kc,N) and, with
        a_idx/q_idx + a_coef_re, coeff_a / coeff_q gathered from it. "auto": train when the model is training on a
        batch with anchor labels / indices and without full coefficient rows, else full."""
        feat = batch["rwg_feat"]
        dev, dtype = feat.device, feat.dtype
        self._amp = _amp_state(dev.type)
        if mode == "auto":
            mode = "train" if (self.training and ("a_coef_re" in batch or "a_idx" in batch)
                               and "coef_re" not in batch) else "full"
        if mode not in ("train", "full"):
            raise ValueError(f"unknown mode {mode!r} (train | full | auto)")
        ctx = self.encode(batch)
        cond = ctx["cond"]
        k = self.wavenumber(batch)
        theta, phi, khat, e = self._excitations(batch, dtype)
        pol = batch["exc_pol"]
        out = {}
        if mode == "train":
            kc = 0
            if return_coefficients:
                kc = int(batch["a_coef_re"].shape[1]) if "a_coef_re" in batch else \
                    int(batch["coef_mask"].shape[1]) if "coef_mask" in batch else 0
            if kc > 0:
                a = dict(u=ctx["u"], x=ctx["x"], n=ctx["n"], mask=ctx["mask"])
                out["coeff_a"] = self._point_coeff(a, batch, k, khat[:, :kc], e[:, :kc], pol[:, :kc], cond,
                                                   ctx["a_idx"], dtype)
                if "q_idx" in batch:
                    q = self.decode_queries(batch, ctx, batch["q_idx"], batch.get("q_mask"))
                    out["coeff_q"] = self._point_coeff(q, batch, k, khat[:, :kc], e[:, :kc], pol[:, :kc], cond,
                                                       batch["q_idx"], dtype)
            return out
        kc = 0
        if return_coefficients:
            for key in ("coef_re", "a_coef_re", "coef_mask"):
                if key in batch:
                    kc = int(batch[key].shape[1])
                    break
        quad = self._quad(batch, dtype)
        qctx = self.decode_queries(batch, ctx)
        F_, coeff = self._points_farfield(qctx, quad, k, theta, phi, khat, e, pol, cond, kc, dtype)
        out.update(self._sigma_outputs(F_, k, dtype))
        if coeff is not None:
            out["coeff"] = coeff
            if "a_coef_re" in batch:
                for name, key, mkey in (("coeff_a", "a_idx", "a_mask"), ("coeff_q", "q_idx", "q_mask")):
                    if key in batch:
                        ix = batch[key].long()
                        g = coeff.gather(2, ix[:, None].expand(-1, kc, -1))
                        out[name] = g * batch[mkey][:, None].to(g.real.dtype) if mkey in batch else g
        return out

    @torch.no_grad()
    def predict_coefficients(self, batch, chunk_exc: int = 8):
        """RWG coefficients (B, K, N) complex64 on the CPU for all excitations (full path: every RWG decoded)."""
        feat = batch["rwg_feat"]
        dtype = feat.dtype
        self._amp = _amp_state(feat.device.type)
        ctx = self.encode(batch)
        qctx = self.decode_queries(batch, ctx)
        k = self.wavenumber(batch)
        theta, phi, khat, e = self._excitations(batch, dtype)
        quad = self._quad(batch, dtype)
        B, K = theta.shape
        N = feat.shape[1]
        res = torch.zeros(B, K, N, dtype=torch.complex64)
        for s0 in range(0, K, chunk_exc):
            sl = slice(s0, min(K, s0 + chunk_exc))
            fn = self._query_coef_fn(qctx, quad.nu, quad.mid, k, khat[:, sl], e[:, sl], batch["exc_pol"][:, sl],
                                     ctx["cond"])
            step = self._query_chunk_len(B, khat[:, sl].shape[1])
            for a in range(0, N, step):
                cr, ci = fn(a, min(N, a + step))
                res[:, sl, a:a + cr.shape[-1]] = torch.complex(cr, ci).cpu()
        return res
