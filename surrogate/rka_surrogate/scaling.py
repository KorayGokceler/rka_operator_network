"""Scaling study: memory / time of the surrogate for N = 50k ... 1M fine RWG unknowns (synthetic UV-sphere geometry).

    python -m rka_surrogate.scaling --sizes 50000 200000 1000000 --tokens 4096 --exc 4 --threads 2

Measures (CPU, one design, untrained model): design preprocessing (features, token selection, interpolation operator),
the far-field + interpolation forward pass per excitation (chunked, never materialising an N x N_obs tensor),
and a forward+backward step with gradient checkpointing for the smaller sizes; peak host RSS. `estimate_gpu_bytes`
gives the analytic GPU footprint (fp32 or bf16/fp16 autocast); gpu_cost.py the trace-based time model.
On a GPU (owner's command, docs/research/gpu-efficiency.md):
    python -m rka_surrogate.scaling --device cuda --precision bf16 --sizes 66000 250000 1000000 --token-ratio 0.124 \
        --anchors 1024 --fused --exc 32 --backward-max 1000000
"""
from __future__ import annotations

import argparse
import resource
import time

import numpy as np
import torch

from .data import RWG_KEYS, build_design_cache, collate
from .farfield import DEFAULT_ELEMENTS
from .inference import build_model
from .model import DEFAULT_MODEL
from .rwg import build_rwg_topology
from .tools.meshgen import uv_sphere


def estimate_gpu_bytes(N: int, T: int, E: int, dim: int = 128, exc_chunk: int = 16, rule_points: int = 6, k: int = 4,
                       training: bool = False, head_layers: int = 2, n_blocks: int = 3, act_bytes: int = 4,
                       knn: int = 8, n_anchors: int = 256, B: int = 1, Kc: int = 2, grad_checkpoint: bool = True,
                       fused: bool = False, n_params: int = 800_000) -> dict:
    """Analytic GPU footprint (bytes) of one forward (training: forward + backward + AdamW state) for B designs with N
    fine RWGs, T tokens, E excitations. act_bytes = 2 for bf16/fp16 autocast (the far-field / phase part is always
    fp32). Checked against the CPU op trace (gpu_cost.trace_step, live-tensor peak) at N = 33k..250k, T = 4k..33k,
    E = 8..32 (docs/research/gpu-efficiency.md): conservative by ~1.2-2x. Not included: CUDA context (~0.3-0.5 GB)
    and allocator fragmentation (~10-20 %)."""
    Q = 2 * rule_points
    Nt = int(round(2 * N / 3))
    D, H = dim, dim
    # per design, kept: quadrature points/weights (fp32), mid/nu/length, interpolation (int64 after .long() + w),
    # RWG index tensors (int32 + int64 copies), triangles, the batch itself
    static = B * (N * (Q * 3 * 4 * 2 + 7 * 4 + k * (4 + 8 + 4) + 6 * (4 + 8)) + Nt * 3 * 12)
    quad_transient = B * N * Q * 3 * 8 * 4                                   # fp64 build of the quadrature (start only)
    per = max(Q, 6 * k)
    chunk = max(64, (1 << 24) // max(1, B * exc_chunk * per))
    ff_elems = B * exc_chunk * min(chunk, N) * Q
    far = int(ff_elems * 4 * 4 * (1.5 if training else 1))                   # cos, sin, wr, wi (+ backward temps)
    edges = knn * T
    trunk = B * (T * D * act_bytes * (8 + 4 * n_blocks) + edges * D * act_bytes * (3 if fused else 6))
    # (anchor attention: SDPA memory-efficient kernel, no T x A probability matrix is stored)
    xc = exc_chunk
    head = B * xc * T * (H * act_bytes * (head_layers + (1 if fused else 3)) + (11 + 6 * 3) * 4)
    out = dict(static=static, quad_build_transient=quad_transient, far_field_chunk=far, trunk=trunk, head=head)
    if training:
        out["trunk"] = trunk * (1 if grad_checkpoint else n_blocks) + B * n_blocks * 3 * T * D * 4   # saved block inputs
        out["saved_per_exc"] = B * E * (N * (k * 3 * 4 * 2 + 4 * 4) + T * 3 * 4 * 2)   # interpolation gathers, phases, J~
        out["saved_coefficients"] = B * Kc * N * 8 * 2                       # Kc coefficient predictions + labels
        out["params_grads_adam"] = n_params * 4 * 4
    else:
        out["params"] = n_params * 4
    out["total"] = sum(v for kk, v in out.items() if kk != "quad_build_transient") + max(0, quad_transient - far - head)
    return out


def _item(cache, n, freq, E):
    th = np.full(E, 90.0, np.float32)
    ph = np.linspace(0, 180, E, dtype=np.float32)
    return dict(design=0, freq_idx=0, verts=cache.vertices, tris=cache.triangles, L=cache.L, center=cache.center, freq_hz=freq,
                tok_feat=cache.tok_feat, tok_x=cache.tok_x, tok_n=cache.tok_n, tok_w=cache.tok_w, tok_spacing=cache.tok_spacing,
                edge_index=cache.edge_index, interp_idx=cache.interp_idx, interp_w=cache.interp_w,
                exc_theta=th, exc_phi=ph, exc_pol=np.zeros(E, np.int64), exc_mask=np.ones(E, bool), exc_id=np.arange(E),
                sigma=np.ones((E, 2), np.float32), F_re=np.ones((E, 2), np.float32), F_im=np.zeros((E, 2), np.float32),
                **{f"rwg_{k}": cache.rwg[k] for k in RWG_KEYS})


def run(sizes, tokens: int, exc: int, freq_hz: float, threads: int, backward_max: int, rule_points: int,
        device: str = "cpu", precision: str = "fp32", anchors: int = 0, fused: bool = False, token_ratio: float = 0.0) -> list[dict]:
    """device cuda: times with synchronisation and reports torch.cuda.max_memory_allocated per phase; precision
    bf16/fp16 = autocast; anchors > 0: anchor backbone with precomputed anchors; token_ratio > 0: T = ratio * N."""
    from contextlib import nullcontext
    from .data import to_device
    torch.set_num_threads(threads)
    dev = torch.device(device)
    cuda = dev.type == "cuda"
    sync = (lambda: torch.cuda.synchronize(dev)) if cuda else (lambda: None)           # noqa: E731
    dt = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    amp = (lambda: torch.autocast(dev.type, dtype=dt)) if dt is not None else nullcontext   # noqa: E731
    rows = []
    for n_target in sizes:
        t0 = time.perf_counter()
        v, t = uv_sphere(n_target, radius=0.3)
        rwg = build_rwg_topology(t)
        N = rwg["tri_plus"].size
        t_mesh = time.perf_counter() - t0
        t0 = time.perf_counter()
        T = int(token_ratio * N) if token_ratio > 0 else tokens
        cache = build_design_cache(v, t, rwg, dict(token_budget=T, token_method="auto", knn=8, interp_k=4,
                                                   anchors=anchors or None))
        t_cache = time.perf_counter() - t0

        def mk(E):
            it = _item(cache, N, freq_hz, E)
            if cache.anchor_idx is not None:
                it.update(anchor_idx=cache.anchor_idx, anchor_valid=cache.anchor_valid, anchor_mass=cache.anchor_mass)
            return to_device(collate([it]), dev)

        batch = mk(exc)
        mcfg = dict(rule_points=rule_points, grad_checkpoint=True, fused_head=fused, fused_mp=fused)
        if anchors:
            mcfg.update(backbone="anchor", n_anchors=anchors)
        m = build_model(mcfg).to(dev)
        m.eval()
        with torch.no_grad(), amp():
            m(mk(2), return_coefficients=False)                  # warm-up (thread pools, allocator, kernels)
            sync()
            if cuda:
                torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            h = m.encode(batch)
            sync()
            t_trunk = time.perf_counter() - t0
            t0 = time.perf_counter()
            m(batch, return_coefficients=False)
            sync()
            t_fwd = time.perf_counter() - t0
        row = dict(N=N, tokens=cache.n_tokens, exc=exc, t_mesh_s=t_mesh, t_preprocess_s=t_cache, t_trunk_s=t_trunk,
                   t_forward_s=t_fwd, s_per_exc=(t_fwd - t_trunk) / exc, ms_per_exc_per_100k=1e3 * (t_fwd - t_trunk) / exc / (N / 1e5),
                   rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
        if cuda:
            row["gpu_peak_infer_gb"] = torch.cuda.max_memory_allocated(dev) / 1e9
        if N <= backward_max:
            m.train()
            if cuda:
                torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            with amp():
                out = m(batch, return_coefficients=False)
                loss = out["sigma_norm"].log1p().sum()
            loss.backward()
            sync()
            row["t_fwd_bwd_s"] = time.perf_counter() - t0
            if cuda:
                row["gpu_peak_train_gb"] = torch.cuda.max_memory_allocated(dev) / 1e9
        for name, E in (("T4_16GB", 100), ("A100_40GB", 400)):
            row[f"gpu_infer_GB_E{E}"] = estimate_gpu_bytes(N, cache.n_tokens, E, rule_points=rule_points, exc_chunk=16)["total"] / 1e9
        row["gpu_train_GB"] = estimate_gpu_bytes(N, cache.n_tokens, 32, rule_points=rule_points, training=True, exc_chunk=16)["total"] / 1e9
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        del batch, cache, v, t, rwg
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="+", type=int, default=[50_000, 200_000, 1_000_000])
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--exc", type=int, default=16)
    ap.add_argument("--freq-hz", type=float, default=3.0e9)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--backward-max", type=int, default=200_000)
    ap.add_argument("--rule-points", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--anchors", type=int, default=0, help="> 0: anchor backbone with this many (precomputed) anchors")
    ap.add_argument("--fused", action="store_true", help="model.fused_head + model.fused_mp")
    ap.add_argument("--token-ratio", type=float, default=0.0, help="> 0: T = ratio * N (overrides --tokens)")
    a = ap.parse_args(argv)
    run(a.sizes, a.tokens, a.exc, a.freq_hz, a.threads, a.backward_max, a.rule_points, a.device, a.precision, a.anchors,
        a.fused, a.token_ratio)


if __name__ == "__main__":
    main()
