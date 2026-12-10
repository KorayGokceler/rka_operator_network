"""Scaling study: memory / time of the surrogate for N = 50k ... 1M fine RWG unknowns (synthetic UV-sphere geometry).

    python -m rka_surrogate.scaling --sizes 50000 200000 1000000 --tokens 4096 --exc 4 --threads 2

Measures (CPU, one design, untrained model): design preprocessing (features, token selection, interpolation operator),
the far-field + interpolation forward pass per excitation (chunked, never materialising an N x N_obs tensor),
and a forward+backward step with gradient checkpointing for the smaller sizes; peak host RSS. `estimate_gpu_bytes`
gives the analytic GPU footprint (fp32) used for the T4 16 GB / A100 40 GB estimates.
"""
from __future__ import annotations

import argparse
import resource
import time

import numpy as np
import torch

from .data import RWG_KEYS, build_design_cache, collate
from .farfield import DEFAULT_ELEMENTS
from .model import DEFAULT_MODEL, RcsOperator
from .rwg import build_rwg_topology
from .tools.meshgen import uv_sphere


def estimate_gpu_bytes(N: int, T: int, E: int, dim: int = 128, exc_chunk: int = 16, rule_points: int = 6, k: int = 4,
                       training: bool = False, head_layers: int = 2, n_blocks: int = 3) -> dict:
    """Analytic fp32 GPU footprint (bytes) of one design with N fine RWGs, T tokens, E excitations per forward."""
    Q = 2 * rule_points
    Nt = int(round(2 * N / 3))
    static = N * Q * 3 * 4 * 2 + N * (3 + 3 + 1) * 4 + N * k * 8 + N * 6 * 8 + Nt * 3 * 12 + 2 * N * 4 * 3  # quad pts/wf, mid/nu/len, interp, rwg idx (long), tris, misc
    chunk = max(64, DEFAULT_ELEMENTS // max(1, exc_chunk * max(Q, 6 * k)))
    far = exc_chunk * chunk * max(Q, 6 * k) * 4 * 6                       # arg, cos, sin, wr, wi (+ gathered J) per chunk
    trunk = T * dim * 4 * (6 * n_blocks + 8) + T * 4 * 4 * (dim + 40)    # activations of the trunk (inference)
    head = exc_chunk * T * (dim * (2 + head_layers) + 11 + 4 + 3 * 2 * 3) * 4
    out = dict(static=static, quad_build_transient=N * Q * 3 * 8 * 5, far_field_chunk=far, trunk=trunk, head=head)
    if training:
        out["trunk"] *= 3
        out["head"] = exc_chunk * T * 3 * 2 * 4 * 2 + head       # checkpointed: J~ stored, head recomputed once
        out["saved_coefficients"] = 2 * 4 * N * 2                 # Kc = 2 coefficient excitations (labels + preds)
    out["total"] = sum(out.values())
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


def run(sizes, tokens: int, exc: int, freq_hz: float, threads: int, backward_max: int, rule_points: int) -> list[dict]:
    torch.set_num_threads(threads)
    rows = []
    for n_target in sizes:
        t0 = time.perf_counter()
        v, t = uv_sphere(n_target, radius=0.3)
        rwg = build_rwg_topology(t)
        N = rwg["tri_plus"].size
        t_mesh = time.perf_counter() - t0
        t0 = time.perf_counter()
        cache = build_design_cache(v, t, rwg, dict(token_budget=tokens, token_method="auto", knn=8, interp_k=4))
        t_cache = time.perf_counter() - t0
        batch = collate([_item(cache, N, freq_hz, exc)])
        m = RcsOperator(rule_points=rule_points, grad_checkpoint=True)
        m.eval()
        with torch.no_grad():
            warm = collate([_item(cache, N, freq_hz, 2)])        # warm-up (thread pools, allocator)
            m(warm, return_coefficients=False)
            t0 = time.perf_counter()
            h = m.encode(batch)
            t_trunk = time.perf_counter() - t0
            t0 = time.perf_counter()
            m(batch, return_coefficients=False)
            t_fwd = time.perf_counter() - t0
        row = dict(N=N, tokens=cache.n_tokens, exc=exc, t_mesh_s=t_mesh, t_preprocess_s=t_cache, t_trunk_s=t_trunk,
                   t_forward_s=t_fwd, s_per_exc=(t_fwd - t_trunk) / exc, ms_per_exc_per_100k=1e3 * (t_fwd - t_trunk) / exc / (N / 1e5),
                   rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
        if N <= backward_max:
            m.train()
            t0 = time.perf_counter()
            out = m(batch, return_coefficients=False)
            out["sigma_norm"].log1p().sum().backward()
            row["t_fwd_bwd_s"] = time.perf_counter() - t0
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
    a = ap.parse_args(argv)
    run(a.sizes, a.tokens, a.exc, a.freq_hz, a.threads, a.backward_max, a.rule_points)


if __name__ == "__main__":
    main()
