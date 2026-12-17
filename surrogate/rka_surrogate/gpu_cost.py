"""Trace-based GPU time / memory model of one training step or one inference pass (docs/research/gpu-efficiency.md).

The model is run ONCE on the CPU (real shapes, real code path incl. checkpoint recomputation, autocast dtypes) under a
TorchDispatchMode that records every aten op: matmul FLOPs (torch.utils.flop_counter formulas), bytes moved (inputs +
outputs, broadcast inputs counted once), kernel count, and the live tensor bytes over time (peak activation memory).
A roofline per op then predicts the GPU time:

    t_op   = max(flops / (peak_mm(dtype) * eff_mm), bytes / (bandwidth * eff_bw), t_min)
    t_gpu  = sum_op t_op ;   t_cpu = n_kernels * t_launch (eager dispatch, Python)   ;   t_step ~ max(t_gpu, t_cpu)

Efficiencies are assumptions (eff_mm 0.45 tensor cores / 0.6 fp32 SIMT, eff_bw 0.7, t_launch 10 us, t_min 3 us): treat
the prediction as +-2x and calibrate with tools/gpu_profile.py on the real GPU (it prints both).

    python -m rka_surrogate.gpu_cost --N 66000 --T 8192 --E 32 --anchors 1024 --precision bf16 --train
"""
from __future__ import annotations

import argparse
import math
import weakref
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import flop_registry

# --------------------------------------------------------------------------------------------------- GPU table
# Dense peak throughput (TFLOP/s, no sparsity), memory bandwidth (GB/s), memory (GB). bf16 None = not supported in
# hardware (T4: use fp16 + GradScaler). tf32: Ampere+ tensor-core fp32 matmuls (torch.set_float32_matmul_precision).
GPUS = {
    "T4":      dict(fp16=65.0, bf16=None, fp32=8.1, tf32=None, bw=320.0, mem=16.0),
    "L4":      dict(fp16=121.0, bf16=121.0, fp32=30.3, tf32=60.0, bw=300.0, mem=24.0),
    "A10":     dict(fp16=125.0, bf16=125.0, fp32=31.2, tf32=62.5, bw=600.0, mem=24.0),
    "RTX4090": dict(fp16=165.0, bf16=165.0, fp32=82.6, tf32=82.6, bw=1008.0, mem=24.0),
    "A100-40": dict(fp16=312.0, bf16=312.0, fp32=19.5, tf32=156.0, bw=1555.0, mem=40.0),
}
EFF = dict(mm_tc=0.45, mm_simt=0.6, bw=0.7, t_launch_us=10.0, t_min_us=3.0, t_view_us=1.5)

_VIEW_OPS = {"view", "_unsafe_view", "as_strided", "expand", "permute", "t", "transpose", "unsqueeze", "squeeze", "slice",
             "select", "alias", "detach", "split", "split_with_sizes", "unbind", "chunk", "view_as_real", "view_as_complex",
             "_reshape_alias", "unfold", "diagonal", "lift_fresh", "real", "imag", "narrow", "lift_fresh_copy"}
_META_OPS = {"empty", "empty_strided", "empty_like", "sym_size", "sym_stride", "sym_numel", "is_same_size", "_to_copy_meta",
             "set_", "_local_scalar_dense", "size", "stride", "dim", "result_type"}


def _tensors(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (list, tuple)):
        for y in x:
            yield from _tensors(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from _tensors(y)


def _nbytes(t: torch.Tensor) -> int:
    """Bytes a kernel touches for t: its elements, but a broadcast (stride-0) view counts its storage only."""
    try:
        return min(t.numel() * t.element_size(), t.untyped_storage().nbytes())
    except (RuntimeError, NotImplementedError):
        return t.numel() * t.element_size()


@dataclass
class OpStats:
    count: int = 0
    flops: float = 0.0
    bytes: float = 0.0
    lowp_flops: float = 0.0           # FLOPs whose inputs are fp16/bf16 (tensor cores)


@dataclass
class Trace:
    ops: dict = field(default_factory=lambda: defaultdict(OpStats))
    n_views: int = 0
    peak_live: int = 0                # peak bytes of tensors created inside the trace (activations, grads, temps)
    base_bytes: int = 0               # parameters + batch + optimizer state, added by the caller
    seconds_cpu: float = 0.0

    @property
    def n_kernels(self) -> int:
        return sum(s.count for s in self.ops.values())

    def totals(self) -> dict:
        return dict(flops=sum(s.flops for s in self.ops.values()), bytes=sum(s.bytes for s in self.ops.values()),
                    kernels=self.n_kernels, views=self.n_views, peak_live_gb=self.peak_live / 1e9)

    def top(self, n: int = 12, by: str = "bytes"):
        return sorted(self.ops.items(), key=lambda kv: -getattr(kv[1], by))[:n]


class OpTrace(TorchDispatchMode):
    """Records FLOPs / bytes / kernel count per aten op and the peak of live tensor storage created while active."""

    def __init__(self):
        super().__init__()
        self.trace = Trace()
        self._live = 0
        self._refs: dict = {}         # storage key -> [n tensors alive, nbytes]

    def _release(self, key):
        r = self._refs.get(key)
        if r is None:
            return
        r[0] -= 1
        if r[0] <= 0:
            self._live -= r[1]
            del self._refs[key]

    def _track(self, t: torch.Tensor):
        try:
            st = t.untyped_storage()
            key = (st.data_ptr(), st.nbytes())
        except (RuntimeError, NotImplementedError):
            return
        if key[1] == 0:
            return
        r = self._refs.get(key)
        if r is None:
            self._refs[key] = r = [0, key[1]]
            self._live += key[1]
            self.trace.peak_live = max(self.trace.peak_live, self._live)
        r[0] += 1
        try:
            weakref.finalize(t, self._release, key)
        except TypeError:
            r[0] -= 1

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = func.overloadpacket.__name__
        if name in _META_OPS:
            return out
        if name in _VIEW_OPS or func.is_view:
            self.trace.n_views += 1
            for t in _tensors(out):
                self._track(t)
            return out
        st = self.trace.ops[name]
        st.count += 1
        ins = list(_tensors(args)) + list(_tensors(kwargs))
        outs = list(_tensors(out))
        st.bytes += sum(_nbytes(t) for t in ins) + sum(_nbytes(t) for t in outs)
        fn = flop_registry.get(func.overloadpacket)
        if fn is not None:
            try:
                f = float(fn(*args, **kwargs, out_val=out))
            except Exception:                                    # noqa: BLE001 (formula without this overload)
                f = 0.0
            st.flops += f
            if ins and ins[0].dtype in (torch.float16, torch.bfloat16):
                st.lowp_flops += f
        for t in outs:
            self._track(t)
        return out


# --------------------------------------------------------------------------------------------------- prediction
def predict_seconds(trace: Trace, gpu: str, tf32: bool = False, eff: dict | None = None) -> dict:
    """Roofline time of a trace on `gpu` (GPUS key). Per op type the FLOPs/bytes are spread evenly over its calls."""
    e = dict(EFF, **(eff or {}))
    g = GPUS[gpu]
    lowp_peak = (g["bf16"] or g["fp16"]) * 1e12
    f32_peak = (g["tf32"] if (tf32 and g["tf32"]) else g["fp32"]) * 1e12
    f32_eff = e["mm_tc"] if (tf32 and g["tf32"]) else e["mm_simt"]
    bw = g["bw"] * 1e9 * e["bw"]
    t_gpu = 0.0
    parts = {}
    for name, s in trace.ops.items():
        if s.count == 0:
            continue
        t_mm = s.lowp_flops / (lowp_peak * e["mm_tc"]) + (s.flops - s.lowp_flops) / (f32_peak * f32_eff)
        t_mem = s.bytes / bw
        t = max(t_mm, t_mem, s.count * e["t_min_us"] * 1e-6)
        parts[name] = t
        t_gpu += t
    t_cpu = trace.n_kernels * e["t_launch_us"] * 1e-6 + trace.n_views * e["t_view_us"] * 1e-6
    return dict(gpu_s=t_gpu, cpu_dispatch_s=t_cpu, step_s=max(t_gpu, t_cpu), parts=parts)


# --------------------------------------------------------------------------------------------------- synthetic data
def synthetic_batch(N: int, T: int, E: int, B: int = 1, Kc: int = 2, freq_hz: float = 15e9, radius: float = 0.2,
                    anchors: int | None = None, fine_features: bool = False, token_method: str = "auto", seed: int = 0, interp_k: int = 4):
    """Batch of B copies of a UV sphere with ~N RWG unknowns (scaling.py's synthetic design), T tokens, E monostatic
    excitations (theta 90, phi sweep, both pols), Kc coefficient-labelled excitations with random labels."""
    from .data import RWG_KEYS, build_design_cache, collate
    from .rwg import build_rwg_topology
    from .tools.meshgen import uv_sphere
    v, t = uv_sphere(N, radius=radius)
    rwg = build_rwg_topology(t)
    n = rwg["tri_plus"].size
    cache = build_design_cache(v, t, rwg, dict(token_budget=T, token_method=token_method, knn=8, interp_k=interp_k,
                                               fine_features=fine_features, anchors=anchors))
    rng = np.random.default_rng(seed)
    items = []
    for b in range(B):
        ph = np.linspace(0.0, 180.0, max(1, E // 2), dtype=np.float32)
        th = np.full(E, 90.0, np.float32)
        it = dict(design=b, freq_idx=0, verts=cache.vertices, tris=cache.triangles, L=cache.L, center=cache.center,
                  freq_hz=freq_hz, tok_feat=cache.tok_feat, tok_x=cache.tok_x, tok_n=cache.tok_n, tok_w=cache.tok_w,
                  tok_spacing=cache.tok_spacing, edge_index=cache.edge_index, interp_idx=cache.interp_idx,
                  interp_w=cache.interp_w, exc_theta=th, exc_phi=np.resize(np.repeat(ph, 2), E).astype(np.float32),
                  exc_pol=np.resize(np.array([0, 1]), E).astype(np.int64), exc_mask=np.ones(E, bool), exc_id=np.arange(E),
                  sigma=(10 ** rng.uniform(-4, -1, (E, 2))).astype(np.float32),
                  F_re=rng.normal(0, 0.01, (E, 2)).astype(np.float32), F_im=rng.normal(0, 0.01, (E, 2)).astype(np.float32),
                  **{f"rwg_{k}": cache.rwg[k] for k in RWG_KEYS})
        if Kc:
            it.update(coef_re=rng.normal(0, 1e-3, (Kc, n)).astype(np.float32),
                      coef_im=rng.normal(0, 1e-3, (Kc, n)).astype(np.float32), coef_mask=np.ones(Kc, bool))
        if cache.rwg_feat is not None:
            it["rwg_feat"] = cache.rwg_feat
        if cache.anchor_idx is not None:
            it.update(anchor_idx=cache.anchor_idx, anchor_valid=cache.anchor_valid, anchor_mass=cache.anchor_mass)
        items.append(it)
    return collate(items), cache


def _batch_bytes(batch) -> int:
    return sum(v.numel() * v.element_size() for v in batch.values() if torch.is_tensor(v))


def trace_step(model, batch, train: bool = True, amp_dtype=None, loss_cfg: dict | None = None,
               return_coefficients: bool = True) -> Trace:
    """Trace one training step (forward + loss + backward; AdamW update added analytically) or one inference forward
    (train=False, no grad) on the CPU. amp_dtype: torch.bfloat16 / torch.float16 emulates the GPU autocast dtypes."""
    import time
    from .losses import compute_loss
    model.train(train)
    params = [p for p in model.parameters()]
    n_par = sum(p.numel() for p in params)
    tr = OpTrace()
    amp = torch.autocast("cpu", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    t0 = time.perf_counter()
    with tr:
        if train:
            with amp:
                out = model(batch, return_coefficients=return_coefficients)
                loss = compute_loss(out, batch, loss_cfg or {})["total"]
            loss.backward()
            del out, loss
        else:
            with torch.no_grad(), amp:
                out = model(batch, return_coefficients=False)
            del out
    trace = tr.trace
    trace.seconds_cpu = time.perf_counter() - t0
    # parameters (fp32) + grads + AdamW moments (training) + the batch on the device
    trace.base_bytes = n_par * 4 * (4 if train else 1) + _batch_bytes(batch)
    if train:      # fused AdamW: ~ 4 reads + 3 writes of fp32 per parameter, a handful of kernels
        st = trace.ops["adamw (analytic)"]
        st.count += 4
        st.bytes += 7 * 4 * n_par
    return trace


def report(trace: Trace, label: str, gpus=None, tf32: bool = False) -> list[dict]:
    rows = []
    tot = trace.totals()
    for g in gpus or GPUS:
        p = predict_seconds(trace, g, tf32=tf32)
        mem = (trace.peak_live + trace.base_bytes) / 1e9
        rows.append(dict(case=label, gpu=g, step_ms=1e3 * p["step_s"], gpu_ms=1e3 * p["gpu_s"], cpu_ms=1e3 * p["cpu_dispatch_s"],
                         steps_per_h=3600.0 / max(p["step_s"], 1e-9), mem_gb=mem, fits=mem < 0.9 * GPUS[g]["mem"] - 0.5,
                         gflop=tot["flops"] / 1e9, gbytes=tot["bytes"] / 1e9, kernels=tot["kernels"]))
    return rows


def main(argv=None):
    from .model import RcsOperator
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=66000)
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--E", type=int, default=32, help="excitations per item (train) / per forward (inference)")
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--Kc", type=int, default=2)
    ap.add_argument("--anchors", type=int, default=1024)
    ap.add_argument("--precision", default="bf16", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--fused-head", action="store_true")
    ap.add_argument("--precompute-anchors", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--exc-chunk", type=int, default=16)
    ap.add_argument("--decoder", default="interp")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--freq-hz", type=float, default=15e9)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--top", type=int, default=0, help="print the N most expensive op types (bytes)")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    batch, _ = synthetic_batch(a.N, a.T, a.E, a.B, a.Kc if a.train else 0, a.freq_hz,
                               anchors=a.anchors if a.precompute_anchors else None, fine_features=a.decoder in ("xattn", "anchored"))
    torch.manual_seed(0)
    m = RcsOperator(backbone="anchor", n_anchors=a.anchors, dim=a.dim, head_dim=a.dim, fused_head=a.fused_head,
                    grad_checkpoint=a.grad_checkpoint, exc_chunk=a.exc_chunk, decoder=a.decoder)
    for p in m.head_out.parameters():
        torch.nn.init.normal_(p, std=0.02)
    dt = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[a.precision]
    tr = trace_step(m, batch, train=a.train, amp_dtype=dt)
    label = f"N={batch['rwg_mask'].shape[1]} T={batch['tok_feat'].shape[1]} E={a.E} B={a.B} {a.precision} {'train' if a.train else 'infer'}"
    print(f"{label}: {tr.totals()}  (CPU trace {tr.seconds_cpu:.1f} s)")
    for r in report(tr, label):
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    for name, s in tr.top(a.top):
        print(f"  {name:40s} n={s.count:6d}  GB={s.bytes / 1e9:8.3f}  GFLOP={s.flops / 1e9:8.2f}")


if __name__ == "__main__":
    main()
