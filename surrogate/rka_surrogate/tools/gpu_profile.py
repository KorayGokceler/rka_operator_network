"""GPU smoke test + profile of the surrogate at the large profile (docs/research/gpu-efficiency.md).

Synthetic design (UV sphere with N RWG unknowns, T tokens; the cost does not depend on the shape) or the first items
of real shards; measures on the actual device:
  train : ms / optimizer step (AdamW, autocast bf16/fp16 + GradScaler for fp16, gradient checkpointing), steps/hour,
          peak memory (torch.cuda.max_memory_allocated)
  infer : ms / excitation for a full 362-excitation sweep of one (design, frequency), peak memory, and the speed-up vs.
          an MLFMA solve (--mlfma-s-per-exc, default 1.7 s wall per excitation = the large-profile budget estimate,
          20 threads, N = 66.5k; docs/DATA_GENERATION.md section 7)
and optionally writes a torch.profiler trace (chrome://tracing / Perfetto) + the top-25 kernel table.

    # Colab / TRUBA (one GPU):
    python -m rka_surrogate.tools.gpu_profile --N 66000 --T 8192 --E 32 --precision auto --mode both --profile prof66k
    python -m rka_surrogate.tools.gpu_profile --N 1000000 --T 65536 --E 16 --mode infer --precision auto
    # same flags as configs/gpu16.yaml / gpu24.yaml: --fused --anchors 1024 --grad-checkpoint (defaults on here)
    # AB-UPT query decoder: training step on --n-query random RWGs per item, inference decodes all N RWGs
    python -m rka_surrogate.tools.gpu_profile --N 66000 --T 4096 --E 32 --decoder query --n-query 4096
    # model.arch=abupt (AbuptOperator, docs/SURROGATE_RESEARCH.md 4f; ViT-tiny dim 192 / 3 heads / 12 blocks):
    # training step on --n-anchor random anchors (+ --n-query query RWGs, paper App. A.3 (iii)), inference with seeded
    # anchors and all N RWGs decoded as queries in chunks
    python -m rka_surrogate.tools.gpu_profile --arch abupt --N 66000 --E 32 --n-anchor 16384 --n-query 0
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

from ..data import to_device
from ..gpu_cost import synthetic_batch
from ..inference import (ABUPT_KEYS, QUERY_KEYS, attach_abupt_keys, build_model, model_forward, needs_fine_features,
                         strip_query_keys)
from ..losses import compute_loss

MLFMA_S_PER_EXC = 1.7     # large profile, N = 66.5k, 20 threads, GMRES iterations x3.5 of the sphere (budget model)


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _peak_reset(dev):
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)


def _peak_gb(dev):
    return torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else float("nan")


def resolve_precision(p: str, dev) -> str:
    if p != "auto":
        return p
    if dev.type != "cuda":
        return "fp32"
    return "bf16" if torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(dev)[0] >= 8 else "fp16"


def query_batch(batch: dict, n_query: int, seed: int = 0) -> dict:
    """A full synthetic training batch (rwg_feat, coef_re/im over all N RWGs) -> the train-mode batch of
    decoder=query (docs/SURROGATE_RESEARCH.md 4e): Q = min(n_query, N_b) random RWGs per item (q_idx, q_mask, q_feat,
    q_coef_re/im); the full rwg_feat / coef_re / coef_im are not shipped, as RcsDataset does in train mode."""
    g = torch.Generator().manual_seed(seed)
    B = batch["rwg_mask"].shape[0]
    n_b = batch["rwg_mask"].sum(1)
    Q = int(min(n_query, int(n_b.max())))
    qi = torch.zeros(B, Q, dtype=torch.long)
    qm = torch.zeros(B, Q, dtype=torch.bool)
    for b in range(B):
        q = min(Q, int(n_b[b]))
        qi[b, :q] = torch.randperm(int(n_b[b]), generator=g)[:q]
        qm[b, :q] = True
    out = {k: v for k, v in batch.items() if k not in ("rwg_feat", "coef_re", "coef_im") + QUERY_KEYS}
    take = lambda x: torch.gather(x, -1, qi[:, None, :].expand(-1, x.shape[1], -1))       # noqa: E731
    feat = batch["rwg_feat"]
    out.update(q_idx=qi, q_mask=qm, q_feat=torch.gather(feat, 1, qi[..., None].expand(-1, -1, feat.shape[-1])))
    if "coef_re" in batch:
        out.update(q_coef_re=take(batch["coef_re"]), q_coef_im=take(batch["coef_im"]))
    return out


def abupt_data_cfg(a) -> dict:
    return dict(n_anchor=a.n_anchor, geo_points=a.geo_points, geo_supernodes=a.geo_supernodes, geo_radius="auto",
                geo_max_degree=32, eval_seed=0)


def abupt_train_batch(batch: dict, data_cfg: dict, n_query: int = 0, seed: int = 0) -> dict:
    """A full synthetic training batch (rwg_feat, coef_re/im over all N RWGs) -> the train-mode batch of
    model.arch=abupt (contract): random anchors + geometry points / supernodes per item, labels at the anchors
    (a_coef_re/im) and, with n_query > 0, at Q = min(n_query, N - A) random non-anchor RWGs (q_idx, q_mask,
    q_coef_re/im); no full coefficient rows."""
    g = torch.Generator().manual_seed(seed)
    B = batch["rwg_mask"].shape[0]
    out = attach_abupt_keys({k: v for k, v in batch.items() if k not in ABUPT_KEYS + QUERY_KEYS}, data_cfg,
                            draw=seed, design_ids=[f"profile{b}" for b in range(B)])
    ai = out["a_idx"]
    take = lambda x, idx: torch.gather(x, -1, idx[:, None, :].expand(-1, x.shape[1], -1))       # noqa: E731
    if "coef_re" in batch:
        out.update(a_coef_re=take(batch["coef_re"], ai), a_coef_im=take(batch["coef_im"], ai))
    if n_query > 0:
        n_b = batch["rwg_mask"].sum(1)
        free = [torch.from_numpy(np.setdiff1d(np.arange(int(n_b[b])), ai[b][out["a_mask"][b]].cpu().numpy()))
                for b in range(B)]
        Q = int(min(n_query, max(len(f) for f in free)))
        qi = torch.zeros(B, Q, dtype=torch.long)
        qm = torch.zeros(B, Q, dtype=torch.bool)
        for b, f in enumerate(free):
            q = min(Q, len(f))
            qi[b, :q] = f[torch.randperm(len(f), generator=g)[:q]].sort().values
            qm[b, :q] = True
        out.update(q_idx=qi, q_mask=qm)
        if "coef_re" in batch:
            out.update(q_coef_re=take(batch["coef_re"], qi), q_coef_im=take(batch["coef_im"], qi))
    out.pop("coef_re", None)
    out.pop("coef_im", None)
    return out


def make_model(a, dev):
    torch.manual_seed(0)
    if a.arch == "abupt":
        m = build_model(dict(arch="abupt", dim=a.dim or 192, grad_checkpoint=a.grad_checkpoint, exc_chunk=a.exc_chunk))
    else:
        m = build_model(dict(backbone="anchor", n_anchors=a.anchors, dim=a.dim or 128, head_dim=a.dim or 128,
                             fused_head=a.fused, fused_mp=a.fused, grad_checkpoint=a.grad_checkpoint,
                             exc_chunk=a.exc_chunk, compile=a.compile, decoder=a.decoder))
    head = getattr(m, "head_out", None)
    for p in (head.parameters() if head is not None else []):   # a non-trivial head (an untrained head is exactly PO)
        torch.nn.init.normal_(p, std=0.02)
    return m.to(dev)


def bench_train(a, dev, prec, batch):
    m = make_model(a, dev).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=dev.type == "cuda")
    dt = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[prec]
    scaler = torch.amp.GradScaler(dev.type, enabled=prec == "fp16")

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, dtype=dt or torch.float32, enabled=dt is not None):
            loss = compute_loss(m(batch), batch, {})["total"]
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        return loss

    for _ in range(a.warmup):
        step()
    _sync(dev)
    _peak_reset(dev)
    t0 = time.perf_counter()
    for _ in range(a.steps):
        loss = step()
    _sync(dev)
    ms = 1e3 * (time.perf_counter() - t0) / a.steps
    res = dict(mode="train", ms_per_step=ms, steps_per_hour=3.6e6 / ms, peak_gb=_peak_gb(dev), loss=float(loss))
    if a.profile:
        res["profile"] = profile(step, dev, f"{a.profile}_train")
    return res


def bench_infer(a, dev, prec, batch):
    m = make_model(a, dev).eval()
    dt = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[prec]
    E = batch["exc_theta"].shape[1]

    def run():
        with torch.no_grad(), torch.autocast(dev.type, dtype=dt or torch.float32, enabled=dt is not None):
            return model_forward(m, batch, return_coefficients=False)

    for _ in range(max(1, a.warmup // 2)):
        run()
    _sync(dev)
    _peak_reset(dev)
    t0 = time.perf_counter()
    reps = max(1, a.steps // 4)
    for _ in range(reps):
        run()
    _sync(dev)
    ms = 1e3 * (time.perf_counter() - t0) / reps
    res = dict(mode="infer", exc=E, ms_per_sweep=ms, ms_per_exc=ms / E, peak_gb=_peak_gb(dev),
               speedup_vs_mlfma=a.mlfma_s_per_exc * 1e3 / (ms / E))
    if a.profile:
        res["profile"] = profile(run, dev, f"{a.profile}_infer")
    return res


def profile(fn, dev, out: str) -> str:
    from torch.profiler import ProfilerActivity, profile as tprof, schedule
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev.type == "cuda" else [])
    with tprof(activities=acts, schedule=schedule(wait=1, warmup=1, active=2), profile_memory=True, record_shapes=False) as p:
        for _ in range(4):
            fn()
            _sync(dev)
            p.step()
    path = f"{out}.trace.json"
    p.export_chrome_trace(path)
    key = "cuda_time_total" if dev.type == "cuda" else "cpu_time_total"
    print(p.key_averages().table(sort_by=key, row_limit=25), flush=True)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, nargs="+", default=[66000])
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--E", type=int, default=32, help="excitations per training item")
    ap.add_argument("--E-infer", type=int, default=362, help="excitations of the inference sweep")
    ap.add_argument("--B", type=int, default=1, help="designs per training batch")
    ap.add_argument("--Kc", type=int, default=2)
    ap.add_argument("--anchors", type=int, default=1024)
    ap.add_argument("--dim", type=int, default=None, help="model width (default 128; arch abupt 192)")
    ap.add_argument("--arch", default="rcs", choices=["rcs", "abupt"], help="abupt: AbuptOperator (paper-faithful AB-UPT)")
    ap.add_argument("--n-anchor", type=int, default=16384, help="arch abupt: anchors per item")
    ap.add_argument("--geo-points", type=int, default=65536, help="arch abupt: geometry-branch points")
    ap.add_argument("--geo-supernodes", type=int, default=16384, help="arch abupt: supernodes")
    ap.add_argument("--exc-chunk", type=int, default=16)
    ap.add_argument("--decoder", default="interp", choices=["interp", "xattn", "query"])
    ap.add_argument("--n-query", type=int, default=None,
                    help="random query RWGs per training item (decoder=query default 4096; arch abupt default 0)")
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16", "fp16"])
    ap.add_argument("--mode", default="both", choices=["train", "infer", "both"])
    ap.add_argument("--no-fused", dest="fused", action="store_false")
    ap.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--tf32", action="store_true", help="TF32 matmuls for the fp32 parts (Ampere+)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--freq-hz", type=float, default=15e9)
    ap.add_argument("--mlfma-s-per-exc", type=float, default=MLFMA_S_PER_EXC)
    ap.add_argument("--profile", default=None, help="prefix of the torch.profiler outputs (None = no profile)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="append JSON rows here")
    a = ap.parse_args(argv)
    if a.n_query is None:
        a.n_query = 0 if a.arch == "abupt" else 4096
    dev = torch.device(a.device)
    if a.tf32:
        torch.set_float32_matmul_precision("high")
    prec = resolve_precision(a.precision, dev)
    name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    print(f"[gpu_profile] device {name}  precision {prec}  torch {torch.__version__}", flush=True)
    for N in a.N:
        rows = []
        mcfg = {"arch": a.arch, "decoder": a.decoder}
        fine = needs_fine_features(mcfg)
        anchors = a.anchors if a.arch != "abupt" else None
        if a.mode in ("train", "both"):
            batch, cache = synthetic_batch(N, a.T, a.E, a.B, a.Kc, a.freq_hz, anchors=anchors, fine_features=fine)
            if a.arch == "abupt":
                batch = abupt_train_batch(batch, abupt_data_cfg(a), a.n_query)
            elif a.decoder == "query":
                batch = query_batch(batch, a.n_query)
            rows.append(bench_train(a, dev, prec, to_device(batch, dev)))
            del batch
        if a.mode in ("infer", "both"):
            batch, cache = synthetic_batch(N, a.T, a.E_infer, 1, 0, a.freq_hz, anchors=anchors, fine_features=fine)
            batch = strip_query_keys(batch)                                      # all RWGs decoded
            if a.arch == "abupt":
                batch = attach_abupt_keys(batch, abupt_data_cfg(a), draw=0)     # seeded anchors (inference)
            rows.append(bench_infer(a, dev, prec, to_device(batch, dev)))
            del batch
        for r in rows:
            r.update(device=name, precision=prec, N=int(cache.rwg["tri_plus"].size), T=int(cache.n_tokens), E=a.E, B=a.B,
                     arch=a.arch, decoder=a.decoder, n_query=a.n_query if (a.decoder == "query" or a.arch == "abupt") else None,
                     anchors=a.anchors if a.arch != "abupt" else None, n_anchor=a.n_anchor if a.arch == "abupt" else None,
                     fused=a.fused, compile=a.compile, grad_checkpoint=a.grad_checkpoint)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
            if a.out:
                with open(a.out, "a") as f:
                    f.write(json.dumps(r) + "\n")
        if dev.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
