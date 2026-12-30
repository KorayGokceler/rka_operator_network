"""Mixed-precision check: fp32 vs bf16 / fp16 autocast forward + backward of the same model and batch, and the
precision of the far-field phase exp(j k rhat . r) at large kL (docs/research/gpu-efficiency.md).

    python -m rka_surrogate.tools.precision_check --ckpt <run dir or .ckpt> --shards "<mini>/*.h5" --device cpu
    python -m rka_surrogate.tools.precision_check --synthetic 66000 --tokens 8192 --device cuda     (any GPU)
    python -m rka_surrogate.tools.precision_check --synthetic 66000 --arch abupt --n-anchor 16384 --device cuda

Reported per precision: sigma dB difference (mean / max), relative L2 change of the predicted RWG coefficients
||I_amp - I_fp32|| / ||I_fp32|| (the primary accuracy metric of the surrogate), loss terms, and the gradient
(cosine and relative L2 to the fp32 gradient).
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

from ..losses import compute_loss


def _db(s):
    return 10.0 * torch.log10(s.double().clamp(min=1e-30))


def compare_precisions(model, batch, loss_cfg=None, dtypes=(torch.bfloat16, torch.float16), device_type: str = "cpu") -> dict:
    """{name: metrics} for fp32 and every autocast dtype (model in train mode, same batch; dropout must be 0)."""
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]

    def run(dt):
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type, dtype=dt or torch.bfloat16, enabled=dt is not None):
            out = model(batch)
            terms = compute_loss(out, batch, loss_cfg or {})
        terms["total"].backward()
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten().double() for p in params])
        return {k: v.detach() for k, v in out.items()}, {k: float(v) for k, v in terms.items()}, g

    o32, t32, g32 = run(None)
    res = {"fp32": dict(loss=t32)}
    for dt in dtypes:
        o, t, g = run(dt)
        r = dict(loss=t, grad_cos=float(torch.nn.functional.cosine_similarity(g, g32, dim=0)),
                 grad_rel=float((g - g32).norm() / g32.norm().clamp(min=1e-300)))
        if "sigma_norm" in o32:          # model.arch=abupt training batches: pointwise outputs only (no far field)
            d = (_db(o["sigma_norm"]) - _db(o32["sigma_norm"])).abs()
            r.update(sigma_db_mean=float(d.mean()), sigma_db_max=float(d.max()))
        for key, tag in (("coeff", "coef"), ("coeff_a", "coef_a"), ("coeff_q", "coef_q")):
            if key in o32:
                a, b = o[key].to(torch.complex128), o32[key].to(torch.complex128)
                rel = (a - b).abs().pow(2).sum(-1).sqrt() / b.abs().pow(2).sum(-1).sqrt().clamp(min=1e-300)   # (B,Kc)
                r.update({f"{tag}_rel_l2_mean": float(rel.mean()), f"{tag}_rel_l2_max": float(rel.max())})
        res[str(dt).replace("torch.", "")] = r
    model.zero_grad(set_to_none=True)
    return res


def farfield_phase_check(N: int = 66000, kL: float = 300.0, n_exc: int = 8, seed: int = 0) -> dict:
    """Far field of random RWG coefficients on a synthetic sphere with k L = kL: relative error of F (and of sigma in
    dB) when the quadrature + phase run in fp32, bf16 or fp16 instead of fp64 (the model keeps this section in fp32)."""
    from ..farfield import far_field
    from ..rwg import build_rwg_topology, rwg_quadrature
    from .meshgen import uv_sphere
    radius = 0.2
    v, t = uv_sphere(N, radius=radius)
    rwg = build_rwg_topology(t)
    L = radius * math.sqrt(3.0)                          # features.bbox_scale: half the bounding-box diagonal
    k = torch.tensor([kL / L], dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    n = rwg["tri_plus"].size
    vt = torch.as_tensor(v, dtype=torch.float64)[None]
    tt = torch.as_tensor(t, dtype=torch.long)[None]
    rt = {key: torch.as_tensor(val, dtype=torch.long)[None] for key, val in rwg.items()}
    th = torch.full((1, n_exc), math.pi / 2, dtype=torch.float64)
    ph = torch.linspace(0, math.pi, n_exc, dtype=torch.float64)[None]
    # smooth envelope x incident phase: a realistic coefficient vector (|I| ~ 1, phase k khat . c_n)
    q64 = rwg_quadrature(vt, tt, rt, dtype=torch.float64)
    khat = -torch.stack([torch.sin(th) * torch.cos(ph), torch.sin(th) * torch.sin(ph), torch.cos(th)], -1)   # (1,E,3)
    amp = 1.0 + 0.3 * torch.randn(1, n_exc, n, generator=g, dtype=torch.float64)

    def field(mid, pts):
        """smooth envelope x incident phase exp(-j k khat . c_n) (the coefficients of a lit body) -> F."""
        coef = amp * torch.exp(1j * (-k * torch.einsum("bnx,bex->ben", mid, khat)))
        q = rwg_quadrature(vt, tt, rt, dtype=torch.float64)
        q.pts = pts
        return far_field(coef, q, k, th, ph)

    F64 = field(q64.mid, q64.pts)
    out = dict(N=n, kL=kL, max_phase_rad=float(k * q64.mid.norm(dim=-1).max()))
    for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)):
        # positions rounded to dt = the phase argument k rhat . r a dt kernel would see (cos/sin then exact)
        F = field(q64.mid.to(dt).double(), q64.pts.to(dt).double())
        rel = float((F - F64).abs().pow(2).sum().sqrt() / F64.abs().pow(2).sum().sqrt())
        s64, s = (F64.abs() ** 2).sum(-1), (F.abs() ** 2).sum(-1)
        out[name] = dict(F_rel=rel, sigma_db_max=float((10 * torch.log10(s / s64)).abs().max()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--shards", default=None)
    ap.add_argument("--split", default="val")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--synthetic", type=int, default=0, help="N of a synthetic sphere design (random-init head)")
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--exc", type=int, default=16)
    ap.add_argument("--arch", default="rcs", choices=["rcs", "abupt"], help="synthetic model: RcsOperator or AbuptOperator")
    ap.add_argument("--n-anchor", type=int, default=16384, help="--arch abupt: anchors per item")
    ap.add_argument("--n-query", type=int, default=0, help="--arch abupt: query RWGs per item (paper App. A.3 (iii))")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--phase-check", type=int, default=0, help="N of the far-field phase precision check (0 = skip)")
    ap.add_argument("--kL", type=float, default=300.0)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    from ..data import to_device
    dev = torch.device(a.device)
    dtypes = (torch.bfloat16, torch.float16) if dev.type == "cpu" or torch.cuda.is_bf16_supported() else (torch.float16,)
    if a.ckpt:
        from ..data import RcsDataset, collate
        from ..train import RcsLightning, find_checkpoint
        mod = RcsLightning.load_from_checkpoint(find_checkpoint(a.ckpt), map_location="cpu", weights_only=True)
        cfg = mod.cfg
        dc = dict(cfg["data"], shards=a.shards or cfg["data"]["shards"])
        if a.cache_dir:
            dc["cache_dir"] = a.cache_dir
        ds = RcsDataset(dc["shards"], dc, splits=[a.split], mode="train", seed=0)
        batch = to_device(collate([ds[0], ds[min(5, len(ds) - 1)]]), dev)
        r = compare_precisions(mod.model.to(dev), batch, cfg["loss"], dtypes, dev.type)
        print(json.dumps(dict(case=f"checkpoint {a.ckpt}", **r), indent=1))
    if a.synthetic:
        from ..gpu_cost import synthetic_batch
        from ..inference import build_model
        abupt = a.arch == "abupt"
        batch, _ = synthetic_batch(a.synthetic, a.tokens, a.exc, B=1, Kc=2, anchors=None if abupt else 1024,
                                   fine_features=abupt)
        torch.manual_seed(0)
        if abupt:
            from .gpu_profile import abupt_train_batch
            m = build_model(dict(arch="abupt", grad_checkpoint=True))
            batch = abupt_train_batch(batch, dict(n_anchor=a.n_anchor, geo_points=4 * a.n_anchor,
                                                  geo_supernodes=a.n_anchor), a.n_query)
        else:
            m = build_model(dict(backbone="anchor", n_anchors=1024, grad_checkpoint=True, fused_head=True))
        head = getattr(m, "head_out", None)
        for p in (head.parameters() if head is not None else []):
            torch.nn.init.normal_(p, std=0.05)
        # labels = the fp32 prediction perturbed (a loss near a realistic operating point, not at a random far label)
        with torch.no_grad():
            o = m(batch)
            if "sigma" in o:
                noise = 1.0 + 0.3 * torch.randn_like(o["sigma"])
                batch["sigma"] = (o["sigma"] * noise).float()
                batch["F_re"], batch["F_im"] = (o["F"].real * noise).float(), (o["F"].imag * noise).float()
            for key, pre in (("coeff", "coef"), ("coeff_a", "a_coef"), ("coeff_q", "q_coef")):
                if key in o:
                    batch[f"{pre}_re"] = (o[key].real * 1.2).float()
                    batch[f"{pre}_im"] = (o[key].imag * 0.9).float()
        r = compare_precisions(m.to(dev), to_device(batch, dev), {}, dtypes, dev.type)
        print(json.dumps(dict(case=f"synthetic {a.arch} N={batch['rwg_mask'].shape[1]} T={batch['tok_feat'].shape[1]}", **r),
                         indent=1))
    if a.phase_check:
        print(json.dumps(farfield_phase_check(a.phase_check, a.kL), indent=1))


if __name__ == "__main__":
    main()
