"""Run selected optimizer steps on a synthetic RWG sphere. Random labels test execution only."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from ..data import to_device
from ..gpu_cost import synthetic_batch
from ..losses import compute_loss, current_query_loss
from ..model import RcsOperator
from ..sweep import load_sweep, variant_config


def main():
    sweep = Path(__file__).resolve().parents[2] / "configs/sweeps/anchored_rwg.yaml"
    sw = load_sweep(str(sweep))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sw["variants"], default="Anchored")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--n", type=int, default=66500, help="approximate RWG count")
    parser.add_argument("--exc", type=int, default=16, help="even excitation count, at most eight current labels")
    parser.add_argument("--steps", nargs="+", choices=["query", "full"], default=["query", "full"])
    args = parser.parse_args()
    if args.exc < 2 or args.exc % 2 or args.n < 64:
        parser.error("use an even --exc >= 2 and --n >= 64")
    cfg = variant_config(sw, args.variant, "", "")
    dc, tc = cfg["data"], cfg["train"]
    torch.manual_seed(1)
    b, _ = synthetic_batch(args.n, dc["token_budget"], args.exc, Kc=min(args.exc, dc["max_coef_exc"]),
                           anchors=cfg["model"]["n_anchors"], fine_features=True,
                           token_method=dc["token_method"], interp_k=dc["interp_k"])
    b = to_device(b, args.device)
    m = RcsOperator(**cfg["model"]).to(args.device).train()
    opt = torch.optim.AdamW(m.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    print(json.dumps(dict(variant=args.variant, device=args.device, rwgs=b["rwg_mask"].shape[1],
                          tokens=b["tok_mask"].shape[1], excitations=args.exc,
                          parameters=sum(p.numel() for p in m.parameters()))), flush=True)
    for mode in args.steps:
        opt.zero_grad(set_to_none=True)
        if args.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        if mode == "query":
            loss = current_query_loss(m, b, cfg["loss"], tc["rwg_queries"], tc["edge_fraction"])[0]["total"]
        else:
            loss = compute_loss(m(b), b, cfg["loss"])["total"]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), tc["gradient_clip_val"], error_if_nonfinite=True)
        opt.step()
        if args.device == "cuda":
            torch.cuda.synchronize()
        result = dict(step=mode, seconds=time.perf_counter() - start, loss=loss.item(), grad_norm=norm.item())
        if args.device == "cuda":
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        if not torch.isfinite(loss) or not all(torch.isfinite(p).all() for p in m.parameters()):
            raise FloatingPointError(result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
