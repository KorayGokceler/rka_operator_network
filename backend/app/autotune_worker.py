"""Hardware probe of the training page: ``python -m backend.app.autotune_worker <probe dir>``.

Reads <dir>/request.json ({config, device, threads, max_designs}), builds the training dataset of a few train
designs (features land in the shared feature cache, so the real run reuses them), then

* GPU: real forward + backward + optimiser (train.optimizer) steps at batch 1, 2, 4, 8 (model.arch=abupt, and model.decoder=query at
  batch 1: at most the preset batch, which is an accuracy choice; with train.ff_every > 0 the first step is a full all-RWG
  step, the memory peak of that architecture) until the reserved memory exceeds 75 % of the free
  memory or CUDA runs out of memory (then backs off; with grad_checkpoint, fewer excitations per item, smaller
  exc_chunk when even batch 1 does not fit) -- the approach of the "Bellek denemesi" cell of the PRIME notebook;
* CPU: the preset batch;

and measures the step time of the chosen setting. Progress -> <dir>/progress.jsonl, result -> <dir>/result.json.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

BATCHES = (1, 2, 4, 8)


class Probe:
    def __init__(self, d: Path):
        self.d = d
        self.req = json.loads((d / "request.json").read_text(encoding="utf-8"))
        self.trials: list[dict[str, Any]] = []

    def progress(self, msg: str, fraction: float) -> None:
        with open(self.d / "progress.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": time.time(), "msg": msg, "fraction": round(float(fraction), 3)}) + "\n")
        print(f"[probe] {msg}", flush=True)

    def finish(self, res: dict[str, Any]) -> None:
        tmp = self.d / "result.json.tmp"
        tmp.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        os.replace(tmp, self.d / "result.json")

    def run(self) -> int:
        import torch
        from rka_surrogate.config import resolve_derived, to_plain
        from rka_surrogate.data import RcsDataset, collate, to_device
        from rka_surrogate.losses import compute_loss
        from rka_surrogate.train import build_model, make_optimizer

        from .autotune import torch_bf16

        cfg = resolve_derived(to_plain(self.req["config"]))
        want_gpu = self.req.get("device") == "gpu"
        gpu = want_gpu and torch.cuda.is_available()
        dev = "cuda" if gpu else "cpu"
        thr = int(self.req.get("threads") or 1)
        if not gpu:
            torch.set_num_threads(max(1, thr))
        res: dict[str, Any] = {"ok": False, "device": "gpu" if gpu else "cpu", "trials": self.trials, "threads": thr}
        if want_gpu and not gpu:
            res["error"] = "GPU istendi ama PyTorch CUDA göremiyor."
            self.finish(res)
            return 1
        bf16 = gpu and torch_bf16(torch)
        res["bf16"] = bf16 if gpu else None
        amp = (torch.bfloat16 if bf16 else torch.float16) if gpu else None
        if gpu:
            torch.backends.cuda.matmul.allow_tf32 = True
            res["device_name"] = torch.cuda.get_device_name(0)

        # -- a few training designs ------------------------------------------------------------------
        dc = dict(cfg["data"])
        if dc.get("train_freq_indices") is not None:
            dc["freq_indices"] = list(dc["train_freq_indices"])
        ids = self._train_ids(dc["shards"], dc.get("train_splits") or ["train"], int(self.req.get("max_designs") or 4))
        if not ids:
            res["error"] = "Seçilen dosyalarda eğitim (train) bölümünde tasarım yok."
            self.finish(res)
            return 1
        dc["design_ids"] = ids
        self.progress(f"Veri hazırlanıyor: {len(ids)} eğitim tasarımı (öznitelikler önbelleğe yazılır)", 0.05)
        t0 = time.time()
        ds = RcsDataset(dc["shards"], dc, splits=dc.get("train_splits") or ["train"], mode="train", seed=0)
        res["prep_seconds"] = time.time() - t0
        res["n_items"] = len(ds)
        mc = dict(cfg["model"])
        mc["compile"] = False
        lc = cfg["loss"]
        tc = dict(cfg.get("train") or {})
        tc.setdefault("lr", 1e-4)
        tc.setdefault("weight_decay", 0.0)
        abupt = (mc.get("arch") or "rcs") == "abupt"
        ff_every = int(tc.get("ff_every", 0) or 0) if abupt else 0
        n_params = int(sum(p.numel() for p in build_model(mc).parameters()))
        res["n_params"] = n_params

        def batch_of(B: int, E: int) -> dict:
            ds.cfg["n_exc_per_item"] = E
            ds.rng = __import__("numpy").random.default_rng(0)
            return to_device(collate([ds[j % len(ds)] for j in range(B)]), dev)

        def steps(B: int, E: int, chunk: int, gck: bool, n: int, timed: int = 0) -> dict[str, Any]:
            model = opt = batch = None
            out: dict[str, Any] = {"batch": B, "n_exc": E, "exc_chunk": chunk, "grad_checkpoint": gck}
            try:
                if gpu:
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                model = build_model(dict(mc, exc_chunk=chunk, grad_checkpoint=gck)).to(dev)
                opt = make_optimizer(model.parameters(), tc)
                batch = batch_of(B, E)
                times = []
                for i in range(n + timed):
                    if gpu:
                        torch.cuda.synchronize()
                    ts = time.perf_counter()
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=amp) if gpu else _null():
                        if abupt:            # the first step is a full one when train.ff_every > 0 (memory peak)
                            out_ = model(batch, mode="full" if (ff_every > 0 and i == 0) else "train")
                        else:
                            out_ = model(batch)
                        loss = compute_loss(out_, batch, lc)["total"]
                    loss.backward()
                    opt.step()
                    if gpu:
                        torch.cuda.synchronize()
                    if i >= n:
                        times.append(time.perf_counter() - ts)
                out["finite"] = bool(torch.isfinite(loss).item())
                out["peak_bytes"] = int(torch.cuda.max_memory_reserved()) if gpu else _rss()
                if times:
                    out["seconds_per_step"] = sorted(times)[len(times) // 2]
                out["oom"] = False
            except torch.cuda.OutOfMemoryError:
                out.update(oom=True, peak_bytes=None)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                out.update(oom=True, peak_bytes=None)
            finally:
                del model, opt, batch
                gc.collect()
                if gpu:
                    torch.cuda.empty_cache()
            return out

        E0 = int(dc.get("n_exc_per_item", 32))
        chunk0 = int(mc.get("exc_chunk", 16))
        gc0 = bool(mc.get("grad_checkpoint", False))
        B0 = int(dc.get("batch_size", 2))
        if gpu:
            torch.cuda.init()
            free, total = torch.cuda.mem_get_info()
            budget = 0.75 * free
            res.update(free_bytes=int(free), total_bytes=int(total), budget_bytes=int(budget))
            self.progress(f"GPU {res['device_name']}: boş {free / 2**30:.1f} / {total / 2**30:.1f} GiB, "
                          f"hedef ≤ {budget / 2**30:.1f} GiB", 0.15)
            E, chunk, gck = E0, chunk0, gc0
            best = None
            attempts = 0
            capped = abupt or (mc.get("decoder") == "query" and B0 == 1)      # as in autotune.tune
            batches = tuple(b for b in BATCHES if b <= max(1, B0)) if capped else BATCHES
            while best is None and attempts < 6:
                attempts += 1
                for k, B in enumerate(batches):
                    self.progress(f"batch {B} deneniyor (uyarım/öğe {E}, parça {chunk}, "
                                  f"checkpoint {'açık' if gck else 'kapalı'})", 0.2 + 0.1 * len(self.trials) / 2)
                    t = steps(B, E, chunk, gck, 2)
                    t["fits"] = bool(not t["oom"] and t["peak_bytes"] is not None and t["peak_bytes"] <= budget)
                    self.trials.append(t)
                    msg = "bellek yetmedi" if t["oom"] else f"tepe {t['peak_bytes'] / 2**30:.2f} GiB"
                    self.progress(f"batch {B}: {msg}" + ("" if t["fits"] else " → sınır"), 0.2 + 0.1 * len(self.trials) / 2)
                    if not t["fits"]:
                        break
                    best = t
                if best is None:          # even batch 1 does not fit: trade speed for memory
                    if not gck:
                        gck = True
                    elif E > 8:
                        E //= 2
                    elif chunk > 4:
                        chunk //= 2
                    else:
                        break
            if best is None:
                res["error"] = "En küçük ayarla bile GPU belleği yetmiyor."
                self.finish(res)
                return 1
            if best["grad_checkpoint"] and best["peak_bytes"] < 0.35 * budget:
                self.progress("checkpoint kapalı deneniyor (daha hızlı)", 0.7)
                t = steps(best["batch"], best["n_exc"], best["exc_chunk"], False, 2)
                t["fits"] = bool(not t["oom"] and t["peak_bytes"] is not None and t["peak_bytes"] <= budget)
                self.trials.append(t)
                if t["fits"]:
                    best = t
        else:
            best = {"batch": B0, "n_exc": E0, "exc_chunk": chunk0, "grad_checkpoint": False}
        self.progress(f"Adım süresi ölçülüyor (batch {best['batch']})", 0.8)
        t = steps(best["batch"], best["n_exc"], best["exc_chunk"], best["grad_checkpoint"], 1 if not gpu else 2,
                  timed=3 if not gpu else 5)
        self.trials.append(dict(t, timing=True))
        if t.get("oom") or not t.get("seconds_per_step"):
            res["error"] = "Hız ölçümü başarısız (bellek)."
            self.finish(res)
            return 1
        res.update(ok=True, batch_size=best["batch"], n_exc_per_item=best["n_exc"], exc_chunk=best["exc_chunk"],
                   grad_checkpoint=bool(best["grad_checkpoint"]), seconds_per_step=float(t["seconds_per_step"]),
                   peak_bytes=t.get("peak_bytes") or best.get("peak_bytes"), finite=t.get("finite"))
        if gpu and self.req.get("profile"):                   # where the time goes: top operators of one step
            self.progress("Adım ayrıştırılıyor", 0.95)
            res["profile"] = self._profile(lambda: steps(best["batch"], best["n_exc"], best["exc_chunk"],
                                                         best["grad_checkpoint"], 1))
        self.progress(f"Bitti: batch {best['batch']}, {1.0 / t['seconds_per_step']:.2f} adım/sn", 1.0)
        self.finish(res)
        return 0

    @staticmethod
    def _profile(run: Any, top: int = 40) -> list[dict[str, Any]]:
        """[{op, shapes, gpu_ms, calls}] of run() by GPU self time."""
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as p:
            run()
        ev = sorted(p.key_averages(group_by_input_shape=True), key=lambda e: -e.self_device_time_total)[:top]
        return [{"op": e.key, "shapes": str(e.input_shapes)[:160], "gpu_ms": round(e.self_device_time_total / 1e3, 2),
                 "calls": int(e.count)} for e in ev if e.self_device_time_total > 0]

    @staticmethod
    def _train_ids(shards: Any, splits: list[str], k: int) -> list[str]:
        import glob

        import h5py
        paths: list[str] = []
        for s in (shards if isinstance(shards, list) else [shards]):
            paths += sorted(glob.glob(str(s))) or [str(s)]
        out: list[str] = []
        for p in paths:
            with h5py.File(p, "r") as f:
                for did, g in f["designs"].items():
                    st = g.attrs.get("status", "")
                    sp = g.attrs.get("split", "")
                    st = st.decode() if isinstance(st, bytes) else str(st)
                    sp = sp.decode() if isinstance(sp, bytes) else str(sp)
                    if st == "ok" and sp in splits and did not in out:
                        out.append(did)
                        if len(out) >= k:
                            return out
        return out


class _null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *a: Any) -> None:
        return None


def _rss() -> int:
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(r * (1 if sys.platform == "darwin" else 1024))
    except Exception:  # noqa: BLE001
        return 0


def main(argv: list[str]) -> int:
    d = Path(argv[0])
    p = Probe(d)
    try:
        return p.run()
    except BaseException as exc:  # noqa: BLE001 - always leave a result for the UI
        traceback.print_exc()
        p.finish({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500], "trials": p.trials})
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
