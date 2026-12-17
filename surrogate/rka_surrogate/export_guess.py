"""Write a Krylov warm start for rka_solve (`solver.initial_guess`, docs/contracts/solver_cli.md) from a trained model.

    # from a result file of an earlier solve (mesh, RWG ordering, frequency and excitations are taken from it)
    python -m rka_surrogate.export_guess --run training_logs/rcs_operator --result old_result.h5 --out guess.h5
    # for a design stored in a shard (frequency by index; job excitation list matched by (theta, phi, pol))
    python -m rka_surrogate.export_guess --run ... --shard pool.h5 --design d000042 --freq-index 2 \\
        --job-config job.json --out guess.h5
    rka_solve --config job.json (with "solver": {"initial_guess": "guess.h5", ...}) --output result.h5

Output datasets: excitation_index i32 (Nexc,), coeff_re / coeff_im f32 (Nexc, N): the predicted RWG coefficients in the
solver's unknown ordering. The model works on the mesh as stored (vertices / triangles / RWG of the shard or result), so
the job must solve that very mesh (same vertex/triangle order and orientation). Decoders with a learned per-RWG part
(model.decoder xattn / query) get the static features of all RWGs; decoder=query decodes every RWG as a query.
model.arch=abupt: seeded uniform anchors / geometry points (data.eval_seed), every RWG decoded as a query;
`--anchor-draws k` averages the coefficients over k anchor draws (AB-UPT App. A.4).
"""
from __future__ import annotations

import argparse
import json
from typing import Optional

import h5py
import numpy as np
import torch

from .data import RcsDataset, build_design_cache, collate, to_device
from .inference import (attach_abupt_keys, inference_data_cfg, is_abupt, is_abupt_model, load_model, needs_fine_features,
                        predict_coefficients)
from .rwg import RWG_KEYS, build_rwg_topology


def _expand(spec) -> list[float]:
    if isinstance(spec, dict):
        start = float(spec["start"])
        stop = float(spec.get("stop", start))
        step = float(spec.get("step", 1.0))
        n = int(np.floor((stop - start) / step + 1e-9)) + 1 if step else 1
        return [start + step * i for i in range(n)]
    if isinstance(spec, (int, float)):
        return [float(spec)]
    return [float(x) for x in spec]


def job_excitations(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(theta_deg, phi_deg, pol) per excitation of a job.json (theta fastest, e = i_angle * n_pol + i_pol)."""
    ex = cfg.get("excitation", {})
    th = _expand(ex.get("theta_deg", {"start": 0, "stop": 180, "step": 1}))
    ph = _expand(ex.get("phi_deg", 0.0))
    pols = ex.get("polarizations", ["theta", "phi"])
    T, P = np.meshgrid(th, ph)                                 # phi slow, theta fast
    T, P = T.ravel(), P.ravel()
    return (np.repeat(T, len(pols)), np.repeat(P, len(pols)), np.tile([0 if p == "theta" else 1 for p in pols], T.size))


def _batch_for(model_cfg: Optional[dict], data_cfg: dict, vertices, triangles, rwg, freq_hz, theta, phi, pol,
               design_id: str = "export", freq_idx: int = 0):
    """One-item batch of a mesh for all given excitations (inference: no training-query keys, all RWGs decoded)."""
    data_cfg = dict(data_cfg, query=False, n_query=0)
    if needs_fine_features(model_cfg):
        data_cfg["fine_features"] = True
    if is_abupt(model_cfg):
        data_cfg["anchors"] = None
    dc = build_design_cache(vertices, triangles, rwg, data_cfg)
    item = dict(design=0, freq_idx=int(freq_idx), verts=dc.vertices, tris=dc.triangles, L=dc.L, center=dc.center, freq_hz=float(freq_hz),
                tok_feat=dc.tok_feat, tok_x=dc.tok_x, tok_n=dc.tok_n, tok_w=dc.tok_w, tok_spacing=dc.tok_spacing,
                edge_index=dc.edge_index, interp_idx=dc.interp_idx, interp_w=dc.interp_w,
                exc_theta=np.asarray(theta, np.float32), exc_phi=np.asarray(phi, np.float32), exc_pol=np.asarray(pol, np.int64),
                exc_mask=np.ones(len(theta), bool), exc_id=np.arange(len(theta)), sigma=np.zeros((len(theta), 2), np.float32),
                F_re=np.zeros((len(theta), 2), np.float32), F_im=np.zeros((len(theta), 2), np.float32),
                **{f"rwg_{k}": rwg[k] for k in RWG_KEYS})
    if dc.rwg_feat is not None:
        item["rwg_feat"] = dc.rwg_feat
    if getattr(dc, "tok_ids", None) is not None:
        item["tok_rwg"] = np.asarray(dc.tok_ids, dtype=np.int64)
    batch = collate([item])
    if is_abupt(model_cfg):           # seeded anchors / geometry (data.eval_seed, design id, frequency index)
        batch = attach_abupt_keys(batch, data_cfg, draw=0, design_ids=[design_id])
    return batch


def write_guess(path: str, exc_index: np.ndarray, coeff: np.ndarray) -> None:
    with h5py.File(path, "w") as f:
        f["excitation_index"] = np.asarray(exc_index, dtype=np.int32)
        f.create_dataset("coeff_re", data=coeff.real.astype(np.float32), compression="gzip", compression_opts=1)
        f.create_dataset("coeff_im", data=coeff.imag.astype(np.float32), compression="gzip", compression_opts=1)


def export_guess(model, data_cfg, vertices, triangles, rwg, freq_hz, theta, phi, pol, exc_index, out, device="cpu",
                 model_cfg: Optional[dict] = None, anchor_draws: int = 1, design_id: str = "export",
                 freq_idx: int = 0) -> np.ndarray:
    mcfg = model_cfg if model_cfg is not None else getattr(model, "cfg", None)
    if is_abupt_model(model):
        mcfg = dict(mcfg or {}, arch="abupt")
    batch = to_device(_batch_for(mcfg, data_cfg, vertices, triangles, rwg, freq_hz, theta, phi, pol, design_id, freq_idx),
                      device)
    coeff = predict_coefficients(model, batch, data_cfg, anchor_draws, design_ids=[design_id])[0].numpy()
    write_guess(out, exc_index, coeff)
    return coeff


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run dir / checkpoint of the trained model")
    ap.add_argument("--result", help="rka_solve result.h5 (needs /mesh/rwg: outputs.save_rwg) to take mesh + excitations from")
    ap.add_argument("--shard"), ap.add_argument("--design"), ap.add_argument("--freq-index", type=int, default=0)
    ap.add_argument("--job-config", help="job.json whose excitation list defines the output excitation_index")
    ap.add_argument("--excitations", nargs="*", type=int, default=None, help="subset of excitation indices (default: all)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--anchor-draws", type=int, default=1, help="model.arch=abupt: average over this many anchor draws")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    model, cfg = load_model(a.run, a.device)
    data_cfg = inference_data_cfg(cfg)
    if a.result:
        with h5py.File(a.result, "r") as f:
            v, t = np.asarray(f["mesh/vertices"]), np.asarray(f["mesh/triangles"], dtype=np.int32)
            rwg = ({k: np.asarray(f[f"mesh/rwg/{k}"], dtype=np.int32) for k in RWG_KEYS} if "mesh/rwg/edge_v0" in f
                   else build_rwg_topology(t))
            freq = float(f["meta"].attrs["frequency_hz"])
            pols = [x.decode() if isinstance(x, bytes) else str(x) for x in f["excitations/polarizations"][()]]
            th, ph = np.asarray(f["excitations/theta_deg"]), np.asarray(f["excitations/phi_deg"])
        theta = np.repeat(th, len(pols))
        phi = np.repeat(ph, len(pols))
        pol = np.tile([0 if p == "theta" else 1 for p in pols], th.size)
        exc_index = np.arange(theta.size)
    else:
        if not (a.shard and a.design):
            ap.error("give --result, or --shard and --design")
        ds = RcsDataset(a.shard, dict(preload=False), splits=["train", "val", "test", "ood", "pool"], mode="none", allow_unlabeled=True)
        d = next(i for i, des in enumerate(ds.designs) if des["id"] == a.design)
        tri, rwg = ds._topology(d)
        v = np.asarray(ds._file(ds.designs[d]["path"])["designs"][a.design]["vertices"], dtype=np.float64)
        t, freq = tri, float(ds.designs[d]["freqs"][a.freq_index])
        theta, phi, pol = ds.exc_theta, ds.exc_phi, ds.exc_pol
        exc_index = np.arange(theta.size)
        if a.job_config:
            jt, jp, jpol = job_excitations(json.load(open(a.job_config)))
            lut = {(round(x, 6), round(y, 6), int(p)): i for i, (x, y, p) in enumerate(zip(jt, jp, jpol))}
            keep = [(i, lut[(round(float(theta[i]), 6), round(float(phi[i]), 6), int(pol[i]))]) for i in range(theta.size)
                    if (round(float(theta[i]), 6), round(float(phi[i]), 6), int(pol[i])) in lut]
            sel = np.array([i for i, _ in keep])
            exc_index = np.array([j for _, j in keep])
            theta, phi, pol = theta[sel], phi[sel], pol[sel]
    if a.excitations is not None:
        keep = np.isin(exc_index, a.excitations)
        theta, phi, pol, exc_index = theta[keep], phi[keep], pol[keep], exc_index[keep]
    coeff = export_guess(model, data_cfg, v, t, rwg, freq, theta, phi, pol, exc_index, a.out, a.device,
                         model_cfg=cfg.get("model"), anchor_draws=a.anchor_draws,
                         design_id=a.design or "export", freq_idx=a.freq_index if a.design else 0)
    print(f"[export_guess] wrote {coeff.shape[0]} excitations x N={coeff.shape[1]} -> {a.out}")


if __name__ == "__main__":
    main()
