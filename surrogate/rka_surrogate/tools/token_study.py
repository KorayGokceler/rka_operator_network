"""How accurate is the model-mesh (token) representation? Uses a solved rka_solve result with save_rwg + save_coefficients.

For each token budget T: the true phase-extracted envelope I~_n = I_n exp(+jk khat.c_n) is projected on T tokens
(least squares, tangent vector per token), interpolated back to all N RWGs with the fixed sparse operator, multiplied
by the exact phase and fed to the exact far-field integral ("interp"). The cheaper alternative evaluates the far field
on the token RWGs only with area-ratio weights ("subsample"). Both are compared to the solver's /rcs/far_field.

    python -m rka_surrogate.tools.token_study result.h5 --budgets 1.0 0.5 0.25 0.12
"""
from __future__ import annotations

import argparse

import h5py
import numpy as np
import torch

from ..constants import wavenumber
from ..farfield import far_field
from ..features import rwg_features
from ..interp import (build_interpolation, choose_token_wavevectors, fit_token_vectors, fit_token_vectors_enriched,
                      interpolate_enriched, interpolate_numpy, select_tokens)
from ..rwg import RWG_KEYS, rwg_quadrature


def study(result_path: str, budgets, k_interp: int = 4, method: str = "fps", enriched: bool = False) -> list[dict]:
    with h5py.File(result_path, "r") as f:
        v, tri = np.asarray(f["mesh/vertices"]), np.asarray(f["mesh/triangles"])
        rwg = {k: np.asarray(f[f"mesh/rwg/{k}"]) for k in RWG_KEYS}
        eidx = np.asarray(f["currents/coefficient_excitation_index"])
        C = np.asarray(f["currents/coefficients_re"]) + 1j * np.asarray(f["currents/coefficients_im"])
        Fref = (np.asarray(f["rcs/far_field_re"]) + 1j * np.asarray(f["rcs/far_field_im"]))
        th, ph = np.asarray(f["excitations/theta_deg"]), np.asarray(f["excitations/phi_deg"])
        npol = Fref.shape[1]
        freq = float(f["meta"].attrs["frequency_hz"])
    k = wavenumber(freq)
    _, g = rwg_features(v, tri, rwg)
    N = C.shape[1]
    ia = eidx // npol
    thr, phr = np.deg2rad(th[ia]), np.deg2rad(ph[ia])
    rh = np.stack([np.sin(thr) * np.cos(phr), np.sin(thr) * np.sin(phr), np.cos(thr)], -1)
    khat = -rh
    ref = Fref.reshape(-1, 2)[eidx]
    tt = torch.tensor
    quad = rwg_quadrature(tt(v)[None], tt(tri, dtype=torch.long)[None], {kk: tt(rwg[kk], dtype=torch.long)[None] for kk in RWG_KEYS})
    kk_t, th_t, ph_t = tt([k]), tt(thr)[None], tt(phr)[None]
    phase = np.exp(-1j * k * (khat @ g["mid"].T))                                   # (E,N)
    env = C / phase
    out = []
    for b in budgets:
        T = N if b >= N else int(round(b * N)) if b <= 1.0 else int(b)
        ids = select_tokens(g["mid"], g["n_avg"], T, method)
        idx, w, mass, _ = build_interpolation(g["mid"], g["n_avg"], g["support"], ids, k_interp)
        rec = np.empty_like(C)
        for e in range(C.shape[0]):
            J = fit_token_vectors(env[e], g["nu"], idx, w, ids.size)
            rec[e] = (g["nu"] * interpolate_numpy(J, idx, w)).sum(-1) * phase[e]
        F = far_field(tt(rec)[None], quad, kk_t, th_t, ph_t)[0].numpy()
        if enriched:                                       # plane-wave enriched decoder (oracle wave vectors)
            rec_e = np.empty_like(C)
            n_wave = []
            for e in range(C.shape[0]):
                plain = rec[e] / phase[e]                                # plain decoder's envelope
                gv = choose_token_wavevectors(env[e] - plain, g["mid"], g["n_avg"], ids, idx, w, k, residual=True)
                J0, J1 = fit_token_vectors_enriched(env[e], g["nu"], g["mid"], g["mid"][ids], idx, w, gv, k)
                rec_e[e] = (g["nu"] * interpolate_enriched(J0, J1, g["mid"], g["mid"][ids], idx, w, gv, k)).sum(-1) * phase[e]
                n_wave.append(float((np.abs(gv).sum(-1) > 0).mean()))
            Fe = far_field(tt(rec_e)[None], quad, kk_t, th_t, ph_t)[0].numpy()
        sub = np.zeros_like(C)
        s = (mass / np.maximum(g["support"][ids], 1e-30))
        sub[:, ids] = C[:, ids] * s[None, :]
        Fs = far_field(tt(sub)[None], quad, kk_t, th_t, ph_t)[0].numpy()
        copol = np.array([0 if p == 0 else 1 for p in (eidx % npol)])
        sig = lambda F_: 4 * np.pi * np.abs(F_[np.arange(len(eidx)), copol]) ** 2          # noqa: E731
        db = lambda x: 10 * np.log10(np.maximum(x, 1e-30))                                  # noqa: E731
        top = db(sig(ref)).max()
        sel = db(sig(ref)) > top - 30
        out.append(dict(tokens=int(ids.size), fraction=ids.size / N,
                        coef_rel_err=float(np.linalg.norm(rec - C) / np.linalg.norm(C)),
                        F_rel_err_interp=float(np.abs(F - ref).max() / np.abs(ref).max()),
                        sigma_rms_db_interp=float(np.sqrt(np.mean((db(sig(F)) - db(sig(ref)))[sel] ** 2))),
                        F_rel_err_subsample=float(np.abs(Fs - ref).max() / np.abs(ref).max()),
                        sigma_rms_db_subsample=float(np.sqrt(np.mean((db(sig(Fs)) - db(sig(ref)))[sel] ** 2)))))
        if enriched:
            out[-1].update(tokens_with_wave=float(np.mean(n_wave)), coef_rel_err_enriched=float(np.linalg.norm(rec_e - C) / np.linalg.norm(C)),
                           sigma_rms_db_enriched=float(np.sqrt(np.mean((db(sig(Fe)) - db(sig(ref)))[sel] ** 2))))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result")
    ap.add_argument("--budgets", nargs="+", type=float, default=[1.0, 0.5, 0.25, 0.12])
    ap.add_argument("--enriched", action="store_true", help="also the plane-wave enriched decoder (oracle wave vectors)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    res = study(a.result, a.budgets, enriched=a.enriched)
    if a.json:
        import json
        json.dump(res, open(a.json, "w"), indent=1)
    print(f"{'tokens':>7s} {'T/N':>6s} {'coef err':>9s} {'F err interp':>13s} {'dB rms interp':>14s} {'F err subsamp':>14s} {'dB rms subsamp':>15s}")
    for r in res:
        print(f"{r['tokens']:7d} {r['fraction']:6.2f} {r['coef_rel_err']:9.3f} {r['F_rel_err_interp']:13.2e} {r['sigma_rms_db_interp']:14.2f} "
              f"{r['F_rel_err_subsample']:14.2e} {r['sigma_rms_db_subsample']:15.2f}")
        if "sigma_rms_db_enriched" in r:
            print(f"        + plane-wave enriched decoder: coef err {r['coef_rel_err_enriched']:.3f}  dB rms "
                  f"{r['sigma_rms_db_enriched']:.2f}  (tokens with an extra wave: {100 * r['tokens_with_wave']:.0f} %)")


if __name__ == "__main__":
    main()
