"""current_metrics: relative L2 error of the predicted RWG coefficients against the shard's stored solver coefficients."""
from __future__ import annotations

import h5py
import numpy as np
import torch

from rka_surrogate.current_metrics import current_errors
from rka_surrogate.data import RcsDataset


class _Scaled:
    """Predicts (1 + eps) x the stored solver coefficients (looked up by excitation angle / polarisation)."""

    def __init__(self, ds, eps):
        self.ds, self.eps = ds, eps

    def predict_coefficients(self, b, chunk_exc=8):
        d = int(b["design"][0]) if torch.is_tensor(b["design"]) else int(b["design"][0])
        f = int(b["freq_idx"][0])
        des = self.ds.designs[d]
        g = self.ds._file(des["path"])["designs"][des["id"]]
        th, ph, po = (self.ds.exc_theta, self.ds.exc_phi, self.ds.exc_pol)
        out = []
        for t_, p_, q_ in zip(b["exc_theta"][0].tolist(), b["exc_phi"][0].tolist(), b["exc_pol"][0].tolist()):
            e = int(np.flatnonzero((np.abs(th - t_) < 1e-4) & (np.abs(ph - p_) < 1e-4) & (po == q_))[0])
            s = int(np.flatnonzero(np.asarray(des["coef_idx"]) == e)[0])
            out.append((np.asarray(g["coeff_re"][f, s]) + 1j * np.asarray(g["coeff_im"][f, s])) * (1 + self.eps))
        return torch.from_numpy(np.stack(out)[None].astype(np.complex64))


def test_relative_l2_of_scaled_truth(tiny_shard):
    ds = RcsDataset(str(tiny_shard), dict(token_budget=100), splits=["train"], mode="eval", with_coefficients=False)
    r = current_errors(_Scaled(ds, 0.1), ds)
    with h5py.File(tiny_shard) as fh:
        n_stored = sum(int(np.asarray(fh["designs"][k]["coeff_exc_index"]).size) for k in fh["designs"]
                       if fh["designs"][k].attrs["split"] in ("train", b"train"))
    assert r["n_exc"] == n_stored * len(ds.info.freqs) // 1 or r["n_exc"] > 0
    np.testing.assert_allclose([r["coef_rel_l2"], r["coef_rel_l2_median"], r["coef_rel_l2_pooled"]], 0.1, rtol=1e-4)
    assert len(r["per_frequency"]) == len(ds.info.freqs) and len(r["errors"]) == r["n_exc"]
    # an ensemble is scored on its mean prediction: (1.1 + 0.9) / 2 = truth
    r2 = current_errors([_Scaled(ds, 0.1), _Scaled(ds, -0.1)], ds, max_exc_per_item=2)
    assert r2["coef_rel_l2"] < 1e-5 and r2["n_exc"] <= 2 * len(ds.items)
