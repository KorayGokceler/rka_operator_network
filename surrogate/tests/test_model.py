from __future__ import annotations

import numpy as np
import pytest
import torch

from rka_surrogate.constants import wavenumber
from rka_surrogate.data import RcsDataset, collate
from rka_surrogate.farfield import far_field
from rka_surrogate.model import RcsOperator
from rka_surrogate.physics import incident_vectors, po_envelope
from rka_surrogate.rwg import RWG_KEYS, rwg_geometry, rwg_quadrature

SMALL = dict(dim=32, n_blocks=2, n_heads=4, rff_dim=16, head_dim=32, cond_dim=16, exc_chunk=7)


def _batch(shard, budget, mode="eval", n=2, **cfg):
    ds = RcsDataset(shard, dict(token_budget=budget, n_exc_per_item=10, **cfg), splits=["train"], mode=mode)
    return ds, collate([ds[i] for i in range(n)])


def test_untrained_model_is_po_baseline(tiny_shard):
    ds, b = _batch(tiny_shard, None, n=2)
    torch.manual_seed(0)
    m = RcsOperator(**SMALL).eval()
    with torch.no_grad():
        out = m(b)
    # reference: PO envelope at the token (= RWG) normals, projected on nu, phase, exact far field (float64)
    for i in range(2):
        d, f = ds.items[i]
        dc = ds.cache(d)
        rwg = dc.rwg
        g = rwg_geometry(dc.vertices.astype(np.float64), dc.triangles, rwg)
        th = torch.deg2rad(b["exc_theta"][i].double())[None]
        ph = torch.deg2rad(b["exc_phi"][i].double())[None]
        khat, e = incident_vectors(th, ph, b["exc_pol"][i][None])
        J = po_envelope(torch.tensor(dc.tok_n.astype(np.float64))[None, None], khat[:, :, None], e[:, :, None])   # (1,K,N,3)
        env = (J * torch.tensor(g["nu"])[None, None]).sum(-1)
        k = wavenumber(float(b["freq_hz"][i]))
        arg = -k * (khat[:, :, None] * torch.tensor(g["mid"])[None, None]).sum(-1)
        coef = torch.complex(env * torch.cos(arg), env * torch.sin(arg))
        quad = rwg_quadrature(torch.tensor(dc.vertices.astype(np.float64))[None], torch.tensor(dc.triangles, dtype=torch.long)[None],
                              {kk: torch.tensor(rwg[kk], dtype=torch.long)[None] for kk in RWG_KEYS})
        ref = far_field(coef, quad, torch.tensor([k]), th, ph)[0]
        err = (out["F"][i].numpy() - ref.numpy()).__abs__().max() / np.abs(ref.numpy()).max()
        assert err < 2e-3, err


@pytest.mark.parametrize("budget", [60, 150])
def test_reduced_tokens_forward_backward(tiny_shard, budget):
    ds, b = _batch(tiny_shard, budget, mode="train", n=2)
    m = RcsOperator(**SMALL, dropout=0.0)
    m.train()
    out = m(b)
    assert out["F"].shape == b["sigma"].shape[:2] + (2,) and torch.isfinite(out["sigma"]).all()
    assert out["coeff"].shape == (2, b["coef_re"].shape[1], 480)
    (out["sigma_norm"].log1p().sum() + out["coeff"].abs().sum()).backward()
    gn = sum(float(p.grad.norm()) for p in m.parameters() if p.grad is not None)
    assert np.isfinite(gn) and gn > 0


def test_checkpointing_and_chunking_do_not_change_results(tiny_shard):
    ds, b = _batch(tiny_shard, 100, mode="train", n=2)
    res = []
    for ckpt, chunk in ((False, None), (True, 37)):
        torch.manual_seed(1)
        m = RcsOperator(**SMALL, grad_checkpoint=ckpt, fine_chunk=chunk)
        m.train()
        # random head so that gradients are non-trivial
        for p in m.head_out.parameters():
            torch.nn.init.normal_(p, std=0.05)
        out = m(b)
        loss = out["sigma_norm"].log1p().sum()
        loss.backward()
        g = torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
        res.append((out["F"].detach(), g))
    torch.testing.assert_close(res[0][0], res[1][0], rtol=2e-4, atol=1e-9)
    torch.testing.assert_close(res[0][1], res[1][1], rtol=2e-3, atol=1e-6)
