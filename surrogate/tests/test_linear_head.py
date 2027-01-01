"""model.head=linear: the token current is complex linear in the incident field."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from rka_surrogate.constants import ETA0
from rka_surrogate.data import RcsDataset, collate
from rka_surrogate.linear_head import incident_state
from rka_surrogate.model import RcsOperator, build_model
from rka_surrogate.physics import incident_vectors, po_envelope

CFG = dict(dim=32, n_blocks=2, n_heads=4, rff_dim=16, exc_chunk=7, head="linear", lin_dim=16, lin_blocks=3, lin_heads=4,
           lin_rank=8)


def _batch(shard, budget=80, mode="eval", n=2, double=False):
    ds = RcsDataset(shard, dict(token_budget=budget, n_exc_per_item=10), splits=["train"], mode=mode)
    b = collate([ds[i] for i in range(n)])
    return {k: v.double() if double and torch.is_tensor(v) and v.dtype == torch.float32 else v for k, v in b.items()}


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    m = RcsOperator(**dict(CFG, **kw))
    torch.nn.init.normal_(m.lin_head.out.weight, std=0.1)          # a trained-like (non-zero) map
    return m


def _fields(b, khat, e):
    k = RcsOperator.wavenumber(b)
    arg = -(k * b["L"])[:, None, None] * torch.einsum("btx,bex->bte", b["tok_x"], khat)
    return arg, incident_state(b["tok_n"], khat, e, arg)


def _angles(b):
    th, ph = torch.deg2rad(b["exc_theta"].double()), torch.deg2rad(b["exc_phi"].double())
    return incident_vectors(th, ph, b["exc_pol"])


@pytest.fixture(scope="module")
def mapped(tiny_shard):
    b = _batch(tiny_shard, double=True)
    m = _model(po_residual=False).double().eval()
    with torch.no_grad():
        h = m.encode(b).double()
    return m, b, h


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def test_sum_complex_scale_and_zero(mapped):
    m, b, h = mapped
    khat, e = _angles(b)
    _, u = _fields(b, khat, e)
    with torch.no_grad():
        J = m.linear_map(h, b, u)
        assert float(J.abs().max()) > 1e-3
        c = torch.complex(*torch.randn(2, u.shape[2], dtype=torch.float64))
        mix = (u * c[None, None, :, None]).sum(2, keepdim=True)              # one field = sum of ALL plane waves
        assert _rel(m.linear_map(h, b, mix), (J * c[None, None, :, None]).sum(2, keepdim=True)) < 1e-10
        assert _rel(m.linear_map(h, b, u * (0.3 - 2.1j)), J * (0.3 - 2.1j)) < 1e-10
        assert float(m.linear_map(h, b, torch.zeros_like(u)).abs().max()) == 0.0
        # tangential up to the fp32 unit normals of the batch
        assert float((J * b["tok_n"][:, :, None]).sum(-1).abs().max()) < 1e-6 * float(J.abs().max())


def test_network_currents_with_phase_are_the_linear_map(mapped):
    """The envelope the decoder gets, times the incident phase, superposes over angles (fully linear head)."""
    m, b, h = mapped
    khat, e = _angles(b)
    arg, u = _fields(b, khat, e)
    with torch.no_grad():
        Jr, Ji, G = m._token_currents(h, b, khat, e, b["exc_pol"], None)
        full = (torch.complex(Jr, Ji) * torch.exp(1j * arg.permute(0, 2, 1))[..., None]).sum(1) * ETA0
        assert G is None
        assert _rel(full, m.linear_map(h, b, u.sum(2, keepdim=True))[:, :, 0]) < 1e-10


def test_po_residual_breaks_angle_superposition_only_through_po(tiny_shard):
    b = _batch(tiny_shard, double=True)
    m = _model(po_residual=True).double().eval()
    khat, e = _angles(b)
    with torch.no_grad():
        h = m.encode(b).double()
        arg, u = _fields(b, khat, e)
        ph = torch.exp(1j * arg.permute(0, 2, 1))[..., None]
        Jr, Ji, _ = m._token_currents(h, b, khat, e, b["exc_pol"], None)
        po = po_envelope(b["tok_n"][:, None], khat[:, :, None], e[:, :, None])
        net = ((torch.complex(Jr, Ji) - po) * ph).sum(1) * ETA0
        assert _rel(net, m.linear_map(h, b, u.sum(2, keepdim=True))[:, :, 0]) < 1e-10
        # two polarisations at one angle still superpose with PO: e = cos a theta + sin a phi
        th, pp = torch.tensor([[1.1]] * 2).double(), torch.tensor([[0.4]] * 2).double()
        zero = torch.zeros(2, 1, dtype=torch.long)
        kh, e0 = incident_vectors(th, pp, zero)
        _, e1 = incident_vectors(th, pp, zero + 1)
        cur = lambda ee: torch.complex(*m._token_currents(h, b, kh, ee, zero, None)[:2])   # noqa: E731
        assert _rel(cur(0.6 * e0 + 0.8 * e1), 0.6 * cur(e0) + 0.8 * cur(e1)) < 1e-10


def test_untrained_models(tiny_shard):
    """po_residual: PO like the FiLM head; fully linear: n x H on every token."""
    b = _batch(tiny_shard)
    with torch.no_grad():
        film = RcsOperator(**{k: v for k, v in CFG.items() if k != "head"}).eval()(b)["F"]
        lin = RcsOperator(**CFG).eval()(b)["F"]
        assert _rel(lin, film) < 1e-5
        m = RcsOperator(**CFG, po_residual=False).eval()
        khat, e = (t.float() for t in _angles(b))
        Jr, Ji, _ = m._token_currents(m.encode(b), b, khat, e, b["exc_pol"], None)
        want = torch.cross(b["tok_n"][:, None].expand_as(Jr), torch.cross(khat, e, dim=-1)[:, :, None].expand_as(Jr), dim=-1)
        ok = b["tok_mask"][:, None, :, None]
        assert float(((Jr * ETA0 - want) * ok).abs().max()) < 1e-4 and float((Ji * ETA0 * ok).abs().max()) < 1e-4


def test_phase_extraction_off_gives_the_same_field(tiny_shard):
    """T = N: the decoder is exact at the RWG midpoints, so both conventions give the same coefficients."""
    b = _batch(tiny_shard, budget=None, mode="train")
    for po in (True, False):
        out = []
        for pe in (True, False):
            with torch.no_grad():
                out.append(_model(po_residual=po, phase_extraction=pe).eval()(b)["coeff"])
        assert _rel(out[1], out[0]) < 2e-3


def test_padding_does_not_change_the_result(tiny_shard):
    """A design alone and the same design padded next to a larger token set."""
    ds = [RcsDataset(tiny_shard, dict(token_budget=t, n_exc_per_item=10), splits=["train"], mode="eval") for t in (50, 90)]
    m = _model().eval()
    with torch.no_grad():
        alone = m(collate([ds[0][0]]))["F"][0]
        padded = m(collate([ds[0][0], ds[1][1]]))["F"][0]
    assert _rel(padded, alone) < 1e-4


def test_training_step_reaches_every_parameter(tiny_shard):
    b = _batch(tiny_shard, mode="train")
    grads = []
    for ckpt in (False, True):
        m = _model(grad_checkpoint=ckpt)
        m.train()
        out = m(b)
        (out["sigma_norm"].log1p().sum() + out["coeff"].abs().sum()).backward()
        gn = {n: p.grad for n, p in m.named_parameters()}
        assert all(g is not None and torch.isfinite(g).all() for g in gn.values())
        assert all(float(g.abs().sum()) > 0 for n, g in gn.items() if n.startswith("lin_head"))
        grads.append(torch.cat([v.flatten() for v in gn.values()]))
    torch.testing.assert_close(grads[1], grads[0], rtol=1e-3, atol=1e-5)


def test_bf16_autocast_keeps_the_head_in_fp32(tiny_shard):
    b = _batch(tiny_shard)
    m = _model().eval()
    with torch.no_grad():
        ref = m(b)["F"]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = m(b)["F"]
    assert out.dtype == torch.complex64 and _rel(out, ref) < 0.1


def test_old_configs_keep_the_film_head_and_bad_combinations_fail():
    cfg = dict(dim=32, n_blocks=1, rff_dim=16, head_dim=32, cond_dim=16)
    names = set(RcsOperator(**cfg).state_dict())
    assert {"exc_film.proj.weight", "head_out.weight"} <= names and not any(n.startswith("lin_") for n in names)
    for bad in (dict(decoder="xattn"), dict(decoder="query"), dict(head_mix_layers=1), dict(enrich_waves=1), dict(lin_dim=10)):
        with pytest.raises(ValueError):
            RcsOperator(**dict(CFG, **bad))
    with pytest.raises(ValueError):
        RcsOperator(head="mlp")
    with pytest.raises(ValueError):
        build_model(dict(arch="abupt", head="linear"))
    assert np.isfinite(sum(p.numel() for p in build_model(dict(CFG, arch="rcs")).parameters()))
