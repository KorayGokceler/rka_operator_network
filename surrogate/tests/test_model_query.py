"""AB-UPT query decoder (model.decoder = query): RWGs as queries through the trunk, attending only to the anchors.

The data package ships the query keys (q_idx, q_mask, q_feat, q_coef_re/im, tok_rwg); here they are built by hand
from a fine-feature batch so that the model can be tested on its own."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from rka_surrogate.model import RcsOperator
from rka_surrogate.physics import incident_vectors, po_envelope
from rka_surrogate.rwg import RWG_KEYS, rwg_quadrature
from test_model import SMALL, _batch

QA = dict(SMALL, backbone="anchor", n_anchors=20, decoder="query")


def _tok_rwg(b) -> torch.Tensor:
    """RWG index of every token: the token features are rows of the RWG features (tok_feat = rwg_feat[tok_ids])."""
    B, T = b["tok_mask"].shape
    out = torch.zeros(B, T, dtype=torch.long)
    for i in range(B):
        n = int(b["rwg_mask"][i].sum())
        rows = {r.tobytes(): j for j, r in enumerate(b["rwg_feat"][i, :n].numpy())}
        for t in range(int(b["tok_mask"][i].sum())):
            out[i, t] = rows[b["tok_feat"][i, t].numpy().tobytes()]
    return out


def _with_queries(b, n_query=50, seed=0):
    """Training-style batch: random query RWGs (q_*), no full coef_re/rwg_feat, plus tok_rwg."""
    g = torch.Generator().manual_seed(seed)
    B = b["rwg_mask"].shape[0]
    q = torch.stack([torch.randperm(int(b["rwg_mask"][i].sum()), generator=g)[:n_query] for i in range(B)])
    ar = torch.arange(B)[:, None]
    qb = {k: v for k, v in b.items() if k not in ("coef_re", "coef_im", "rwg_feat")}
    qb.update(q_idx=q, q_mask=torch.ones_like(q, dtype=torch.bool), q_feat=b["rwg_feat"][ar, q],
              q_coef_re=b["coef_re"].gather(2, q[:, None].expand(-1, b["coef_re"].shape[1], -1)),
              q_coef_im=b["coef_im"].gather(2, q[:, None].expand(-1, b["coef_im"].shape[1], -1)),
              tok_rwg=_tok_rwg(b))
    return qb


def _randomise(m, std=0.05):
    for p in m.head_out.parameters():
        torch.nn.init.normal_(p, std=std)


@pytest.fixture(scope="module")
def fine(tiny_shard):
    _, b = _batch(tiny_shard, 60, mode="train", n=2, fine_features=True)
    assert b["coef_re"].shape[1] > 0
    return b


def test_query_requires_anchor_backbone():
    with pytest.raises(ValueError, match="anchor"):
        RcsOperator(**dict(QA, backbone="galerkin"))
    with pytest.raises(ValueError, match="phase_extraction"):
        RcsOperator(**dict(QA, phase_extraction=False))
    with pytest.raises(ValueError, match="head_mix"):
        RcsOperator(**dict(QA, head_mix_layers=1))


def test_query_adds_no_parameters():
    torch.manual_seed(0)
    a = RcsOperator(**dict(QA, decoder="interp"))
    b = RcsOperator(**QA)
    assert [n for n, _ in a.named_parameters()] == [n for n, _ in b.named_parameters()]


def test_training_outputs_and_gradients(fine):
    qb = _with_queries(fine)
    torch.manual_seed(0)
    m = RcsOperator(**QA).train()
    _randomise(m)
    out = m(qb)
    B, Q = qb["q_idx"].shape
    kq, T = qb["q_coef_re"].shape[1], qb["tok_mask"].shape[1]
    assert out["coeff_q"].shape == (B, kq, Q) and out["coeff_q"].dtype == torch.complex64
    assert out["coeff_tok"].shape == (B, kq, T) and out["coeff_tok"].dtype == torch.complex64
    assert "coeff" not in out
    for key in ("coeff_q", "coeff_tok", "sigma"):
        assert torch.isfinite(torch.view_as_real(out[key]) if out[key].is_complex() else out[key]).all(), key
    # the far field of a training batch is the interp path: identical to decoder=interp with the same weights
    ref = RcsOperator(**dict(QA, decoder="interp")).train()
    ref.load_state_dict(m.state_dict())
    torch.testing.assert_close(out["F"], ref(qb)["F"], rtol=1e-5, atol=1e-9)
    tgt = torch.complex(qb["q_coef_re"], qb["q_coef_im"])
    (out["coeff_q"] - tgt).abs().square().sum().backward()
    for prefix in ("encoder.", "blocks.0.mixer.q.", "blocks.0.mixer.kv.", "blocks.1.ffn.", "mps.0.msg.", "mps.1.upd.",
                   "films.0.", "exc_film.", "head.", "head_out.", "norm."):
        ps = [p for n, p in m.named_parameters() if n.startswith(prefix)]
        assert ps and any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in ps), prefix
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in ps), prefix


def test_full_decoding_chunk_invariance(fine):
    torch.manual_seed(1)
    m = RcsOperator(**dict(QA, query_chunk=10000)).eval()
    _randomise(m, 0.2)
    with torch.no_grad():
        a = m(fine)
        m.cfg["query_chunk"] = 7
        b = m(fine)
    assert a["coeff"].shape == fine["coef_re"].shape
    torch.testing.assert_close(b["coeff"], a["coeff"], rtol=1e-5, atol=1e-5 * float(a["coeff"].abs().max()))
    torch.testing.assert_close(b["F"], a["F"], rtol=1e-5, atol=1e-5 * float(a["F"].abs().max()))


def test_query_subset_matches_full_decoding(fine):
    qb = _with_queries(fine, n_query=77, seed=3)
    torch.manual_seed(2)
    m = RcsOperator(**QA).eval()
    _randomise(m, 0.2)
    with torch.no_grad():
        full = m(fine)["coeff"]
        sub = m(qb)["coeff_q"]
        pred = m.predict_coefficients(fine)
    want = full.gather(2, qb["q_idx"][:, None].expand(-1, full.shape[1], -1))
    torch.testing.assert_close(sub, want, rtol=1e-4, atol=1e-5 * float(want.abs().max()))
    torch.testing.assert_close(pred[:, :full.shape[1]], full, rtol=1e-4, atol=1e-5 * float(full.abs().max()))


def test_grad_checkpoint_is_exact(fine):
    qb = _with_queries(fine)
    res = []
    for ckpt in (False, True):
        torch.manual_seed(4)
        m = RcsOperator(**dict(QA, grad_checkpoint=ckpt)).train()
        _randomise(m)
        out = m(qb)
        (out["coeff_q"].abs().square().sum() + out["sigma_norm"].log1p().sum()).backward()
        res.append((out["coeff_q"].detach(), torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])))
    torch.testing.assert_close(res[0][0], res[1][0], rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(res[0][1], res[1][1], rtol=2e-3, atol=1e-6)


def _po_coefficients(b):
    """Collocation PO at every RWG: nu . 2 n x H_inc (average normal) with the incident phase at the RWG midpoint."""
    rwg = {k: b[f"rwg_{k}"].long() for k in RWG_KEYS}
    quad = rwg_quadrature(b["verts"], b["tris"].long(), rwg, b["rwg_mask"], 6, dtype=torch.float32)
    feat = b["rwg_feat"]
    from rka_surrogate.model import _IDX
    n = torch.stack([feat[..., _IDX["n" + a]] for a in "xyz"], -1)
    kc = b["coef_re"].shape[1]
    th, ph = torch.deg2rad(b["exc_theta"][:, :kc]), torch.deg2rad(b["exc_phi"][:, :kc])
    kh, e = incident_vectors(th, ph, b["exc_pol"][:, :kc])
    J = po_envelope(n[:, None], kh[:, :, None], e[:, :, None])                 # (B,E,N,3) A/m
    env = (J * quad.nu[:, None]).sum(-1) * b["rwg_mask"][:, None]
    k = (2 * np.pi * b["freq_hz"] / 299792458.0).float()
    arg = -k[:, None, None] * torch.einsum("bnx,bex->ben", quad.mid, kh)
    return torch.complex(env * torch.cos(arg), env * torch.sin(arg))


def test_untrained_query_is_full_mesh_po(fine):
    """Zero-initialised head: the query path is collocation PO on the full mesh (as an untrained xattn model)."""
    torch.manual_seed(5)
    m = RcsOperator(**QA).eval()
    xa = RcsOperator(**dict(SMALL, backbone="anchor", n_anchors=20, decoder="xattn", dec_dim=16, dec_heads=4,
                            dec_head_dim=16)).eval()
    with torch.no_grad():
        out, ref = m(fine), xa(fine)
        po = _po_coefficients(fine)
    scale = float(po.abs().max())
    assert scale > 0
    torch.testing.assert_close(out["coeff"], po, rtol=1e-4, atol=1e-5 * scale)
    torch.testing.assert_close(out["coeff"], ref["coeff"], rtol=1e-4, atol=1e-5 * scale)
    torch.testing.assert_close(out["F"], ref["F"], rtol=1e-4, atol=1e-5 * float(ref["F"].abs().max()))


def test_query_farfield_switch(fine, tiny_shard):
    """query_farfield true: far field of the query (full-mesh PO) coefficients; false: the interp path (token PO
    interpolated). Untrained, they equal the xattn and the interp baselines."""
    torch.manual_seed(6)
    m = RcsOperator(**QA).eval()
    interp = RcsOperator(**dict(QA, decoder="interp")).eval()
    xa = RcsOperator(**dict(SMALL, backbone="anchor", n_anchors=20, decoder="xattn", dec_dim=16, dec_heads=4,
                            dec_head_dim=16)).eval()
    with torch.no_grad():
        a = m(fine)
        m.cfg["query_farfield"] = False
        b = m(fine)
        ref_q, ref_i = xa(fine)["F"], interp(fine)["F"]
    for out in (a, b):
        assert torch.isfinite(torch.view_as_real(out["F"])).all() and torch.isfinite(out["sigma"]).all()
    torch.testing.assert_close(a["F"], ref_q, rtol=1e-4, atol=1e-5 * float(ref_q.abs().max()))
    torch.testing.assert_close(b["F"], ref_i, rtol=1e-4, atol=1e-5 * float(ref_i.abs().max()))
    torch.testing.assert_close(b["coeff"], a["coeff"])        # coeff always from the query path


def test_token_coefficients_untrained(fine):
    """coeff_tok of an untrained model = PO at the token RWGs (token normal = RWG average normal)."""
    qb = _with_queries(fine)
    torch.manual_seed(7)
    m = RcsOperator(**QA).eval()
    with torch.no_grad():
        out = m(qb)
        po = _po_coefficients(fine)
    tr = qb["tok_rwg"]
    want = po.gather(2, tr[:, None].expand(-1, po.shape[1], -1)) * qb["tok_mask"][:, None]
    torch.testing.assert_close(out["coeff_tok"], want, rtol=1e-4, atol=1e-5 * float(po.abs().max()))
    wq = po.gather(2, qb["q_idx"][:, None].expand(-1, po.shape[1], -1))
    torch.testing.assert_close(out["coeff_q"], wq, rtol=1e-4, atol=1e-5 * float(po.abs().max()))


def test_full_decoding_needs_rwg_features(fine):
    b = {k: v for k, v in fine.items() if k != "rwg_feat"}
    m = RcsOperator(**QA).eval()
    with pytest.raises(KeyError, match="fine_features"):
        m(b)


def test_fused_variants_and_autocast(fine):
    """fused_mp / fused_head are exact rewrites on the query path too; bf16 autocast runs (phases stay fp32)."""
    qb = _with_queries(fine)
    torch.manual_seed(8)
    m = RcsOperator(**QA).eval()
    _randomise(m, 0.2)
    f = RcsOperator(**dict(QA, fused_mp=True, fused_head=True)).eval()
    f.load_state_dict(m.state_dict())
    with torch.no_grad():
        a, b = m(qb)["coeff_q"], f(qb)["coeff_q"]
        a_full, b_full = m(fine)["coeff"], f(fine)["coeff"]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            c = m(qb)
            d = m(fine)
    torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-5 * float(a.abs().max()))
    torch.testing.assert_close(b_full, a_full, rtol=1e-4, atol=1e-5 * float(a_full.abs().max()))
    assert c["coeff_q"].dtype == torch.complex64 and d["coeff"].dtype == torch.complex64
    assert float((c["coeff_q"] - a).abs().max()) < 0.1 * float(a.abs().max())
    assert torch.isfinite(d["sigma"]).all()
