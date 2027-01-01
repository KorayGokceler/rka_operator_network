"""AB-UPT operator (model.arch = abupt, rka_surrogate.abupt): anchors / queries / geometry branch / shared head.

The data package ships the AB-UPT index sets (a_idx, geo_idx, sn_idx, sn_nbr, masks, a_coef_*); here they are built
by hand with numpy + cKDTree from a fine-feature batch, as the contract defines them, so the model is tested on its
own (uniform anchors, uniform geometry points, uniform supernodes among them, radius graph with the supernode itself
in column 0, padded with masks; the second item gets fewer anchors to exercise the padding)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from scipy.spatial import cKDTree

from rka_surrogate.abupt import DEFAULT_ABUPT, AbuptOperator
from rka_surrogate.model import DEFAULT_MODEL, RcsOperator, build_model
from test_model import SMALL, _batch
from test_model_query import QA, _po_coefficients

TINY = dict(dim=32, n_heads=4, n_blocks=3, cond_dim=16, head_dim=32, exc_chunk=7, query_chunk=10000)
ROOT = Path(__file__).resolve().parents[2]


def _abupt_keys(b, n_anchor=64, n_query=0, G=240, S=60, K=8, seed=0, shrink=11):
    """AB-UPT index sets for a collated fine-feature batch (numpy + cKDTree). Item i gets n_anchor - i*shrink anchors."""
    rng = np.random.default_rng(seed)
    feat, rmask = b["rwg_feat"].numpy(), b["rwg_mask"].numpy()
    B = feat.shape[0]
    items = []
    for i in range(B):
        n = int(rmask[i].sum())
        f = feat[i, :n]
        A = min(n_anchor - i * shrink, n)
        perm = rng.permutation(n)
        it = dict(a=np.sort(perm[:A]))
        Q = min(n_query, n - A)
        if Q > 0:
            it["q"] = np.sort(perm[A:A + Q])
        g = np.sort(rng.permutation(n)[:min(G, n)])
        sn = np.sort(rng.permutation(g.size)[:min(S, g.size)])
        area = float(np.sum(f[:, 19].astype(np.float64) ** 2))                  # sqrtSupport^2 = support / L^2
        r = 2.5 * np.sqrt(area / g.size)
        dist, nbr = cKDTree(f[g, :3]).query(f[g][sn, :3], k=K, distance_upper_bound=r * (1 + 1e-9))
        m = np.isfinite(dist)
        nbr[~m] = 0
        assert (nbr[:, 0] == sn).all() and m[:, 0].all()                         # supernode = own neighbour
        it.update(g=g, sn=sn, nbr=nbr.astype(np.int64), nm=m)
        items.append(it)

    def pad(key, shape_fn, dtype):
        n = max(it[key].shape[0] for it in items)
        out = np.zeros((B, n) + shape_fn, dtype)
        msk = np.zeros((B, n), bool)
        for i, it in enumerate(items):
            out[i, :it[key].shape[0]] = it[key]
            msk[i, :it[key].shape[0]] = True
        return torch.from_numpy(out), torch.from_numpy(msk)

    a, am = pad("a", (), np.int64)
    g, gm = pad("g", (), np.int64)
    sn, snm = pad("sn", (), np.int64)
    nbr, _ = pad("nbr", (K,), np.int64)
    nm, _ = pad("nm", (K,), bool)
    out = dict(a_idx=a, a_mask=am, geo_idx=g, geo_mask=gm, sn_idx=sn, sn_mask=snm, sn_nbr=nbr, sn_nbr_mask=nm)
    if "q" in items[0]:
        out["q_idx"], out["q_mask"] = pad("q", (), np.int64)
    return out


def _train_batch(fine, **kw):
    """Training-style batch: anchor labels (a_coef_*) and optionally queries, no full coefficient rows."""
    tb = {k: v for k, v in fine.items() if k not in ("coef_re", "coef_im")}
    tb.update(_abupt_keys(fine, **kw))
    kc = fine["coef_re"].shape[1]
    for p, key in (("a", "a_idx"), ("q", "q_idx")):
        if key in tb:
            ix = tb[key][:, None].expand(-1, kc, -1)
            tb[f"{p}_coef_re"] = fine["coef_re"].gather(2, ix)
            tb[f"{p}_coef_im"] = fine["coef_im"].gather(2, ix)
    return tb


def _randomise(m, std=0.1):
    """Non-trivial weights: head output and every (zero-initialised) FiLM (blocks and excitation)."""
    for name, p in m.named_parameters():
        if name.startswith(("head_out", "exc_film")) or ".film." in name:
            torch.nn.init.normal_(p, std=std)


@pytest.fixture(scope="module")
def fine(tiny_shard):
    _, b = _batch(tiny_shard, None, mode="train", n=2, fine_features=True)
    assert b["coef_re"].shape[1] > 0
    return b


@pytest.fixture(scope="module")
def full(fine):
    """Eval-style batch: full coefficient rows + deterministic index sets."""
    return dict(fine, **_abupt_keys(fine, seed=1))


# ---------------------------------------------------------------------------------------------- construction
def test_construct_defaults_and_ignored_keys():
    m = AbuptOperator()
    n = sum(p.numel() for p in m.parameters())
    assert m.cfg["dim"] == 192 and len(m.blocks) == 12 and len(m.geo_blocks) == 1
    assert 4e6 < n < 12e6, n                                     # ViT-tiny trunk + adaLN FiLMs + head
    base = yaml.safe_load((ROOT / "surrogate/configs/base.yaml").read_text())["model"]
    mb = AbuptOperator(**dict(base, dim=192, n_heads=3, n_blocks=12))
    assert {"backbone", "n_anchors", "decoder", "rff_dim", "local_mp"} <= set(mb.ignored)
    assert sum(p.numel() for p in mb.parameters()) == n
    with pytest.raises(ValueError, match="unknown"):
        AbuptOperator(not_a_key=1)
    with pytest.raises(ValueError, match="head_mix_layers"):
        AbuptOperator(head_mix_layers=1)
    with pytest.raises(ValueError, match="phase_extraction"):
        AbuptOperator(phase_extraction=False)
    with pytest.raises(ValueError, match="n_heads"):
        AbuptOperator(dim=30, n_heads=4)


def test_build_model_dispatch():
    assert isinstance(build_model({}), RcsOperator)
    assert isinstance(build_model(dict(SMALL, arch="rcs")), RcsOperator)
    assert isinstance(build_model(dict(TINY, arch="abupt")), AbuptOperator)
    # one schema for both: abupt-only keys are dropped for rcs, rcs-only keys ignored by abupt
    torch.manual_seed(0)
    a = build_model(dict(SMALL, arch="rcs", mlp_ratio=4, geo_blocks=1))
    torch.manual_seed(0)
    b = RcsOperator(**SMALL)
    assert [n for n, _ in a.named_parameters()] == [n for n, _ in b.named_parameters()]
    with pytest.raises(ValueError, match="arch"):
        build_model(dict(arch="nope"))
    with pytest.raises(ValueError):
        build_model(dict(arch="rcs", not_a_key=1))
    assert set(DEFAULT_ABUPT) & set(DEFAULT_MODEL) >= {"dim", "n_heads", "n_blocks", "cond_dim", "head_dim"}


# ---------------------------------------------------------------------------------------------- outputs
def test_train_and_full_mode_shapes(fine, full):
    tb = _train_batch(fine, n_query=40)
    torch.manual_seed(0)
    m = AbuptOperator(**TINY).train()
    out = m(tb)
    B, A = tb["a_idx"].shape
    Q = tb["q_idx"].shape[1]
    kc = tb["a_coef_re"].shape[1]
    assert set(out) == {"coeff_a", "coeff_q"}
    assert out["coeff_a"].shape == (B, kc, A) and out["coeff_a"].dtype == torch.complex64
    assert out["coeff_q"].shape == (B, kc, Q) and out["coeff_q"].dtype == torch.complex64
    assert (out["coeff_a"][~tb["a_mask"][:, None].expand(-1, kc, -1)] == 0).all()      # padded anchors: 0
    m.eval()
    with torch.no_grad():
        o = m(full)
    K, N = full["exc_theta"].shape[1], full["rwg_mask"].shape[1]
    assert o["F"].shape == (B, K, 2) and o["F"].dtype == torch.complex64
    assert o["sigma"].shape == (B, K, 2) and o["sigma_norm"].shape == (B, K, 2)
    assert o["coeff"].shape == (B, full["coef_re"].shape[1], N) and o["coeff"].dtype == torch.complex64
    assert "coeff_a" not in o                                    # no a_coef_re in an eval batch
    for v in o.values():
        assert torch.isfinite(torch.view_as_real(v) if v.is_complex() else v).all()
    with torch.no_grad():                                        # full mode on a training batch (train.ff_every)
        of = m(tb, mode="full")
    assert of["coeff_a"].shape == (B, kc, A) and of["coeff_q"].shape == (B, kc, Q) and "sigma" in of


def test_anchor_head_matches_full_decoding(fine):
    """An anchor decoded as a query sees exactly what it sees as an anchor (q from itself, k/v from all anchors, the
    same blocks): coeff_a of the train mode equals the full decoding at the anchor RWGs up to float rounding (the
    two paths use differently batched matmuls / attention calls, so not bit-identical); the query subset equals the
    full decoding at those RWGs (same per-row computation)."""
    tb = _train_batch(fine, n_query=50, seed=3)
    torch.manual_seed(1)
    m = AbuptOperator(**TINY).eval()
    _randomise(m)
    with torch.no_grad():
        tr = m(tb, mode="train")
        fu = m(tb, mode="full")
    sc = float(fu["coeff"].abs().max())
    torch.testing.assert_close(tr["coeff_a"], fu["coeff_a"], rtol=1e-4, atol=1e-5 * sc)
    torch.testing.assert_close(tr["coeff_q"], fu["coeff_q"], rtol=1e-5, atol=1e-6 * sc)
    # PO residual alone would agree trivially: the network part must be non-trivial
    m0 = AbuptOperator(**TINY).eval()
    with torch.no_grad():
        po = m0(tb, mode="train")["coeff_a"]
    assert float((tr["coeff_a"] - po).abs().max()) > 1e-3 * sc


def test_decode_queries_chunk_invariance_and_idx(full):
    torch.manual_seed(2)
    m = AbuptOperator(**TINY).eval()
    _randomise(m)
    with torch.no_grad():
        ctx = m.encode(full)
        a = m.decode_queries(full, ctx)
        m.cfg["query_chunk"] = 37
        b = m.decode_queries(full, ctx)
        idx = torch.stack([torch.randperm(int(full["rwg_mask"][i].sum()))[:70] for i in range(2)])
        c = m.decode_queries(full, ctx, idx)
    torch.testing.assert_close(b["u"], a["u"], rtol=1e-5, atol=1e-6)
    ar = torch.arange(2)[:, None]
    torch.testing.assert_close(c["u"], a["u"][ar, idx], rtol=1e-5, atol=1e-6)
    assert c["mask"].all() and (a["mask"] == full["rwg_mask"]).all()
    assert (a["u"][~full["rwg_mask"]] == 0).all()


def test_queries_do_not_change_anchors(full):
    """Perturbing the features of an RWG that is neither an anchor nor a geometry point changes its own query latent
    only: the anchors and every other query are unchanged (bit-identical)."""
    torch.manual_seed(3)
    m = AbuptOperator(**TINY).eval()
    _randomise(m)
    used = set(full["a_idx"][0].tolist()) | set(full["geo_idx"][0].tolist())
    j = next(i for i in range(int(full["rwg_mask"][0].sum())) if i not in used)
    pb = dict(full, rwg_feat=full["rwg_feat"].clone())
    pb["rwg_feat"][0, j] += 0.3
    with torch.no_grad():
        c0, c1 = m.encode(full), m.encode(pb)
        q0, q1 = m.decode_queries(full, c0), m.decode_queries(pb, c1)
    assert torch.equal(c0["u"], c1["u"])
    keep = torch.ones(q0["u"].shape[1], dtype=torch.bool)
    keep[j] = False
    torch.testing.assert_close(q1["u"][0, keep], q0["u"][0, keep], rtol=0, atol=1e-6)
    assert float((q1["u"][0, j] - q0["u"][0, j]).abs().max()) > 1e-4


def test_anchor_permutation_equivariance(full):
    torch.manual_seed(4)
    m = AbuptOperator(**TINY).eval()
    _randomise(m)
    one = {k: (v[:1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == 2 else v) for k, v in full.items()}
    A = int(one["a_mask"].sum())
    perm = torch.randperm(A)
    ob = dict(one, a_idx=one["a_idx"][:, :A], a_mask=one["a_mask"][:, :A])
    pb = dict(ob, a_idx=ob["a_idx"][:, perm])
    with torch.no_grad():
        u0 = m.encode(ob)["u"]
        u1 = m.encode(pb)["u"]
        q0 = m.decode_queries(ob, m.encode(ob))["u"]
        q1 = m.decode_queries(pb, m.encode(pb))["u"]
    torch.testing.assert_close(u1, u0[:, perm], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q1, q0, rtol=1e-5, atol=1e-5)     # queries see the anchors as a set


def test_untrained_is_po(full):
    """Zero-initialised head: full-mesh collocation PO coefficients and far field, as RcsOperator decoder=query."""
    torch.manual_seed(5)
    m = AbuptOperator(**TINY).eval()
    ref = RcsOperator(**QA).eval()
    with torch.no_grad():
        out, r = m(full), ref(full)
        po = _po_coefficients(full)
        pred = m.predict_coefficients(full, chunk_exc=3)
    sc = float(po.abs().max())
    torch.testing.assert_close(out["coeff"], po, rtol=1e-4, atol=1e-5 * sc)
    torch.testing.assert_close(out["F"], r["F"], rtol=1e-4, atol=1e-5 * float(r["F"].abs().max()))
    torch.testing.assert_close(out["sigma"], r["sigma"], rtol=1e-3, atol=1e-6 * float(r["sigma"].max()))
    kc = po.shape[1]
    torch.testing.assert_close(pred[:, :kc], out["coeff"], rtol=1e-5, atol=1e-6 * sc)
    assert pred.shape == (2, full["exc_theta"].shape[1], full["rwg_mask"].shape[1])


# ---------------------------------------------------------------------------------------------- training
def _loss(out, tb):
    loss = 0.0
    for p in ("a", "q"):
        if f"coeff_{p}" in out:
            tgt = torch.complex(tb[f"{p}_coef_re"], tb[f"{p}_coef_im"])
            loss = loss + (out[f"coeff_{p}"] - tgt).abs().square().sum() / tgt.abs().square().sum()
    return loss


def test_gradients_reach_every_branch(fine):
    tb = _train_batch(fine, n_query=30)
    torch.manual_seed(6)
    m = AbuptOperator(**TINY).train()
    _randomise(m)
    _loss(m(tb), tb).backward()
    names = [n for n, _ in m.named_parameters()]
    missing = [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
    assert not missing, missing                                     # no unused parameters
    for prefix in ("geo_encoder.message.", "geo_encoder.proj.", "geo_blocks.0.qkv.", "token_encoder.",
                   "blocks.0.q.", "blocks.0.kv_proj.", "blocks.0.film.", "blocks.1.qkv.", "blocks.2.mlp.",
                   "freq.", "exc_cond.", "exc_film.", "head.", "head_out."):
        assert any(n.startswith(prefix) for n in names), prefix
    # without queries (paper default (i)) every parameter still gets a gradient
    m.zero_grad()
    tb0 = _train_batch(fine)
    _loss(m(tb0), tb0).backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.parameters())


def test_grad_checkpoint_is_exact(fine):
    tb = _train_batch(fine, n_query=30, seed=7)
    torch.manual_seed(7)
    a = AbuptOperator(**TINY).train()
    _randomise(a)
    b = AbuptOperator(**dict(TINY, grad_checkpoint=True)).train()
    b.load_state_dict(a.state_dict())
    la, lb = _loss(a(tb), tb), _loss(b(tb), tb)
    la.backward()
    lb.backward()
    torch.testing.assert_close(lb, la, rtol=1e-6, atol=0)
    for (n, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        torch.testing.assert_close(pb.grad, pa.grad, rtol=1e-5, atol=1e-8, msg=n)
    # full mode (ff_every step) with checkpointing: same far field
    with torch.no_grad():
        fa, fb = a(tb, mode="full")["F"], b(tb, mode="full")["F"]
    torch.testing.assert_close(fb, fa, rtol=1e-5, atol=1e-6 * float(fa.abs().max()))


def test_bf16_autocast(fine, full):
    tb = _train_batch(fine, n_query=20)
    torch.manual_seed(8)
    m = AbuptOperator(**TINY).train()
    _randomise(m)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(tb)
        loss = _loss(out, tb)
    loss.backward()
    assert out["coeff_a"].dtype == torch.complex64 and torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    m.eval()
    with torch.no_grad():
        ref = m(full)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            o = m(full)
    assert o["F"].dtype == torch.complex64 and torch.isfinite(o["sigma"]).all()
    err = float((o["coeff"] - ref["coeff"]).abs().max() / ref["coeff"].abs().max())
    assert err < 0.1, err                                           # bf16 trunk, fp32 positions / phases / far field


def test_eval_chunk_budget_is_exact_and_training_keeps_the_default(full, monkeypatch):
    """model.eval_elements only changes the chunking of the no-grad decode (validation / inference): same far field
    and coefficients for a tiny and a large budget; with gradients the default budget is used."""
    import rka_surrogate.model as mm
    torch.manual_seed(3)
    m = AbuptOperator(**dict(TINY, eval_elements=1 << 16)).eval()
    _randomise(m)
    with torch.no_grad():
        a = m(full, mode="full")
        m.cfg["eval_elements"] = 1 << 26
        b = m(full, mode="full")
    torch.testing.assert_close(b["F"], a["F"], rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(b["coeff"], a["coeff"], rtol=1e-4, atol=1e-6)
    assert m._elements() == mm.DEFAULT_ELEMENTS                     # grad enabled (training)
    with torch.no_grad():
        assert m._elements() == 1 << 26


def test_decode_elements_auto(monkeypatch):
    import rka_surrogate.model as mm
    assert mm.decode_elements("auto", "cpu") == mm.DEFAULT_ELEMENTS
    assert mm.decode_elements(12345678, "cpu") == 12345678

    class Props:
        total_memory = 0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: Props)
    for gb, want in ((80, 1 << 27), (40, 1 << 27), (24, 1 << 26), (16, 1 << 26), (4, mm.DEFAULT_ELEMENTS)):
        Props.total_memory = gb * 10 ** 9
        assert mm.decode_elements("auto", "cuda") == want, gb


def test_the_other_architecture_does_not_load_this_module():
    """model.arch=rcs runs without abupt.py; the keys it skips are the ones only abupt has."""
    import subprocess
    import sys
    from rka_surrogate import model
    assert set(model._ABUPT_ONLY) == set(DEFAULT_ABUPT) - set(DEFAULT_MODEL)
    code = ("import sys; from rka_surrogate import data, train; from rka_surrogate.model import build_model; "
            "build_model(dict(arch='rcs', dim=32, n_heads=2, n_blocks=1, backbone='anchor', decoder='query', head='linear', "
            "po_residual=False, mlp_ratio=4)); assert 'rka_surrogate.abupt' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
