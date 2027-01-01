"""model.head=linear with model.decoder=query: every RWG reads the wave state of the tokens with its own trunk state."""
from __future__ import annotations

import pytest
import torch

from rka_surrogate.constants import ETA0
from rka_surrogate.linear_head import LinearHead, incident_state
from rka_surrogate.losses import compute_loss
from rka_surrogate.model import RcsOperator
from rka_surrogate.physics import incident_vectors, po_envelope
from rka_surrogate.rwg import RWG_KEYS, rwg_quadrature
from test_model import _batch
from test_model_query import _with_queries

CFG = dict(dim=32, n_blocks=2, n_heads=4, rff_dim=16, exc_chunk=7, backbone="anchor", n_anchors=20, decoder="query",
           head="linear", lin_dim=16, lin_blocks=3, lin_heads=4, lin_rank=8, po_residual=False)


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    m = RcsOperator(**dict(CFG, **kw))
    torch.nn.init.normal_(m.lin_head.out.weight, std=0.1)
    return m


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


@pytest.fixture(scope="module")
def fine(tiny_shard):
    return _batch(tiny_shard, 60, mode="train", n=2, fine_features=True)[1]


def _dbl(b):
    return {k: v.double() if torch.is_tensor(v) and v.dtype == torch.float32 else v for k, v in b.items()}


def _quad(b):
    return rwg_quadrature(b["verts"], b["tris"].long(), {k: b[f"rwg_{k}"].long() for k in RWG_KEYS}, b["rwg_mask"], 6,
                          dtype=b["tok_x"].dtype)


def test_a_query_with_the_neighbours_of_a_token_returns_the_token_current():
    """Same weights on both paths: a query at a token with the token's state and its graph neighbours is that token."""
    torch.manual_seed(0)
    B, T, E, D, K = 2, 30, 3, 16, 5
    head = LinearHead(D, 8, 3, 2, 4, base=True).double()
    torch.nn.init.normal_(head.out.weight, std=0.1)
    h, n = torch.randn(B, T, D).double(), torch.nn.functional.normalize(torch.randn(B, T, 3).double(), dim=-1)
    xk, sp = 5.0 * torch.randn(B, T, 3).double(), torch.tensor([1.0, 1.3]).double()
    nbr = torch.stack([torch.stack([torch.randperm(T - 1)[:K] for _ in range(T)]) for _ in range(B)])
    nbr = nbr + (nbr >= torch.arange(T)[None, :, None])                         # never the token itself
    off = torch.arange(B)[:, None, None] * T
    dst = (torch.arange(T)[None, :, None] + off).expand(B, T, K)
    edges = torch.stack([(nbr + off).flatten(), dst.flatten()])
    th, ph = torch.rand(2, B, E).double() * 3
    kh, e = incident_vectors(th, ph, torch.randint(0, 2, (B, E)))
    u = incident_state(n, kh, e, -torch.einsum("btx,bex->bte", xk, kh))
    mask = torch.ones(B, T, dtype=torch.bool)
    J, src = head(u, h, n, xk, sp, edges, torch.rand(B, T).double(), mask)
    pick = torch.randperm(T)[:11]
    q = head.query(u[:, pick], h[:, pick], n[:, pick], xk[:, pick], mask[:, pick], n, xk, sp, nbr[:, pick], src)
    assert _rel(q, J[:, pick]) < 1e-12


def test_query_currents_superpose_over_angles(fine):
    """One field made of ALL plane waves with complex weights = the same combination of the single currents, at every
    RWG: checked through the query head itself, with the incident states added up."""
    b = _dbl(fine)
    m = _model().double().eval()
    khat, e = incident_vectors(torch.deg2rad(b["exc_theta"]), torch.deg2rad(b["exc_phi"]), b["exc_pol"])
    with torch.no_grad():
        h, st = m.encode(b, keep_states=True)
        q = m.decode_queries(b, st)
        kL = m.wavenumber(b) * b["L"]
        s = kL[:, None, None]
        c = torch.complex(*torch.randn(2, khat.shape[1], dtype=torch.float64))[None, None, :, None]
        ut = incident_state(b["tok_n"], khat, e, -s * torch.einsum("btx,bex->bte", b["tok_x"], khat))
        uq = incident_state(q["n"], khat, e, -s * torch.einsum("btx,bex->bte", q["x"], khat))

        def cur(u_tok, u_q):
            src = m.linear_map(h, b, u_tok, sources=True)[1]
            return m.lin_head.query(u_q, q["u"], q["n"], q["x"] * s, q["mask"], b["tok_n"], b["tok_x"] * s,
                                    kL * b["tok_spacing"], q["nbr"], src)
        one = cur(ut, uq)
        mix = cur((ut * c).sum(2, keepdim=True), (uq * c).sum(2, keepdim=True))
        assert float(one.abs().max()) > 1e-3
        assert _rel(mix, (one * c).sum(2, keepdim=True)) < 1e-10
        # the coefficients of the model are nu . J with the phase of the design centre
        quad = _quad(b)
        got = m._query_coeff_all(q, quad, m.wavenumber(b), khat, e, b["exc_pol"], None)
        c0 = -m.wavenumber(b)[:, None] * torch.einsum("bx,bex->be", b["center"], khat)
        want = torch.einsum("bqex,bqx->beq", one, quad.nu.to(one.dtype)) / ETA0 * torch.exp(1j * c0)[:, :, None]
        assert _rel(got, want * b["rwg_mask"][:, None]) < 1e-10


@pytest.mark.parametrize("po", [False, True])
def test_training_queries_are_the_full_decoding(fine, po):
    """A random query subset gives exactly the values of the decoding of all RWGs, whatever the chunk sizes."""
    m = _model(po_residual=po).eval()
    qb = _with_queries(fine)
    full = {k: v for k, v in fine.items()}
    with torch.no_grad():
        want = m(full)
        got = m(qb)["coeff_q"]
        ref = want["coeff"].gather(2, qb["q_idx"][:, None].expand(-1, got.shape[1], -1))
        assert _rel(got, ref) < 2e-5
        a = m.predict_coefficients(full)
        assert _rel(a[:, :ref.shape[1]], want["coeff"]) < 2e-5
        m.cfg.update(query_chunk=17, exc_chunk=3, fine_chunk=23)
        small = m(full)
    assert _rel(small["F"], want["F"]) < 2e-5 and _rel(small["coeff"], want["coeff"]) < 2e-5


def test_untrained_currents_at_every_rwg(fine):
    """po_residual: PO on the mesh; fully linear: n x H on the mesh. No interpolation in either."""
    khat, e = (t.float() for t in incident_vectors(torch.deg2rad(fine["exc_theta"]), torch.deg2rad(fine["exc_phi"]), fine["exc_pol"]))
    quad, k = _quad(fine), RcsOperator.wavenumber(fine)
    feat = fine["rwg_feat"]
    for po in (True, False):
        m = RcsOperator(**dict(CFG, po_residual=po)).eval()
        with torch.no_grad():
            got = m.predict_coefficients(fine)
            _, st = m.encode(fine, keep_states=True)
            n = m._query_points(feat, m._mean_support(fine))[1][:, None]
            J = po_envelope(n, khat[:, :, None], e[:, :, None]) if po else \
                torch.cross(*torch.broadcast_tensors(n, torch.cross(khat, e, dim=-1)[:, :, None]), dim=-1) / ETA0
            a = -k[:, None, None] * torch.einsum("bcx,bex->bec", quad.mid.double(), khat.double())
            want = (J * quad.nu[:, None]).sum(-1) * torch.exp(1j * a) * fine["rwg_mask"][:, None]
        assert _rel(got, want) < 2e-4


def test_training_step_reaches_every_parameter(fine):
    qb = _with_queries(fine)
    grads = []
    for ckpt in (False, True):
        m = _model(grad_checkpoint=ckpt)
        m.train()
        out = m(qb)
        assert out["coeff_q"].shape[-1] == qb["q_idx"].shape[1]
        compute_loss(out, qb, dict(coef=3.0))["total"].backward()
        gn = {n: p.grad for n, p in m.named_parameters()}
        assert all(g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0
                   for n, g in gn.items() if n.startswith("lin_head"))
        grads.append(torch.cat([v.flatten() for v in gn.values() if v is not None]))
    torch.testing.assert_close(grads[1], grads[0], rtol=1e-3, atol=1e-4)


def test_query_loss_alone_trains_the_token_side(fine):
    """The current loss at the random queries reaches the wave state of the tokens (collected waves, neighbours)."""
    qb = _with_queries(fine)
    m = _model()
    m.train()
    m(qb)["coeff_q"].abs().sum().backward()
    b0 = m.lin_head.blocks[0]
    for p in (b0.psi.weight, b0.phi.weight, b0.edge[0].weight, m.lin_head.lift.weight, m.lin_head.out.weight):
        assert float(p.grad.abs().sum()) > 0


def test_training_without_a_far_field_loss_never_reads_the_whole_surface(tiny_shard):
    """Loss weights sigma = F = sector = rank = 0: items hold the token and query RWGs only, and the currents, the loss and
    the gradients are those of the whole-mesh batch."""
    from rka_surrogate.config import resolve_derived
    from rka_surrogate.data import RcsDataset, collate
    loss = dict(sigma=0.0, F=0.0, sector=0.0, rank=0.0, coef=3.0, coef_tok=1.0)
    cfg = dict(model=dict(CFG), loss=loss, data=dict(token_budget=60, n_exc_per_item=4, max_coef_exc=4, n_query=40))
    assert resolve_derived(cfg)["data"]["compact"] is True
    assert resolve_derived(dict(cfg, loss=dict(loss, sigma=1.0), data=dict(cfg["data"])))["data"]["compact"] is False
    b = []
    for compact in (False, True):
        ds = RcsDataset(tiny_shard, dict(cfg["data"], compact=compact), splits=["train"], mode="train", seed=3)
        b.append(collate([ds[0], ds[1]]))
    full, small = b
    assert small["rwg_mask"].sum(1).max() <= 100 < full["rwg_mask"].sum(1).min()
    m = _model(exc_chunk=3)
    res = []
    for x in (full, small):
        m.zero_grad()
        out = m(x)
        t = compute_loss(out, x, loss)
        t["total"].backward()
        res.append((out, t["total"].item(), torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])))
    (o1, l1, g1), (o2, l2, g2) = res
    assert "F" in o1 and "F" not in o2
    assert _rel(o2["coeff_q"], o1["coeff_q"]) < 1e-5 and _rel(o2["coeff_tok"], o1["coeff_tok"]) < 1e-5
    assert abs(l1 - l2) < 1e-5 * abs(l1) and _rel(g2, g1) < 1e-4
