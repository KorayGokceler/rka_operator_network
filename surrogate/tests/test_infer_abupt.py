"""Inference consumers of model.arch=abupt (AbuptOperator, docs/arsiv/SURROGATE_RESEARCH.md 4f).

At inference (paper AB-UPT §3.2, App. A.4, C.5.3): a seeded uniform anchor subset per (design, frequency) (the
eval-mode dataset's draw), all N RWGs decoded as queries in the model's "full" mode, optionally averaged over several
anchor draws (complex far field / coefficients averaged, σ from the averaged far field).

Most tests use `FakeAbupt`, a tiny stand-in with the AbuptOperator API (encode / decode_queries / forward(mode=...) /
predict_coefficients) that depends on the anchors and the geometry inputs, so they run without the model package; the
tests of the real AbuptOperator skip while it is not importable.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from rka_surrogate import export_guess as eg
from rka_surrogate import inference as inf
from rka_surrogate.features import N_FEATURES
from rka_surrogate.rwg import build_rwg_topology
from rka_surrogate.tools.meshgen import icosphere

DATA = {"token_budget": 48, "token_method": "auto", "interp_k": 4, "knn": 8, "sharp_deg": 30.0, "anchors": None,
        "fine_features": False, "n_anchor": 40, "geo_points": 120, "geo_supernodes": 30, "geo_radius": "auto",
        "geo_max_degree": 6, "eval_seed": 0}


class FakeAbupt(nn.Module):
    """AbuptOperator API stand-in: the context is a function of the anchor features and of the supernode-pooled
    geometry points; every query RWG is decoded from its own features + the context (in chunks); per excitation the
    coefficient is a complex function of the latent, the excitation and the frequency; F is linear in the
    coefficients (as the exact far field is)."""

    def __init__(self, dim: int = 8, query_chunk: int = 7, **_):
        super().__init__()
        self.cfg = {"arch": "abupt", "query_chunk": query_chunk, "dim": dim}
        torch.manual_seed(0)
        self.inp = nn.Linear(N_FEATURES, dim)
        self.geo = nn.Linear(3, dim)
        self.out = nn.Linear(dim, 2)
        self.calls = {"encode": 0, "decode": 0}

    @staticmethod
    def _gather(x, idx):
        return torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[-1]))

    def encode(self, batch):
        self.calls["encode"] += 1
        feat = batch["rwg_feat"].float()
        fa = self._gather(feat, batch["a_idx"])
        am = batch["a_mask"].float()[..., None]
        ctx_a = (torch.tanh(self.inp(fa)) * am).sum(1) / am.sum(1).clamp(min=1)
        xg = self._gather(feat[..., :3], batch["geo_idx"])                            # (B,G,3)
        B, S, K = batch["sn_nbr"].shape
        nb = self._gather(xg, batch["sn_nbr"].reshape(B, S * K)).reshape(B, S, K, 3)
        nm = batch["sn_nbr_mask"].float()[..., None]
        pooled = (nb * nm).sum(2) / nm.sum(2).clamp(min=1)                            # (B,S,3)
        sm = batch["sn_mask"].float()[..., None]
        ctx_g = (torch.tanh(self.geo(pooled)) * sm).sum(1) / sm.sum(1).clamp(min=1)
        kL = (batch["freq_hz"].float() / 1e9)[:, None]
        return {"ctx": ctx_a + ctx_g + 0.1 * kL}

    def decode_queries(self, batch, ctx, idx=None):
        self.calls["decode"] += 1
        feat = batch["rwg_feat"].float()
        if idx is None:
            mask = batch["rwg_mask"]
        else:
            feat, mask = self._gather(feat, idx), torch.ones(idx.shape, dtype=torch.bool, device=idx.device)
        step = int(self.cfg["query_chunk"])
        us = [torch.tanh(self.inp(feat[:, a:a + step]) + ctx["ctx"][:, None]) for a in range(0, feat.shape[1], step)]
        return {"u": torch.cat(us, 1), "x": feat[..., :3], "n": feat[..., 13:16], "mask": mask}

    def _coef(self, batch, q):
        o = self.out(q["u"])                                                          # (B,N,2)
        c = torch.complex(o[..., 0], o[..., 1])[:, None]                              # (B,1,N)
        th = torch.deg2rad(batch["exc_theta"].float())[..., None]
        ph = torch.deg2rad(batch["exc_phi"].float())[..., None]
        pol = batch["exc_pol"].float()[..., None]
        x = q["x"][:, None]
        kf = (batch["freq_hz"].float() / 1e9)[:, None, None]
        phase = kf * (x[..., 0] * torch.cos(ph) + x[..., 1] * torch.sin(ph)) * torch.sin(th)
        amp = 1.0 + 0.5 * torch.cos(ph) + 0.3 * pol
        return c * amp * torch.exp(-1j * phase) * q["mask"][:, None]

    def forward(self, batch, mode="auto", return_coefficients=True):
        assert mode in ("full", "auto")
        q = self.decode_queries(batch, self.encode(batch))
        c = self._coef(batch, q)                                                       # (B,E,N)
        z = q["x"][..., 2][:, None]
        F = torch.stack([c.sum(-1), (c * z).sum(-1)], -1) / q["mask"].sum(-1)[:, None, None]
        sigma = 4.0 * math.pi * (F.real ** 2 + F.imag ** 2)
        out = {"F": F, "sigma": sigma, "sigma_norm": sigma}
        if return_coefficients and "coef_re" in batch:
            out["coeff"] = c[:, :batch["coef_re"].shape[1]]
        return out

    @torch.no_grad()
    def predict_coefficients(self, batch, chunk_exc=8):
        return self._coef(batch, self.decode_queries(batch, self.encode(batch))).to(torch.complex64).cpu()


def _mesh():
    v, t = icosphere(0.1, 2)
    return v, t.astype(np.int32), build_rwg_topology(t)


def _batch(theta=(90.0, 90.0, 60.0), phi=(0.0, 40.0, 90.0), pol=(0, 1, 0), design_id="d000001"):
    v, t, rwg = _mesh()
    return eg._batch_for({"arch": "abupt"}, DATA, v, t, rwg, 1.2e9, list(theta), list(phi), list(pol), design_id, 1)


def _feat(n=300, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.uniform(-1, 1, (n, N_FEATURES)).astype(np.float32)
    f[:, -1] = 0.05
    return f


# ------------------------------------------------------------------------------------------- config / sampling
def test_is_abupt_and_data_cfg():
    assert inf.is_abupt({"arch": "abupt"}) and not inf.is_abupt({}) and not inf.is_abupt(None)
    assert inf.needs_fine_features({"arch": "abupt"})
    cfg = {"data": dict(DATA, query=True, n_query=1024, anchors=256, fine_features=False), "model": {"arch": "abupt"}}
    d = inf.inference_data_cfg(cfg)
    assert d["abupt"] is True and d["fine_features"] is True and d["query"] is False and d["n_query"] == 0
    assert d["anchors"] is None and d["n_anchor"] == 40 and d["eval_seed"] == 0
    assert cfg["data"]["anchors"] == 256                                       # the run config is untouched
    d0 = inf.inference_data_cfg({"data": {}, "model": {"arch": "abupt"}})
    assert d0["n_anchor"] == 16384 and d0["geo_points"] == 65536 and d0["geo_supernodes"] == 16384
    assert "abupt" not in inf.inference_data_cfg({"data": {}, "model": {}})


@pytest.mark.parametrize("helpers", ["data", "fallback"])
def test_item_keys_contract(helpers, monkeypatch):
    if helpers == "fallback":
        monkeypatch.setattr(inf, "_data_helpers", lambda: (None, None))
    elif inf._data_helpers()[0] is None:
        pytest.skip("data.abupt_eval_rngs / abupt_sample not in this tree yet (data package)")
    f = _feat()
    k = inf.abupt_item_keys(f, DATA, "d000003", 2, 0)
    A, G, S, K = 40, 120, 30, 6
    assert k["a_idx"].shape == (A,) and k["geo_idx"].shape == (G,) and k["sn_idx"].shape == (S,)
    assert k["sn_nbr"].shape == (S, K) and k["sn_nbr_mask"].shape == (S, K)
    assert k["a_mask"].all() and k["geo_mask"].all() and k["sn_mask"].all()
    for key, hi in (("a_idx", 300), ("geo_idx", 300), ("sn_idx", G)):
        a = k[key]
        assert a.dtype == np.int64 and np.all(np.diff(a) > 0) and a.min() >= 0 and a.max() < hi    # uniform, no repeats
    assert np.all(k["sn_nbr"][:, 0] == k["sn_idx"]) and k["sn_nbr_mask"][:, 0].all()            # itself first
    x = f[k["geo_idx"], :3].astype(np.float64)
    r = 2.5 * np.sqrt(np.square(f[:, -1].astype(np.float64)).sum() / G)
    d = np.linalg.norm(x[k["sn_nbr"]] - x[k["sn_idx"]][:, None], axis=-1)
    assert np.all(d[k["sn_nbr_mask"]] <= r * (1 + 1e-6))
    assert np.all(np.diff(np.where(k["sn_nbr_mask"], d, 1e9), axis=1)[:, :1] >= -1e-12)        # nearest first
    # deterministic per (eval_seed, design, frequency); other draws / designs / frequencies differ
    again = inf.abupt_item_keys(f, DATA, "d000003", 2, 0)
    assert all(np.array_equal(k[x_], again[x_]) for x_ in k)
    for other in (inf.abupt_item_keys(f, DATA, "d000003", 2, 1), inf.abupt_item_keys(f, DATA, "d000004", 2, 0),
                  inf.abupt_item_keys(f, DATA, "d000003", 1, 0)):
        assert not np.array_equal(k["a_idx"], other["a_idx"])
    # draw j == the eval-mode draw of data.eval_seed + j
    assert np.array_equal(inf.abupt_item_keys(f, dict(DATA, eval_seed=1), "d000003", 2, 0)["a_idx"],
                          inf.abupt_item_keys(f, DATA, "d000003", 2, 1)["a_idx"])


def test_item_keys_use_the_data_helpers():
    rngs, sample = inf._data_helpers()
    if rngs is None:
        pytest.skip("data.abupt_eval_rngs / abupt_sample not in this tree yet (data package)")
    f = _feat()
    ra, rg = rngs(5, "dX", 3)
    ref = sample(f, ra, rg, n_anchor=40, n_query=0, geo_points=120, geo_supernodes=30, geo_radius="auto",
                 geo_max_degree=6)
    k = inf.abupt_item_keys(f, dict(DATA, eval_seed=4), "dX", 3, draw=1)
    for key in ("a_idx", "geo_idx", "sn_idx", "sn_nbr", "sn_nbr_mask"):
        assert np.array_equal(k[key], ref[key])


def test_small_mesh_all_anchors(monkeypatch):
    f = _feat(25)
    for helpers in (inf._data_helpers(), (None, None)):
        monkeypatch.setattr(inf, "_data_helpers", lambda h=helpers: h)
        k = inf.abupt_item_keys(f, DATA, "d", 0, 0)
        assert np.array_equal(k["a_idx"], np.arange(25)) and k["geo_idx"].size == 25 and k["sn_idx"].size == 25


def test_attach_pads_items():
    b1, b2 = _batch(), _batch()
    feat = torch.cat([b1["rwg_feat"], torch.zeros_like(b1["rwg_feat"])], 0)
    mask = torch.cat([b1["rwg_mask"], b1["rwg_mask"]], 0).clone()
    mask[1, 30:] = False                                            # a smaller second item (30 RWGs)
    b = inf.attach_abupt_keys({"rwg_feat": feat, "rwg_mask": mask, "design": torch.tensor([0, 1]),
                               "freq_idx": torch.tensor([0, 0])}, DATA)
    assert b["a_idx"].shape == (2, 40) and b["a_mask"][0].all() and b["a_mask"][1].sum() == 30
    assert int(b["a_idx"][1][b["a_mask"][1]].max()) < 30 and b["sn_nbr"].shape[0] == 2
    assert b2["a_idx"].dtype == torch.int64


# ------------------------------------------------------------------------------------------- batches / averaging
def test_export_batch_carries_seeded_abupt_keys():
    b = _batch()
    assert not any(k in b for k in inf.QUERY_KEYS)
    for k in inf.ABUPT_KEYS:
        assert k in b and b[k].shape[0] == 1
    n = int(b["rwg_mask"].sum())
    assert b["rwg_feat"].shape[:2] == (1, n) and torch.isfinite(b["rwg_feat"]).all()
    k = inf.abupt_item_keys(b["rwg_feat"][0].numpy(), DATA, "d000001", 1, 0)
    assert np.array_equal(b["a_idx"][0].numpy(), k["a_idx"])                       # seeded by the design id
    assert torch.equal(_batch()["sn_nbr"], b["sn_nbr"])


@torch.no_grad()
def test_full_forward_and_anchor_draw_average():
    m = FakeAbupt().eval()
    b = _batch()
    ids = ["d000001"]
    one = inf.forward_far_field(m, b, DATA, 1, ids)
    np.testing.assert_allclose(one["F"].numpy(), m(b, mode="full")["F"].numpy(), rtol=1e-6)
    assert "sigma_draws" not in one
    avg = inf.forward_far_field(m, b, DATA, 3, ids)
    Fs = [m(bj, mode="full")["F"] for bj in inf.abupt_draw_batches(b, DATA, 3, ids)]
    assert not torch.allclose(Fs[0], Fs[1])                                         # the draws differ
    F = torch.stack(Fs).mean(0)
    np.testing.assert_allclose(avg["F"].numpy(), F.numpy(), rtol=1e-6)
    np.testing.assert_allclose(avg["sigma"].numpy(), (4 * math.pi * F.abs() ** 2).numpy(), rtol=1e-5)
    assert avg["sigma_draws"].shape == (3,) + tuple(F.shape)
    # draw 0 = the batch's own (eval-mode) anchors
    np.testing.assert_allclose(Fs[0].numpy(), one["F"].numpy(), rtol=1e-6)


def test_coefficients_average_and_export(tmp_path):
    import h5py
    m = FakeAbupt().eval()
    v, t, rwg = _mesh()
    th, ph, pol = [90.0, 90.0], [0.0, 30.0], [0, 1]
    c1 = eg.export_guess(m, DATA, v, t, rwg, 1.2e9, th, ph, pol, np.array([4, 7]), str(tmp_path / "g.h5"),
                         design_id="d000001", freq_idx=1)
    b = _batch(theta=th, phi=ph, pol=pol)
    np.testing.assert_allclose(c1, m.predict_coefficients(b)[0].numpy(), rtol=1e-5)
    c3 = eg.export_guess(m, DATA, v, t, rwg, 1.2e9, th, ph, pol, np.array([4, 7]), str(tmp_path / "g3.h5"),
                         anchor_draws=3, design_id="d000001", freq_idx=1)
    ref = sum(m.predict_coefficients(bj)[0] for bj in inf.abupt_draw_batches(b, DATA, 3, ["d000001"])) / 3
    np.testing.assert_allclose(c3, ref.numpy(), rtol=1e-5, atol=1e-7)
    with h5py.File(tmp_path / "g3.h5") as f:
        assert list(f["excitation_index"][()]) == [4, 7] and f["coeff_re"].shape == (2, rwg["tri_plus"].size)


@torch.no_grad()
def test_chunk_invariance_of_fake():
    """The stand-in honours the contract the demo relies on: decoding all RWGs is chunk-size invariant."""
    b = _batch()
    m = FakeAbupt(query_chunk=5)
    ref = FakeAbupt(query_chunk=10 ** 6)(b, mode="full")["F"]
    np.testing.assert_allclose(m(b, mode="full")["F"].detach().numpy(), ref.detach().numpy(), rtol=1e-5, atol=1e-8)


def test_gpu_profile_abupt_train_batch():
    from rka_surrogate.gpu_cost import synthetic_batch
    from rka_surrogate.tools.gpu_profile import abupt_train_batch
    batch, _ = synthetic_batch(300, 64, 6, B=2, Kc=2, fine_features=True)
    n = int(batch["rwg_mask"][0].sum())
    cfg = dict(n_anchor=64, geo_points=200, geo_supernodes=50)
    b = abupt_train_batch(batch, cfg, n_query=32)
    assert "coef_re" not in b and b["a_coef_re"].shape == (2, 2, 64) and b["q_coef_re"].shape == (2, 2, 32)
    for i in range(2):
        a, q = set(b["a_idx"][i].tolist()), set(b["q_idx"][i].tolist())
        assert not a & q and max(a | q) < n
        np.testing.assert_array_equal(b["a_coef_im"][i].numpy(), batch["coef_im"][i][:, b["a_idx"][i]].numpy())
    assert "q_idx" not in abupt_train_batch(batch, cfg, n_query=0)


# ------------------------------------------------------------------------------------------- real AbuptOperator
def _real_model():
    try:
        from rka_surrogate.abupt import AbuptOperator  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"AbuptOperator not in this tree yet (model package): {exc}")
    torch.manual_seed(0)
    m = inf.build_model({"arch": "abupt", "dim": 16, "n_heads": 2, "n_blocks": 2, "cond_dim": 8, "head_dim": 16,
                         "head_layers": 1, "query_chunk": 37})
    for p in m.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.05)
    return m.eval()


def test_real_model_inference_paths(tmp_path):
    m = _real_model()
    assert inf.is_abupt_model(m)
    b = _batch()
    o = inf.model_forward(m, b, return_coefficients=False)
    assert o["sigma"].shape == (1, 3, 2) and torch.isfinite(o["sigma"]).all()
    avg = inf.forward_far_field(m, b, DATA, 2)
    assert torch.isfinite(avg["sigma"]).all() and avg["sigma_draws"].shape[0] == 2
    c = inf.predict_coefficients(m, b, DATA, 2)
    assert c.shape == (1, 3, int(b["rwg_mask"].sum())) and torch.isfinite(c.real).all()
    v, t, rwg = _mesh()
    eg.export_guess(m, DATA, v, t, rwg, 1.2e9, [90.0], [0.0], [0], np.array([0]), str(tmp_path / "g.h5"))
