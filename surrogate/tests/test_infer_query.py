"""Inference consumers of the AB-UPT query decoder (model.decoder=query, docs/arsiv/SURROGATE_RESEARCH.md 4e).

At inference every RWG is a query: the batches carry the static features of ALL RWGs (rwg_feat, like decoder=xattn)
and never the training-query keys (q_idx, ...). The model tests that need RcsOperator(decoder="query") skip while the
model does not accept it yet.
"""
from __future__ import annotations

import json

import h5py
import numpy as np
import pytest
import torch

from rka_surrogate import export_guess as eg
from rka_surrogate.config import resolve_derived
from rka_surrogate.inference import (QUERY_KEYS, inference_data_cfg, load_model, needs_fine_features,
                                     strip_query_keys)
from rka_surrogate.rwg import build_rwg_topology
from rka_surrogate.tools.meshgen import icosphere

DATA = {"token_budget": 48, "token_method": "auto", "interp_k": 4, "knn": 8, "sharp_deg": 30.0, "anchors": None,
        "fine_features": False}
MODEL = {"dim": 16, "n_blocks": 1, "n_heads": 2, "rff_dim": 8, "head_dim": 16, "head_layers": 1, "cond_dim": 8,
         "backbone": "anchor", "n_anchors": 16, "exc_chunk": 8}


def _model(decoder: str):
    from rka_surrogate.model import RcsOperator
    torch.manual_seed(0)
    try:
        m = RcsOperator(**dict(MODEL, decoder=decoder))
    except ValueError as exc:                       # the query decoder is not in this model yet (parallel package)
        pytest.skip(f"RcsOperator(decoder={decoder!r}) not available: {exc}")
    for p in m.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.05)
    return m.eval()


def _mesh():
    v, t = icosphere(0.1, 2)
    return v, t.astype(np.int32), build_rwg_topology(t)


@pytest.mark.parametrize("dec,fine", [(None, False), ("interp", False), ("xattn", True), ("query", True)])
def test_needs_fine_features(dec, fine):
    mc = {} if dec is None else {"decoder": dec}
    assert needs_fine_features(mc) is fine
    d = inference_data_cfg({"data": dict(DATA, query=True, n_query=4096), "model": mc})
    assert d["fine_features"] is fine and d["query"] is False and d["n_query"] == 0
    assert d["token_budget"] == 48
    assert needs_fine_features(None) is False


def test_inference_data_cfg_does_not_touch_the_run_config():
    cfg = {"data": dict(DATA, n_query=1024, query=True), "model": {"decoder": "query"}}
    inference_data_cfg(cfg)
    assert cfg["data"]["fine_features"] is False and cfg["data"]["n_query"] == 1024


def test_strip_query_keys():
    b = {k: torch.zeros(1) for k in QUERY_KEYS + ("rwg_feat", "tok_rwg", "coef_re")}
    s = strip_query_keys(b)
    assert set(s) == {"rwg_feat", "tok_rwg", "coef_re"}
    assert "q_idx" in b          # not in place


@pytest.mark.parametrize("dec", ["interp", "query"])
def test_export_batch_all_rwgs(dec):
    """export_guess's batch: rwg_feat of all N RWGs for decoder=query (even with a stored fine_features=false), no q_*."""
    v, t, rwg = _mesh()
    n = rwg["tri_plus"].size
    b = eg._batch_for({"decoder": dec}, dict(DATA, query=True, n_query=64), v, t, rwg, 1e9,
                      [90.0, 90.0], [0.0, 30.0], [0, 1])
    assert not any(k in b for k in QUERY_KEYS)
    if dec == "query":
        assert b["rwg_feat"].shape[:2] == (1, n) and torch.isfinite(b["rwg_feat"]).all()
    else:
        assert "rwg_feat" not in b
    if "tok_rwg" in b:           # data package: token RWG ids (B,T) int64
        assert b["tok_rwg"].dtype == torch.int64 and b["tok_rwg"].shape == b["tok_mask"].shape
        assert int(b["tok_rwg"].max()) < n


def _write_run(run, decoder: str):
    m = _model(decoder)
    cfg = {"data": dict(DATA), "model": dict(MODEL, decoder=decoder)}
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(cfg))
    torch.save({"hyper_parameters": {"cfg": cfg}, "state_dict": {f"model.{k}": p for k, p in m.state_dict().items()}},
               run / "best-epoch=0-val_loss=1.0000.ckpt")
    return m


@pytest.mark.parametrize("dec", ["xattn", "query"])
def test_load_model_and_export_guess(tmp_path, dec):
    """A decoder=query (and xattn) checkpoint loads (fine features on in the returned config) and export_guess writes
    finite coefficients of all N RWGs for all excitations (full query decoding, same as predict_coefficients)."""
    ref = _write_run(tmp_path / "run", dec)
    model, cfg = load_model(str(tmp_path / "run"))
    assert cfg["model"]["decoder"] == dec and cfg["data"]["fine_features"] is True
    assert not model.training
    for (k, a), (k2, b) in zip(sorted(model.state_dict().items()), sorted(ref.state_dict().items())):
        assert k == k2 and torch.equal(a, b)
    v, t, rwg = _mesh()
    n = rwg["tri_plus"].size
    th, ph, pol = np.array([90.0, 90.0, 60.0]), np.array([0.0, 45.0, 90.0]), np.array([0, 1, 0])
    out = tmp_path / "guess.h5"
    coeff = eg.export_guess(model, inference_data_cfg(cfg), v, t, rwg, 1.2e9, th, ph, pol, np.arange(3), str(out))
    assert coeff.shape == (3, n) and np.all(np.isfinite(coeff)) and np.abs(coeff).max() > 0
    with h5py.File(out) as f:
        assert f["coeff_re"].shape == (3, n)
    # far field / σ of the full (all-RWG) decoding and its coefficients are finite as well
    b = eg._batch_for(cfg["model"], inference_data_cfg(cfg), v, t, rwg, 1.2e9, th, ph, pol)
    nk = b["exc_theta"].shape[1]
    b.update(coef_re=torch.zeros(1, 1, n), coef_im=torch.zeros(1, 1, n), coef_mask=torch.ones(1, 1, dtype=torch.bool))
    with torch.no_grad():
        o = model(b, return_coefficients=True)
    assert o["sigma"].shape[:2] == (1, nk) and torch.isfinite(o["sigma"]).all()
    assert o["coeff"].shape == (1, 1, n) and torch.isfinite(torch.view_as_real(o["coeff"])).all()
    np.testing.assert_allclose(o["coeff"][0, 0].numpy(), coeff[0], rtol=1e-3, atol=1e-6 * np.abs(coeff).max())


def test_resolve_derived_plus_helper_cover_old_configs():
    """A stored config of a query run without data.fine_features still yields full-RWG inference batches."""
    cfg = resolve_derived({"data": dict(DATA), "model": dict(MODEL, decoder="query")})
    assert inference_data_cfg(cfg)["fine_features"] is True


def test_gpu_profile_query_batch():
    """tools.gpu_profile: train-mode query batch (contract keys) from a full synthetic batch."""
    from rka_surrogate.gpu_cost import synthetic_batch
    from rka_surrogate.tools.gpu_profile import query_batch
    try:
        full, cache = synthetic_batch(500, 48, 4, 2, 2, 1e9, fine_features=True)
    except KeyError as exc:      # collate of the data package needs tok_rwg, which synthetic_batch may not ship yet
        pytest.skip(f"synthetic_batch incompatible with collate: {exc}")
    n = int(full["rwg_mask"][0].sum())
    q = query_batch(full, 64, seed=1)
    assert "rwg_feat" not in q and "coef_re" not in q and "coef_im" not in q
    assert q["q_idx"].shape == (2, 64) and q["q_idx"].dtype == torch.int64 and q["q_mask"].all()
    assert q["q_feat"].shape == (2, 64, full["rwg_feat"].shape[-1]) and q["q_coef_re"].shape == (2, 2, 64)
    for b in range(2):
        idx = q["q_idx"][b]
        assert idx.unique().numel() == 64 and int(idx.max()) < n
        assert torch.equal(q["q_feat"][b], full["rwg_feat"][b, idx])
        assert torch.equal(q["q_coef_im"][b], full["coef_im"][b][:, idx])
    q2 = query_batch(full, 10 ** 6)               # Q = min(n_query, N)
    assert q2["q_idx"].shape[1] == n
