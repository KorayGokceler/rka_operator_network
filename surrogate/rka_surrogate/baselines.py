"""Phase-2 baselines: (design parameters, f, phi, pol) -> sigma [dBsm] directly (GP and MLP).

They are deliberately small, share the dataset reader and return the same prediction dict as `Ensemble.predict`, so
`evaluate.py --baseline gp|mlp` reports the same metrics / cost accounting as the operator. Design parameters are
used ONLY here; the operator model works from geometry alone.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from .data import RcsDataset
from .metrics import dbsm

DB_CLIP = -100.0


def _design_matrix(ds: RcsDataset, rows):
    """rows: iterable of (design, freq_idx, exc_idx array). Returns X (n, P+5), design/freq/exc index arrays."""
    info = ds.info
    lo = info.param_lo if info.param_lo is not None else 0.0
    hi = info.param_hi if info.param_hi is not None else 1.0
    span = np.where(np.asarray(hi) > np.asarray(lo), np.asarray(hi) - np.asarray(lo), 1.0)
    f_lo, f_hi = info.freqs.min(), info.freqs.max()
    X, di, fi, ei = [], [], [], []
    for d, f, exc in rows:
        des = ds.designs[d]
        if des["params"] is None:
            raise ValueError("baselines need design parameters (/designs/<id> attr 'params')")
        p = (des["params"] - lo) / span
        fn = (np.log(des["freqs"][f]) - np.log(f_lo)) / max(np.log(f_hi) - np.log(f_lo), 1e-9) if f_hi > f_lo else 0.0
        ph = np.deg2rad(ds.exc_phi[exc])
        th = np.deg2rad(ds.exc_theta[exc])
        x = np.column_stack([np.tile(p, (len(exc), 1)), np.full(len(exc), fn), np.cos(ph), np.sin(ph), np.cos(th), ds.exc_pol[exc]])
        X.append(x)
        di.append(np.full(len(exc), d)), fi.append(np.full(len(exc), f)), ei.append(exc)
    return np.concatenate(X), np.concatenate(di), np.concatenate(fi), np.concatenate(ei)


class _Base:
    def _training_set(self, ds: RcsDataset):
        rows = [(d, f, np.flatnonzero(ds.designs[d]["mask"][f])) for d, f in ds.items]
        X, di, fi, ei = _design_matrix(ds, rows)
        Y = np.stack([ds.designs[d]["sigma"][f][e] for d, f, e in zip(di, fi, ei)])
        return X, np.maximum(dbsm(Y), DB_CLIP)

    def predict(self, ds: RcsDataset, batch_size: int = 1, **_) -> dict:
        E = ds.exc_theta.size
        rows = [(d, f, np.arange(E)) for d, f in ds.items]
        X, *_ = _design_matrix(ds, rows)
        t0 = time.perf_counter()
        db = self._predict_db(X).reshape(len(ds.items), E, 2)
        sec = time.perf_counter() - t0
        n = len(ds.items)
        return dict(sigma=10.0 ** (db / 10.0), F=np.zeros((n, E, 2), complex), unc_db=np.zeros((n, E)),
                    theta=np.tile(ds.exc_theta.astype(np.float32), (n, 1)), phi=np.tile(ds.exc_phi.astype(np.float32), (n, 1)),
                    pol=np.tile(ds.exc_pol, (n, 1)), mask=np.stack([ds.designs[d]["mask"][f] for d, f in ds.items]),
                    freq_idx=np.array([f for _, f in ds.items]), design=np.array([d for d, _ in ds.items]), seconds=sec)


class GPBaseline(_Base):
    """Exact GP, ARD RBF + noise, hyper-parameters by marginal likelihood (Adam), <= max_points random training points."""

    def __init__(self, max_points: int = 1500, steps: int = 80, seed: int = 0):
        self.max_points, self.steps, self.seed = max_points, steps, seed

    @staticmethod
    def _k(a, b, ls, var):
        d = ((a[:, None, :] - b[None, :, :]) / ls) ** 2
        return var * torch.exp(-0.5 * d.sum(-1))

    def fit(self, ds: RcsDataset):
        X, Y = self._training_set(ds)
        rng = np.random.default_rng(self.seed)
        if len(X) > self.max_points:
            sel = rng.choice(len(X), self.max_points, replace=False)
            X, Y = X[sel], Y[sel]
        self.mu, self.sd = Y.mean(0), Y.std(0) + 1e-6
        Xt = torch.tensor(X, dtype=torch.float64)
        Yt = torch.tensor((Y - self.mu) / self.sd, dtype=torch.float64)
        log_ls = torch.full((X.shape[1],), -1.0, dtype=torch.float64, requires_grad=True)
        log_var = torch.zeros((), dtype=torch.float64, requires_grad=True)
        log_noise = torch.tensor(-3.0, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([log_ls, log_var, log_noise], lr=0.1)
        n = len(Xt)
        for _ in range(self.steps):
            K = self._k(Xt, Xt, log_ls.exp(), log_var.exp()) + (log_noise.exp() + 1e-6) * torch.eye(n, dtype=torch.float64)
            L = torch.linalg.cholesky(K)
            a = torch.cholesky_solve(Yt, L)
            nll = 0.5 * (Yt * a).sum() / Yt.shape[1] + torch.log(torch.diagonal(L)).sum()
            opt.zero_grad()
            nll.backward()
            opt.step()
        with torch.no_grad():
            K = self._k(Xt, Xt, log_ls.exp(), log_var.exp()) + (log_noise.exp() + 1e-6) * torch.eye(n, dtype=torch.float64)
            self.L = torch.linalg.cholesky(K)
            self.alpha = torch.cholesky_solve(Yt, self.L)
        self.Xt, self.ls, self.var = Xt, log_ls.exp().detach(), log_var.exp().detach()
        return self

    def _predict_db(self, X):
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 2048):
                xs = torch.tensor(X[i:i + 2048], dtype=torch.float64)
                out.append((self._k(xs, self.Xt, self.ls, self.var) @ self.alpha).numpy())
        return np.concatenate(out) * self.sd + self.mu


class MLPBaseline(_Base):
    def __init__(self, hidden: int = 128, layers: int = 3, epochs: int = 300, lr: float = 3e-3, seed: int = 0):
        self.h, self.nl, self.epochs, self.lr, self.seed = hidden, layers, epochs, lr, seed

    def fit(self, ds: RcsDataset):
        torch.manual_seed(self.seed)
        X, Y = self._training_set(ds)
        self.mu, self.sd = Y.mean(0), Y.std(0) + 1e-6
        Xt, Yt = torch.tensor(X, dtype=torch.float32), torch.tensor((Y - self.mu) / self.sd, dtype=torch.float32)
        layers, d = [], X.shape[1]
        for _ in range(self.nl):
            layers += [nn.Linear(d, self.h), nn.GELU()]
            d = self.h
        self.net = nn.Sequential(*layers, nn.Linear(d, 2))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 256):
                b = perm[i:i + 256]
                loss = ((self.net(Xt[b]) - Yt[b]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        return self

    def _predict_db(self, X):
        with torch.no_grad():
            return self.net(torch.tensor(X, dtype=torch.float32)).numpy() * self.sd + self.mu
