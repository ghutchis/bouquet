"""Synthetic torsional problem shared by the acquisition micro-benchmarks.

A Fourier 1-body + random pairwise-coupling energy surface over ``D`` torsions with
analytic gradients, a BO-like observation set (30% space-filling, 70% clustered near
low energy), and the gradient GP fitted to it the way a gradfreeze run would be: a
cold fit on a 150-point prefix, then condition-only at ``n_obs``. Used by
scripts/acq_microbench.py and scripts/fast_gp_bench.py, so both time the same
operating point. All draws come from one ``numpy`` generator in a fixed order, so a
given (D, n_obs, seed) is the same problem in every script.
"""

import time
from dataclasses import dataclass

import numpy as np
import torch

from bouquet import surrogate as S
from bouquet.config import ENERGY_CLIP_OFFSET

_K = 3  # Fourier harmonics per torsion


@dataclass
class Problem:
    D: int
    train_X: torch.Tensor  # (n_obs, D) degrees
    train_E: torch.Tensor  # (n_obs,) relative eV
    train_G: torch.Tensor  # (n_obs, D) dE/dtheta, eV/rad
    gp_cold: object  # gradient GP cold-fit on the 150-point prefix
    gp: object  # condition-only gradient GP at n_obs (frozen cold-fit hypers)
    t_condition: float  # seconds for the n_obs condition-only fit
    tx: torch.Tensor  # standardized inputs/targets of gp (see prep)
    ty: torch.Tensor


def prep(train_X, train_E, n):
    """Unit-cube inputs and the standardized, clipped GP targets for the first n points."""
    tx = train_X[:n] / 360.0
    raw_y = train_E[:n]
    cap = ENERGY_CLIP_OFFSET + torch.log10(torch.clamp(raw_y, min=1))
    neg = (-torch.minimum(raw_y, cap))[:, None]
    ystd = neg.std(0, keepdim=True)
    return tx, (neg - neg.mean(0, keepdim=True)) / ystd, raw_y, cap, ystd


def make_problem(D: int, n_obs: int, cap: int = 4000, seed: int = 1) -> Problem:
    rng = np.random.default_rng(seed)
    A = rng.uniform(0.005, 0.05, size=(D, _K))
    PH = rng.uniform(0, 2 * np.pi, size=(D, _K))
    pairs = [(i, j) for i in range(D) for j in range(i + 1, D) if rng.random() < 0.25]
    B = rng.uniform(0.005, 0.03, size=len(pairs))
    PS = rng.uniform(0, 2 * np.pi, size=len(pairs))

    def energy_grad(theta_deg):
        t = np.deg2rad(theta_deg)
        k = np.arange(1, _K + 1)
        arg = t[:, :, None] * k + PH  # (n, D, K)
        E = (A * np.cos(arg)).sum((1, 2))
        G = -(A * k * np.sin(arg)).sum(2)  # dE/dtheta (rad)
        for (i, j), b, ps in zip(pairs, B, PS, strict=True):
            a = t[:, i] - t[:, j] + ps
            E += b * np.cos(a)
            G[:, i] += -b * np.sin(a)
            G[:, j] += b * np.sin(a)
        return E, G

    n_sf = int(0.3 * n_obs)
    X = rng.uniform(0, 360, size=(n_sf, D))
    E, _ = energy_grad(X)
    best = X[np.argsort(E)[:20]]
    n_cl = n_obs - n_sf
    Xc = best[rng.integers(0, len(best), size=n_cl)] + rng.normal(0, 25, size=(n_cl, D))
    X = np.vstack([X, np.mod(Xc, 360)])
    E, G = energy_grad(X)
    train_X = torch.tensor(X, dtype=torch.float64)
    train_E = torch.tensor(E - E[0], dtype=torch.float64)
    train_G = torch.tensor(G, dtype=torch.float64)

    kw = dict(gradient_matrix_cap=cap, gradient_window_min=50, gradient_keep="both")
    tx, ty, raw_y, ycap, ystd = prep(train_X, train_E, 150)
    gp_cold = S.fit_gradient_gp(tx, ty, raw_y, ycap, train_G[:150], ystd, **kw)
    hyp = {k: v.detach().clone() for k, v in gp_cold.state_dict().items()}
    tx, ty, raw_y, ycap, ystd = prep(train_X, train_E, n_obs)
    t0 = time.perf_counter()
    gp = S.fit_gradient_gp(tx, ty, raw_y, ycap, train_G[:n_obs], ystd, frozen_hypers=hyp, **kw)
    return Problem(D, train_X, train_E, train_G, gp_cold, gp, time.perf_counter() - t0, tx, ty)


def fake_feasible(D: int):
    """Deterministic ~12% "feasible" hash clash test (scattered, not contiguous)."""
    weights = np.arange(1, D + 1)

    def feasible(deg):
        h = np.sin(deg @ weights * 0.0137) * 43758.5453
        return (h - np.floor(h)) < 0.12

    return feasible


def time_ms(f, reps: int = 10) -> float:
    """Mean wall time of ``f()`` in ms over ``reps`` calls, after one warm-up call."""
    f()
    t = time.perf_counter()
    for _ in range(reps):
        f()
    return (time.perf_counter() - t) / reps * 1e3
