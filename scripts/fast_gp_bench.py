"""Acquisition-engine micro-benchmark: BoTorch vs the fast_gp arms.

Same synthetic d=12 operating point as scripts/acq_microbench.py (Fourier 1-body +
pairwise surface, N_OBS points, GRADIENT_MATRIX_CAP), conditioned once, then for
each engine:

  * per-call cost of log-EI value+gradient at M = 1, 8, 24 active restarts;
  * full acquisitions (24 restarts, clash-free pool) over SEEDS pool scrambles:
    wall time, acquisition calls, and the float64 log-EI of the chosen candidate
    (so engines are compared on what they select, not on their own arithmetic);
  * the certificate-size no-grad posterior (1024 Sobol + n points).

Within-run ratios are the result; absolute times depend on the machine state.

  KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 pixi run python scripts/fast_gp_bench.py
"""

import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch

torch.set_num_threads(1)

from botorch.acquisition.analytic import LogExpectedImprovement

from bouquet import surrogate as S
from bouquet.config import ENERGY_CLIP_OFFSET
from bouquet.fast_gp import (
    FAST_ENGINES,
    PeriodicPosteriorCache,
    log_ei,
    log_ei_and_grad,
    optimize_acqf_fast,
)

D = int(os.environ.get("D", 12))
N_OBS = int(os.environ.get("NOBS", 1000))
CAP = int(os.environ.get("CAP", 4000))
SEEDS = int(os.environ.get("SEEDS", 8))
RESTARTS = int(os.environ.get("RESTARTS", 24))
rng = np.random.default_rng(1)
torch.manual_seed(0)

K = 3
A = rng.uniform(0.005, 0.05, size=(D, K))
PH = rng.uniform(0, 2 * np.pi, size=(D, K))
pairs = [(i, j) for i in range(D) for j in range(i + 1, D) if rng.random() < 0.25]
B = rng.uniform(0.005, 0.03, size=len(pairs))
PS = rng.uniform(0, 2 * np.pi, size=len(pairs))


def energy_grad(theta_deg):
    t = np.deg2rad(theta_deg)
    k = np.arange(1, K + 1)
    arg = t[:, :, None] * k + PH
    E = (A * np.cos(arg)).sum((1, 2))
    G = -(A * k * np.sin(arg)).sum(2)
    for (i, j), b, ps in zip(pairs, B, PS, strict=True):
        a = t[:, i] - t[:, j] + ps
        E += b * np.cos(a)
        G[:, i] += -b * np.sin(a)
        G[:, j] += b * np.sin(a)
    return E, G


n_sf = int(0.3 * N_OBS)
X = rng.uniform(0, 360, size=(n_sf, D))
E, _ = energy_grad(X)
best = X[np.argsort(E)[:20]]
Xc = best[rng.integers(0, len(best), size=N_OBS - n_sf)] + rng.normal(0, 25, size=(N_OBS - n_sf, D))
X = np.vstack([X, np.mod(Xc, 360)])
E, G = energy_grad(X)
E = E - E[0]
train_X = torch.tensor(X, dtype=torch.float64)
train_E = torch.tensor(E, dtype=torch.float64)
train_G = torch.tensor(G, dtype=torch.float64)


def prep(n):
    tx = train_X[:n] / 360.0
    raw_y = train_E[:n]
    cap = ENERGY_CLIP_OFFSET + torch.log10(torch.clamp(raw_y, min=1))
    neg = (-torch.minimum(raw_y, cap))[:, None]
    ystd = neg.std(0, keepdim=True)
    return tx, (neg - neg.mean(0, keepdim=True)) / ystd, raw_y, cap, ystd


kw = dict(gradient_matrix_cap=CAP, gradient_window_min=50, gradient_keep="both")
gp_c = S.fit_gradient_gp(*prep(150)[:4], train_G[:150], prep(150)[4], **kw)
hyp = {k: v.detach().clone() for k, v in gp_c.state_dict().items()}
tx, ty, raw_y, cap, ystd = prep(N_OBS)
gp = S.fit_gradient_gp(tx, ty, raw_y, cap, train_G[:N_OBS], ystd, frozen_hypers=hyp, **kw)
best_f = float(ty.max())
print(f"torch {torch.__version__}  d={D} n={N_OBS} N={gp._L.shape[0]} W={gp._n_grad}")
acqf = LogExpectedImprovement(gp, best_f=best_f, maximize=True)


def tm(f, reps):
    f()
    t = time.perf_counter()
    for _ in range(reps):
        f()
    return (time.perf_counter() - t) / reps * 1e3


# ---- per-call cost ----
t0 = time.perf_counter()
cache64 = PeriodicPosteriorCache(gp, torch.float64)
t_c64 = time.perf_counter() - t0
t0 = time.perf_counter()
cache32 = PeriodicPosteriorCache(gp, torch.float32)
t_c32 = time.perf_counter() - t0
print(f"cache build: f64 {t_c64 * 1e3:.1f} ms, f32 {t_c32 * 1e3:.1f} ms")
print("\nper-call log-EI value+grad (ms):")
print(f"{'M':>4} {'botorch':>9} {'fast-f64':>9} {'fast-f32':>9}")
for M in (1, 8, 24):
    Xq = torch.rand(M, D, dtype=torch.float64)

    def bt(Xq=Xq):
        Xr = Xq.unsqueeze(1).clone().requires_grad_(True)
        torch.autograd.grad(acqf(Xr).sum(), Xr)

    r = 20
    print(
        f"{M:4d} {tm(bt, r):9.2f} {tm(lambda Xq=Xq: log_ei_and_grad(cache64, Xq, best_f), r):9.2f} "
        f"{tm(lambda Xq=Xq: log_ei_and_grad(cache32, Xq, best_f), r):9.2f}"
    )


FEAS = os.environ.get("FEAS", "hash")


def feasible(deg):
    """FEAS=hash: deterministic ~12% "feasible" hash, as in acq_microbench (scattered,
    so a refined optimum almost always "clashes" -- exaggerates the fallback rule);
    FEAS=all: everything feasible, a pure optimizer comparison."""
    if FEAS == "all":
        return np.ones(len(deg), dtype=bool)
    h = np.sin(deg @ np.arange(1, D + 1) * 0.0137) * 43758.5453
    return (h - np.floor(h)) < 0.12


# Extra arms "<engine>@factr=<x>" via ARMS="fast-f32-box@1e10,...".
EXTRA = [a for a in os.environ.get("ARMS", "").split(",") if a]


bounds = torch.stack([torch.zeros(D, dtype=torch.float64), torch.ones(D, dtype=torch.float64)])

print(f"\nfull acquisition, {RESTARTS} restarts, {SEEDS} pool seeds:")
rows = {}
for engine in ("botorch", *FAST_ENGINES, *EXTRA):
    base, _, factr = engine.partition("@")
    opts = {"factr": float(factr)} if factr else None
    times, calls, vals = [], [], []
    for seed in range(SEEDS):
        stats = {}
        t0 = time.perf_counter()
        if engine == "botorch":
            with S.suppress_fit_warnings():
                cand = S.optimize_acqf_clash_free(
                    acqf, bounds, RESTARTS, RESTARTS, feasible, seed_offset=seed, stats=stats
                )
        else:
            cand = optimize_acqf_fast(
                gp,
                best_f,
                base,
                bounds,
                RESTARTS,
                RESTARTS,
                feasible,
                seed_offset=seed,
                stats=stats,
                lbfgs_options=opts,
            )
        times.append(time.perf_counter() - t0)
        calls.append(stats["acq_calls"])
        vals.append(float(log_ei(*cache64.mean_var(cand), best_f)))
    rows[engine] = (np.array(times), np.array(calls), np.array(vals))

ref_t, _, ref_v = rows["botorch"]
print(f"feasibility: {FEAS}")
print(
    f"{'engine':>22} {'t_acq med':>10} {'speedup':>8} {'calls med':>9} "
    f"{'dLogEI med':>11} {'dLogEI min':>11} {'worse>1e-3':>10}"
)
for engine, (t, c, v) in rows.items():
    dv = v - ref_v
    print(
        f"{engine:>22} {np.median(t):10.3f} {np.median(ref_t / t):8.2f} {np.median(c):9.0f} "
        f"{np.median(dv):11.2e} {dv.min():11.2e} {int((dv < -1e-3).sum()):>7d}/{SEEDS}"
    )

# ---- certificate-size no-grad posterior ----
pool = torch.cat([S.cert_sobol_pool(D, torch.float64, torch.device("cpu")), tx], 0)
with torch.no_grad():
    t_post = tm(lambda: gp.posterior(pool.unsqueeze(1)), 3)
t64 = tm(lambda: cache64.mean_var(pool), 3)
t32 = tm(lambda: cache32.mean_var(pool), 3)
print(
    f"\ncertificate posterior M={len(pool)}: gp.posterior {t_post:.0f} ms | "
    f"cache f64 {t64:.0f} ms | cache f32 {t32:.0f} ms"
)
