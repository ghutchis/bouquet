"""Acquisition micro-benchmark (Phase 0 of plans/acquisition_speedup_plan_v2.md).

Run on a cluster node ALONE and then with N concurrent copies to separate raw
per-core speed from memory-bandwidth contention, e.g.
  KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 pixi run python scripts/acq_microbench.py

Profile one bouquet gradient-GP acquisition step at the d=12 / N=4000 operating point.

Synthetic torsional surface (Fourier 1-body + pairwise couplings) with analytic
gradients; drives the REAL bouquet code (_fit_gradient_gp, LogEI,
_optimize_acqf_clash_free) so the timing is the production path.
"""

import cProfile
import io
import os
import pstats
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch

torch.set_num_threads(1)
print(torch.__version__, "threads", torch.get_num_threads())
print([l for l in torch.__config__.show().splitlines() if "BLAS" in l or "LAPACK" in l])
torch.manual_seed(0)

import botorch.generation.gen as bgen
from botorch.acquisition.analytic import LogExpectedImprovement

from bouquet import surrogate as S
from bouquet.config import ENERGY_CLIP_OFFSET

D = int(os.environ.get("D", 12))
N_OBS = int(os.environ.get("NOBS", 1000))
CAP = int(os.environ.get("CAP", 4000))
rng = np.random.default_rng(1)

# ---- synthetic surface: E(theta) in eV, theta in degrees ----
K = 3
A = rng.uniform(0.005, 0.05, size=(D, K))
PH = rng.uniform(0, 2 * np.pi, size=(D, K))
pairs = [(i, j) for i in range(D) for j in range(i + 1, D) if rng.random() < 0.25]
B = rng.uniform(0.005, 0.03, size=len(pairs))
PS = rng.uniform(0, 2 * np.pi, size=len(pairs))


def energy_grad(theta_deg):
    t = np.deg2rad(theta_deg)
    k = np.arange(1, K + 1)
    arg = t[:, :, None] * k + PH  # (n, D, K)
    E = (A * np.cos(arg)).sum((1, 2))
    G = -(A * k * np.sin(arg)).sum(2)  # dE/dtheta (rad)
    for (i, j), b, ps in zip(pairs, B, PS):
        a = t[:, i] - t[:, j] + ps
        E += b * np.cos(a)
        G[:, i] += -b * np.sin(a)
        G[:, j] += b * np.sin(a)
    return E, G


# ---- a BO-like observation set: 30% space-filling, 70% clustered near low E ----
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
    ty = (neg - neg.mean(0, keepdim=True)) / ystd
    return tx, ty, raw_y, cap, ystd


# Cold fit on a small prefix (mimics gradfreeze dense phase), then condition at n=N_OBS.
t0 = time.perf_counter()
tx, ty, raw_y, cap, ystd = prep(150)
gp_c = S._fit_gradient_gp(
    tx,
    ty,
    raw_y,
    cap,
    train_G[:150],
    ystd,
    gradient_matrix_cap=CAP,
    gradient_window_min=50,
    gradient_keep="both",
)
hyp = {k: v.detach().clone() for k, v in gp_c.state_dict().items()}
print(
    f"cold fit n=150: {time.perf_counter() - t0:.2f}s  ls={gp_c.kernel.lengthscale.item():.3f} "
    f"os={gp_c.outputscale.item():.3f}"
)

tx, ty, raw_y, cap, ystd = prep(N_OBS)
t0 = time.perf_counter()
gp = S._fit_gradient_gp(
    tx,
    ty,
    raw_y,
    cap,
    train_G[:N_OBS],
    ystd,
    frozen_hypers=hyp,
    gradient_matrix_cap=CAP,
    gradient_window_min=50,
    gradient_keep="both",
)
t_cond = time.perf_counter() - t0
Nk = gp._L.shape[0]
print(f"condition n={N_OBS}: N={Nk}  W={gp._n_grad}  {t_cond:.2f}s")

acqf = LogExpectedImprovement(gp, best_f=ty.max(), maximize=True)

# ---- instrument posterior + scipy ----
stats = {"calls": 0, "fwd": 0.0, "M": []}
orig_post = gp.posterior


def timed_post(X, *a, **k):
    t = time.perf_counter()
    r = orig_post(X, *a, **k)
    stats["fwd"] += time.perf_counter() - t
    stats["calls"] += 1
    stats["M"].append(int(np.prod(X.shape[:-1])))
    return r


gp.posterior = timed_post


# fake clash test: deterministic ~12% feasible
def feasible(deg):
    h = np.sin(deg @ np.arange(1, D + 1) * 0.0137) * 43758.5453
    return (h - np.floor(h)) < 0.12


bounds = torch.stack([torch.zeros(D, dtype=torch.float64), torch.ones(D, dtype=torch.float64)])

nit_log = []
orig_min = bgen.minimize_with_timeout


def logged_min(*a, **k):
    r = orig_min(*a, **k)
    nit_log.append((r.nit, r.nfev, r.message if isinstance(r.message, str) else r.message))
    return r


bgen.minimize_with_timeout = logged_min

for R in [int(r) for r in os.environ.get("RESTARTS", "24,8").split(",")]:
    stats.update(calls=0, fwd=0.0, M=[])
    nit_log.clear()
    t0 = time.perf_counter()
    pr = cProfile.Profile()
    pr.enable()
    cand = S._optimize_acqf_clash_free(acqf, bounds, R, R, feasible, seed_offset=7)
    pr.disable()
    tt = time.perf_counter() - t0
    Ms = stats["M"]
    print(
        f"\n=== restarts={R}: t_acq={tt:.2f}s  posterior calls={stats['calls']} "
        f"fwd={stats['fwd']:.2f}s  M(first,median)={Ms[0]},{int(np.median(Ms))}  "
        f"scipy nit/nfev={nit_log}"
    )
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(14)
    print("\n".join(s.getvalue().splitlines()[:40]))

# ---- per-call micro-costs vs M ----
print("\n=== per-call cost (forward+backward of LogEI) vs M, f64 ===")
gp.posterior = orig_post
for M in [1, 8, 24, 96, 1024]:
    Xq = torch.rand(M, 1, D, dtype=torch.float64, requires_grad=True)
    for _ in range(2):
        acqf(Xq).sum().backward()
    reps = 10 if M <= 96 else 3
    t = time.perf_counter()
    for _ in range(reps):
        Xq.grad = None
        v = acqf(Xq).sum()
    tf = (time.perf_counter() - t) / reps
    t = time.perf_counter()
    for _ in range(reps):
        Xq.grad = None
        acqf(Xq).sum().backward()
    tfb = (time.perf_counter() - t) / reps
    print(f"M={M:5d}: fwd {tf * 1e3:7.1f} ms   fwd+bwd {tfb * 1e3:7.1f} ms")

# component split at M=24
print("\n=== component split at M=24 (forward only, no grad) ===")
Xf = torch.rand(24, D, dtype=torch.float64)
s = gp.outputscale.detach()
Xg = gp._train_X[gp._grad_idx]
with torch.no_grad():

    def tm(f, reps=10):
        f()
        t = time.perf_counter()
        for _ in range(reps):
            f()
        return (time.perf_counter() - t) / reps * 1e3

    t_vv = tm(lambda: gp.kernel.value_value(Xf, gp._train_X))
    t_vg = tm(lambda: gp.kernel.value_grad(Xf, Xg))
    kc = torch.cat(
        [s * gp.kernel.value_value(Xf, gp._train_X), s * gp.kernel.value_grad(Xf, Xg)], -1
    )
    L = gp._L
    t_trs = tm(lambda: torch.linalg.solve_triangular(L, kc.T, upper=False))
    L32 = L.float()
    kc32 = kc.float()
    t_trs32 = tm(lambda: torch.linalg.solve_triangular(L32, kc32.T, upper=False))
    Kinv = torch.cholesky_inverse(L)
    t_gemm = tm(lambda: ((kc @ Kinv) * kc).sum(-1))
    t_kc_alpha = tm(lambda: kc @ gp._alpha)
print(
    f"value_value {t_vv:.2f} ms | value_grad {t_vg:.2f} ms | kc@alpha {t_kc_alpha:.2f} ms | "
    f"trsm f64 {t_trs:.2f} ms | trsm f32 {t_trs32:.2f} ms | Kinv GEMM f64 {t_gemm:.2f} ms"
)
