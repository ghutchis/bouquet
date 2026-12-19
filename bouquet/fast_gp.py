"""Fast acquisition engine for the gradient-enhanced GP (``--acq-engine fast-*``).

BoTorch optimizes log-EI by calling the model's ``posterior`` and differentiating
it with autograd on every L-BFGS-B evaluation. For the gradient GP that rebuilds
the training-side trigonometry on every call and records an autograd tape for
the cross-covariance, the triangular solve and the variance; the tape alone was
~46% of the acquisition time at d=12.

:class:`PeriodicPosteriorCache` instead freezes everything that depends only on
the conditioned GP (Cholesky factor, ``alpha``, hyperparameters, training
``cos``/``sin`` features) once per step and returns the posterior mean, variance
and their input gradients in closed form. :func:`optimize_acqf_fast` drives
BoTorch's own decoupled batched L-BFGS-B (``fmin_l_bfgs_b_batched``) with that
callback, so the restarts are still independent active-set problems.

Closed forms (period 1, ``w = 2 pi``, ``a_m = 1 / l_m`` the effective inverse
lengthscales, ``s`` the outputscale), for a test point ``x`` and training point
``X_i``::

    k_i(x)        = exp(sum_m a_m (cos(w (x_m - X_im)) - 1))
    h_im(x)       = cov(f(x), df(X_i)/dX_m) = k_i a_m w sin(w (x_m - X_im))
    dk_i/dx_q     = -k_i a_q w S_iq                       S = sin(w (x - X))
    dh_im/dx_q    = -k_i a_q w S_iq a_m w S_im + [m = q] k_i a_m w^2 C_im
                                                          C = cos(w (x - X))

and the posterior ``mu = c + kc . alpha``, ``var = s - ||L^-1 kc||^2`` with
``kc = s [k ; h]`` in the GP's [values; m-major gradients] order. The variance
gradient is ``-2 (L^-T z) . dkc/dx`` with ``z = L^-1 kc``: one forward and one
backward triangular solve per call, the same count autograd needs.

Three arms (see ``ACQ_ENGINES`` in :mod:`bouquet.config`):

* ``fast-f64-box`` -- float64 throughout, ``[0, 1]`` box: the engineering arm,
  numerically ~equal to BoTorch's optimizer.
* ``fast-f32-box`` -- the L-BFGS-B search runs in float32 (half-cost solves) with
  a stopping tolerance matched to float32 (see :class:`EngineSpec`); every refined
  candidate is re-scored in float64 before one is chosen, so float32 error can
  only move the search, never the selection.
* ``fast-f32-torus`` -- as ``fast-f32-box`` but unbounded, with inputs wrapped
  ``x mod 1``: the surface is periodic, so a restart can cross the box edge.

Unlike the BoTorch path, the fast engine checks clash feasibility on every
refined restart (best first) before falling back to the best pool point.
"""

from __future__ import annotations

__lazy_modules__ = ["numpy", "torch", "threadpoolctl", "botorch.optim.batched_lbfgs_b"]

import math
from dataclasses import dataclass

import numpy as np
import torch

from bouquet.gradient_gp import _JITTER, GradientEnhancedPeriodicGP

# LogExpectedImprovement's own variance floor (``_mean_and_sigma(min_var=1e-12)``).
_LOGEI_MIN_VAR = 1e-12


@dataclass(frozen=True, slots=True)
class EngineSpec:
    """What an ``--acq-engine`` value means for the fast optimizer.

    ``factr`` is L-BFGS-B's relative-decrease stop (``ftol = factr * eps64``). The
    float64 arm keeps SciPy/BoTorch's 1e7. A float32 search cannot resolve that
    (log-EI noise is ~1e-7 relative), so L-BFGS-B ends in line-search failures
    instead, ~60% more calls at d=12; 1e11 (``ftol`` ~2e-5) stops at the
    precision the search actually has. Chosen candidates moved by < 1e-5 log-EI.
    """

    search_dtype: torch.dtype
    torus: bool
    factr: float = 1e7


FAST_ENGINES = {
    "fast-f64-box": EngineSpec(torch.float64, torus=False),
    "fast-f32-box": EngineSpec(torch.float32, torus=False, factr=1e11),
    "fast-f32-torus": EngineSpec(torch.float32, torus=True, factr=1e11),
}


class PeriodicPosteriorCache:
    """Closed-form value posterior of a conditioned :class:`GradientEnhancedPeriodicGP`.

    Built once per BO step; every tensor is a detached copy in ``dtype``, so the
    cache stays valid however the GP is used afterwards. All methods take ``X``
    as ``(M, d)`` in the GP's unit coordinates and return float tensors in the
    cache dtype.
    """

    def __init__(self, gp: GradientEnhancedPeriodicGP, dtype: torch.dtype = torch.float64):
        if gp._L is None or gp._alpha is None:
            gp.condition()
        with torch.no_grad():
            X = gp._train_X
            n, d = X.shape
            kernel = gp.kernel
            ell = kernel.effective_lengthscales()[..., :].reshape(-1)  # (1 or d,)
            period = kernel.period_length.reshape(-1)  # (1 or d,)
            inv_l = (1.0 / ell).expand(d)
            omega = (2.0 * math.pi / period).expand(d)
            kw = dict(dtype=dtype, device=X.device)

            self.d = d
            self.n = n
            self.n_grad = gp._n_grad
            self.grad_idx = gp._grad_idx
            self.dtype = dtype
            self.s = gp.outputscale.detach().to(**kw)
            self.c = gp.mean_const.detach().to(**kw)
            self.inv_l = inv_l.detach().to(**kw)
            self.omega = omega.detach().to(**kw)
            self.sum_inv_l = self.inv_l.sum()
            # a_m * w, the value-gradient covariance factor.
            self.aw = self.inv_l * self.omega

            Xd = X.detach().to(**kw)
            ang = Xd * self.omega
            self.cosX, self.sinX = torch.cos(ang), torch.sin(ang)  # (n, d)
            # value_value's GEMM operand, same layout as PeriodicKernelGrad.value_value.
            self.F2T = torch.cat([self.cosX, self.sinX], dim=-1).T.contiguous()  # (2d, n)
            self.cosXg = self.cosX[self.grad_idx]  # (n_g, d)
            self.sinXg = self.sinX[self.grad_idx]

            self.L = gp._L.detach().to(**kw)
            alpha = gp._alpha.detach().to(**kw).reshape(-1)
            self.alpha = alpha
            self.alpha_v = alpha[:n]
            # Gradient part is m-major (dim 0 of every kept point, then dim 1, ...).
            self.A = alpha[n:].reshape(d, self.n_grad).T.contiguous()  # (n_g, d)

    # ---- shared pieces -------------------------------------------------------
    def _parts(self, X: torch.Tensor):
        """Cross-covariance pieces for test inputs ``X`` (M, d)."""
        X = X.to(self.dtype)
        ang = X * self.omega
        cx, sx = torch.cos(ang), torch.sin(ang)  # (M, d)
        scale = torch.cat([self.inv_l, self.inv_l])
        F1 = torch.cat([cx, sx], dim=-1) * scale
        k = torch.exp(F1 @ self.F2T - self.sum_inv_l)  # (M, n)
        if self.n_grad:
            kg = k[:, self.grad_idx]  # (M, n_g)
            # sin/cos(w (x - X)) by the angle-difference identities, from cached trig.
            S = sx[:, None, :] * self.cosXg[None] - cx[:, None, :] * self.sinXg[None]
            h = kg[:, :, None] * self.aw * S  # (M, n_g, d)
            kc = torch.cat([k, h.transpose(1, 2).reshape(X.shape[0], -1)], dim=-1) * self.s
        else:
            kg = S = None
            kc = k * self.s
        return cx, sx, k, kg, S, kc

    def _dot_grad(self, cx, sx, k, kg, S, wv, W):
        """``sum_e w_e d kc_e / dx`` for weights ``w`` = [wv (M, n); W (M, n_g, d)].

        ``wv``/``W`` may be shared across test points (``alpha``, broadcast) or
        per-point (``L^-T z``). Returns (M, d).
        """
        kw = k * wv  # (M, n)
        # sum_i kw_i sin(w (x_q - X_iq)) without an (M, n, d) tensor.
        out = -(sx * (kw @ self.cosX) - cx * (kw @ self.sinX)) * self.aw
        if self.n_grad:
            C = cx[:, None, :] * self.cosXg[None] + sx[:, None, :] * self.sinXg[None]
            T = (S * self.aw * W).sum(-1)  # (M, n_g)
            term = -torch.einsum("mj,mjq->mq", kg * T, S) + self.omega * torch.einsum(
                "mj,mjq->mq", kg, W * C
            )
            out = out + term * self.aw
        return out * self.s

    # ---- public API ----------------------------------------------------------
    @torch.no_grad()
    def mean_var(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior mean and (unclamped) variance, each (M,)."""
        *_, kc = self._parts(X)
        mean = self.c + kc @ self.alpha
        z = torch.linalg.solve_triangular(self.L, kc.T, upper=False)
        return mean, self.s - z.pow(2).sum(0)

    @torch.no_grad()
    def mean_var_and_grads(self, X: torch.Tensor):
        """Mean, unclamped variance (M,) and their input gradients (M, d)."""
        cx, sx, k, kg, S, kc = self._parts(X)
        M = X.shape[0]
        mean = self.c + kc @ self.alpha
        z = torch.linalg.solve_triangular(self.L, kc.T, upper=False)  # (N, M)
        var = self.s - z.pow(2).sum(0)
        w = torch.linalg.solve_triangular(self.L.T, z, upper=True).T  # (M, N)
        dmean = self._dot_grad(cx, sx, k, kg, S, self.alpha_v, self.A)
        Wg = w[:, self.n :].reshape(M, self.d, self.n_grad).transpose(1, 2) if self.n_grad else None
        dvar = -2.0 * self._dot_grad(cx, sx, k, kg, S, w[:, : self.n], Wg)
        return mean, var, dmean, dvar


def log_ei(mean: torch.Tensor, var: torch.Tensor, best_f: float) -> torch.Tensor:
    """BoTorch's LogExpectedImprovement on the GP posterior's (mean, raw variance).

    Applies the same two floors in the same order: the gradient GP's posterior
    clamps the variance at ``_JITTER`` and LogEI at ``1e-12``.
    """
    from botorch.acquisition.analytic import _log_ei_helper, _scaled_improvement

    sigma = var.clamp_min(_JITTER).clamp_min(_LOGEI_MIN_VAR).sqrt()
    u = _scaled_improvement(mean, sigma, torch.as_tensor(best_f).to(mean), True)
    return _log_ei_helper(u) + sigma.log()


def log_ei_and_grad(cache: PeriodicPosteriorCache, X: torch.Tensor, best_f: float):
    """Log-EI (M,) and its input gradient (M, d), both float64.

    The posterior and its gradients are analytic (cache dtype); only the scalar
    map (mean, var) -> log-EI is differentiated by autograd, on M-element leaves
    in float64 so BoTorch's piecewise helper is used verbatim.
    """
    mean, var, dmean, dvar = cache.mean_var_and_grads(X)
    with torch.enable_grad():
        m = mean.double().requires_grad_(True)
        v = var.double().requires_grad_(True)
        val = log_ei(m, v, best_f)
        gm, gv = torch.autograd.grad(val.sum(), (m, v))
    grad = gm[:, None] * dmean.double() + gv[:, None] * dvar.double()
    return val.detach(), grad


def optimize_acqf_fast(
    gp: GradientEnhancedPeriodicGP,
    best_f: float,
    engine: str,
    bounds: torch.Tensor,
    num_restarts: int,
    raw_samples: int,
    feasible,
    seed_offset: int = 0,
    periods_deg: np.ndarray | float = 360.0,
    stats: dict | None = None,
    lbfgs_options: dict | None = None,
    cache64: PeriodicPosteriorCache | None = None,
) -> torch.Tensor:
    """Fast-engine counterpart of :func:`bouquet.surrogate.optimize_acqf_clash_free`.

    Same restart seeding (best log-EI points of the clash-free Sobol pool, or
    BoTorch's raw-sample initializer when there is no pool), same batched L-BFGS-B
    with BoTorch's default ``maxiter``. Differences, by design:

    * the posterior and its gradient are closed form (:class:`PeriodicPosteriorCache`);
    * the float32 arms search in float32 and re-score every refined restart in
      float64 before choosing;
    * the torus arm runs unbounded and wraps candidates into ``[0, 1)``;
    * feasibility is checked on every refined restart, best first, and the best
      pool point is returned only if none is clash-free.
    """
    from botorch.optim.batched_lbfgs_b import fmin_l_bfgs_b_batched
    from threadpoolctl import threadpool_limits

    from bouquet.surrogate import _draw_feasible_pool

    spec = FAST_ENGINES[engine]
    num_dims = bounds.shape[1]
    if cache64 is None:
        cache64 = PeriodicPosteriorCache(gp, torch.float64)
    cache = (
        cache64
        if spec.search_dtype == torch.float64
        else PeriodicPosteriorCache(gp, spec.search_dtype)
    )

    def score64(X: torch.Tensor) -> torch.Tensor:
        return log_ei(*cache64.mean_var(X), best_f)

    pool = (
        None
        if feasible is None
        else _draw_feasible_pool(
            feasible,
            num_dims,
            num_restarts,
            bounds.dtype,
            bounds.device,
            seed_offset=seed_offset,
            periods_deg=periods_deg,
        )
    )
    if pool is None:
        from botorch.acquisition.analytic import LogExpectedImprovement
        from botorch.optim.initializers import gen_batch_initial_conditions

        x0 = gen_batch_initial_conditions(
            acq_function=LogExpectedImprovement(gp, best_f=best_f, maximize=True),
            bounds=bounds,
            q=1,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            options={},
        ).squeeze(1)
        top = None
    else:
        values = score64(pool)
        top = torch.topk(values, min(num_restarts, len(pool))).indices
        x0 = pool[top]

    if stats is not None:
        stats["acq_restarts"] = int(x0.shape[0])
        stats.setdefault("acq_calls", 0)
        stats.setdefault("acq_points", 0)

    def func(x: np.ndarray, batch_indices=None):
        X = torch.from_numpy(x).to(device=bounds.device)
        if spec.torus:
            X = torch.remainder(X, 1.0)
        val, grad = log_ei_and_grad(cache, X, best_f)
        if stats is not None:
            stats["acq_calls"] += 1
            stats["acq_points"] += int(x.shape[0])
        return (-val).cpu().numpy(), (-grad).cpu().numpy()

    lb = bounds[0].tolist()
    ub = bounds[1].tolist()
    lbfgs_bounds = None if spec.torus else list(zip(lb, ub, strict=True))
    with threadpool_limits(limits=1, user_api="blas"):
        xs, _, _ = fmin_l_bfgs_b_batched(
            func=func,
            x0=x0.detach().cpu().double().numpy(),
            bounds=lbfgs_bounds,
            pass_batch_indices=True,
            **{"maxiter": 2000, "factr": spec.factr, **(lbfgs_options or {})},
        )
    cand = torch.from_numpy(xs).to(bounds)
    cand = torch.remainder(cand, 1.0) if spec.torus else cand.clamp(bounds[0], bounds[1])

    # Choose in float64, best first, among the clash-free refined restarts.
    final = score64(cand)
    if stats is not None:
        stats["acq_calls"] += 1
        stats["acq_points"] += int(cand.shape[0])
    order = torch.argsort(final, descending=True)
    if pool is None:
        return cand[order[0]].unsqueeze(0)
    ok = np.asarray(feasible(cand.detach().cpu().numpy() * periods_deg), dtype=bool)
    for i in order.tolist():
        if ok[i]:
            return cand[i].unsqueeze(0)
    # Every refined optimum drifted into a clash: fall back to the best pool point.
    return pool[top[0]].unsqueeze(0)
