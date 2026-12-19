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

from dataclasses import dataclass

import numpy as np
import torch

from bouquet.gradient_gp import _JITTER, GradientEnhancedPeriodicGP
from bouquet.surrogate import _log_ei, _restart_seeds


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
    as ``(M, d)`` in the GP's unit coordinates.
    """

    def __init__(self, gp: GradientEnhancedPeriodicGP, dtype: torch.dtype = torch.float64):
        if gp._L is None or gp._alpha is None:
            gp.condition()
        with torch.no_grad():
            X = gp._train_X
            n, d = X.shape
            kw = dict(dtype=dtype, device=X.device)
            inv_l, omega = (t.detach().to(**kw) for t in gp.kernel.cos_form_params(d))

            self.d, self.n, self.dtype = d, n, dtype
            self.n_grad = gp._n_grad
            self.grad_idx = gp._grad_idx
            self.s = gp.outputscale.detach().to(**kw)
            # clone: a float64 .to() would alias the mutable nn.Parameter.
            self.c = gp.mean_const.detach().to(**kw).clone()
            self.omega = omega
            self.sum_inv_l = inv_l.sum()
            self.aw = inv_l * omega  # a_m * w, the value-gradient covariance factor
            self.aw_omega = self.aw * omega

            ang = X.detach().to(**kw) * omega
            self.cosX, self.sinX = torch.cos(ang), torch.sin(ang)  # (n, d)
            # value_value's GEMM operand with the 1/l_m scale folded in: (2d, n).
            self.F2T = torch.cat([self.cosX.T * inv_l[:, None], self.sinX.T * inv_l[:, None]])
            # Gradient-point trig, laid out like kc's m-major gradient block.
            self.cosXgT = self.cosX[self.grad_idx].T.contiguous()  # (d, n_g)
            self.sinXgT = self.sinX[self.grad_idx].T.contiguous()  # (d, n_g)
            self.csXg = torch.stack([self.cosXgT, self.sinXgT], dim=-1)  # (d, n_g, 2)

            self.L = gp._L.detach().to(**kw)
            self.alpha = gp._alpha.detach().to(**kw).reshape(-1)

    def _parts(self, X: torch.Tensor):
        """``cos``/``sin`` of the test angles (M, d) and the cross-covariance ``kc``
        (M, N), assembled in place: ``s k`` then the m-major block ``s k a_p w_p S``."""
        M = X.shape[0]
        ang = X.to(self.omega) * self.omega
        cx, sx = torch.cos(ang), torch.sin(ang)
        kc = torch.empty((M, self.n + self.n_grad * self.d), dtype=self.dtype, device=ang.device)
        sk = kc[:, : self.n]
        torch.matmul(torch.cat([cx, sx], dim=-1), self.F2T, out=sk)
        sk.sub_(self.sum_inv_l).exp_().mul_(self.s)
        if self.n_grad:
            # S = sin(w (x - X)) by the angle-difference identity, from cached trig.
            kc_g = kc[:, self.n :].view(M, self.d, self.n_grad)
            torch.mul((sx * self.aw)[:, :, None], self.cosXgT, out=kc_g)
            kc_g.addcmul_((cx * self.aw)[:, :, None], self.sinXgT, value=-1.0)
            kc_g.mul_(sk[:, self.grad_idx].unsqueeze(1))
        return cx, sx, kc

    def _mean_var_z(self, kc: torch.Tensor):
        """Mean, unclamped variance (M,) and ``z = L^-1 kc^T`` (N, M)."""
        z = torch.linalg.solve_triangular(self.L, kc.T, upper=False)
        return self.c + kc @ self.alpha, self.s - z.pow(2).sum(0), z

    def _dot_grad(self, cx, sx, kc, weights):
        """``sum_e w_e d kc_e / dx`` (M, d) for conditioning-order weights (M, N).

        Both blocks' ``-sin`` terms share the value block's factor, so the gradient
        block's ``sum_p kc_g W`` is folded into the value weights before the GEMMs;
        only its ``cos`` term needs its own (batched) product.
        """
        M = kc.shape[0]
        sk = kc[:, : self.n]
        kw = sk * weights[:, : self.n]
        if self.n_grad:
            kc_g = kc[:, self.n :].view(M, self.d, self.n_grad)
            W = weights[:, self.n :].reshape(M, self.d, self.n_grad)
            kw[:, self.grad_idx] += (kc_g * W).sum(dim=1)
        # sum_i kw_i sin(w (x_q - X_iq)) without an (M, n, d) tensor.
        out = -(sx * (kw @ self.cosX) - cx * (kw @ self.sinX)) * self.aw
        if self.n_grad:
            skW = W * sk[:, self.grad_idx].unsqueeze(1)  # (M, d, n_g)
            cs = torch.bmm(skW.transpose(0, 1), self.csXg)  # (d, M, 2)
            out = out + (cx * cs[:, :, 0].T + sx * cs[:, :, 1].T) * self.aw_omega
        return out

    @torch.no_grad()
    def mean_var(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior mean and unclamped variance, each (M,), in the cache dtype."""
        mean, var, _ = self._mean_var_z(self._parts(X)[-1])
        return mean, var

    @torch.no_grad()
    def value_and_grad(self, X: torch.Tensor, fn):
        """``fn(mean, var)`` (M,) and its input gradient (M, d), both float64.

        ``fn`` maps the float64 posterior mean and unclamped variance to one value
        per point and is differentiated by autograd on those M-element leaves only.
        Its gradient is linear in the weights of ``d kc / dx``, so the mean and
        variance terms are folded into ONE weighted pass: ``g_m alpha - 2 g_v L^-T z``.
        """
        cx, sx, kc = self._parts(X)
        mean, var, z = self._mean_var_z(kc)
        with torch.enable_grad():
            m = mean.double().requires_grad_(True)
            v = var.double().requires_grad_(True)
            val = fn(m, v)
            grads = torch.autograd.grad(val.sum(), (m, v), materialize_grads=True)
        gm, gv = (g.to(self.dtype)[:, None] for g in grads)
        w = torch.linalg.solve_triangular(self.L.T, z, upper=True).T  # (M, N)
        weights = gm * self.alpha - 2.0 * gv * w
        return val.detach(), self._dot_grad(cx, sx, kc, weights).double()


def log_ei(mean: torch.Tensor, var: torch.Tensor, best_f: float) -> torch.Tensor:
    """BoTorch's LogExpectedImprovement on the GP posterior's (mean, raw variance).

    The gradient GP's posterior clamps the variance at ``_JITTER`` (1e-6), which
    makes LogEI's own 1e-12 floor a no-op.
    """
    return _log_ei(
        mean,
        var,
        torch.as_tensor(best_f, dtype=mean.dtype, device=mean.device),
        True,
        var_floor=_JITTER,
    )


def log_ei_and_grad(cache: PeriodicPosteriorCache, X: torch.Tensor, best_f: float):
    """Log-EI (M,) and its input gradient (M, d), both float64."""
    return cache.value_and_grad(X, lambda m, v: log_ei(m, v, best_f))


def optimize_acqf_fast(
    base_acqf,
    engine: str,
    bounds: torch.Tensor,
    num_restarts: int,
    raw_samples: int,
    feasible,
    seed_offset: int = 0,
    periods_deg: np.ndarray | float = 360.0,
    stats: dict | None = None,
    lbfgs_options: dict | None = None,
    cache: PeriodicPosteriorCache | None = None,
) -> torch.Tensor:
    """Fast-engine counterpart of :func:`bouquet.surrogate.optimize_acqf_clash_free`.

    ``base_acqf`` is the step's plain ``LogExpectedImprovement`` on a gradient GP.
    Same restart seeding (:func:`bouquet.surrogate._restart_seeds`) and batched
    L-BFGS-B with BoTorch's default ``maxiter``. Differences, by design:

    * the posterior and its gradient are closed form (:class:`PeriodicPosteriorCache`);
    * the float32 arms seed and search in float32 and re-score every refined
      restart in float64 before choosing;
    * the torus arm runs unbounded and wraps candidates into ``[0, 1)``;
    * feasibility is checked on every refined restart, best first, and the best
      pool point is returned only if none is clash-free.
    """
    from botorch.optim.batched_lbfgs_b import fmin_l_bfgs_b_batched
    from threadpoolctl import threadpool_limits

    spec = FAST_ENGINES[engine]
    gp, best_f = base_acqf.model, float(base_acqf.best_f)
    if cache is None:
        cache = PeriodicPosteriorCache(gp, spec.search_dtype)

    x0, fallback = _restart_seeds(
        base_acqf,
        lambda X: log_ei(*cache.mean_var(X), best_f),
        bounds,
        num_restarts,
        raw_samples,
        feasible,
        seed_offset,
        periods_deg,
    )
    if stats is not None:
        stats["acq_restarts"] = int(x0.shape[0])
        stats.setdefault("acq_calls", 0)
        stats.setdefault("acq_points", 0)

    def func(x: np.ndarray):
        X = torch.from_numpy(x).to(device=bounds.device)
        if spec.torus:
            X = torch.remainder(X, 1.0)
        val, grad = log_ei_and_grad(cache, X, best_f)
        if stats is not None:
            stats["acq_calls"] += 1
            stats["acq_points"] += int(x.shape[0])
        return (-val).cpu().numpy(), (-grad).cpu().numpy()

    box = None if spec.torus else list(zip(bounds[0].tolist(), bounds[1].tolist(), strict=True))
    with threadpool_limits(limits=1, user_api="blas"):
        xs, _, _ = fmin_l_bfgs_b_batched(
            func=func,
            x0=x0.detach().cpu().double().numpy(),
            bounds=box,
            **{"maxiter": 2000, "factr": spec.factr, **(lbfgs_options or {})},
        )
    cand = torch.from_numpy(xs).to(bounds)
    cand = torch.remainder(cand, 1.0) if spec.torus else cand.clamp(bounds[0], bounds[1])

    # Choose in float64, best first, among the clash-free refined restarts (a float32
    # search cache defers to BoTorch's own float64 log-EI for this one small batch).
    with torch.no_grad():
        scores = (
            log_ei(*cache.mean_var(cand), best_f)
            if cache.dtype == torch.float64
            else base_acqf(cand.unsqueeze(1))
        )
    order = torch.argsort(scores, descending=True)
    if stats is not None:
        stats["acq_calls"] += 1
        stats["acq_points"] += int(cand.shape[0])
    if fallback is None:
        return cand[order[0]].unsqueeze(0)
    ok = np.asarray(feasible(cand.detach().cpu().numpy() * periods_deg), dtype=bool)
    for i in order.tolist():
        if ok[i]:
            return cand[i].unsqueeze(0)
    # Every refined optimum drifted into a clash: fall back to the best pool point.
    return fallback
