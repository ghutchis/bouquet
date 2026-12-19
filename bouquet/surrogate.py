"""Gaussian-process surrogates and acquisition for the conformer BO search.

The value-only and gradient-enhanced periodic GPs, their shared fit config, the
BoTorch acquisition step (:func:`select_next_point`), and the per-step
stopping-rule certificate. This layer is state-free -- it takes tensors, not an
``OptimizationState`` -- so it is shared by the main loop, the category move, and
the ensemble-selection GP without importing back into :mod:`bouquet.solver`.
"""

from __future__ import annotations

# See bouquet/__init__.py: defer the heavy numeric/BO stack (Python 3.15+) so the
# import stays cheap until an optimization actually runs.
__lazy_modules__ = [
    "numpy",
    "torch",
    "botorch.acquisition.analytic",
    "botorch.acquisition.prior_guided",
    "botorch.exceptions.warnings",
    "botorch.optim.fit",
    "botorch.optim",
    "botorch.optim.initializers",
    "botorch.models",
    "gpytorch",
    "gpytorch.mlls",
    "gpytorch.priors",
    "gpytorch.utils.warnings",
    "linear_operator.utils.warnings",
]

import math
import time
import warnings
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import torch
from botorch.acquisition.analytic import (
    LogExpectedImprovement,
    _log_ei_helper,
    _scaled_improvement,
)
from botorch.acquisition.prior_guided import PriorGuidedAcquisitionFunction
from botorch.exceptions.warnings import BotorchWarning
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.optim.fit import fit_gpytorch_mll_torch
from botorch.optim.initializers import gen_batch_initial_conditions
from botorch.utils.sampling import draw_sobol_samples
from gpytorch import kernels as gpykernels
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import LogNormalPrior
from gpytorch.utils.warnings import GPInputWarning
from linear_operator.utils.warnings import NumericalWarning, PerformanceWarning

from bouquet.config import (
    ACQ_ENGINES,
    ACQ_NUM_RESTARTS,
    ACQ_RAW_SAMPLES,
    DEFAULT_ACQ_ENGINE,
    DEFAULT_CERTIFICATE_BETAS,
    DEFAULT_HIERARCHICAL_LENGTHSCALE_STD,
    DEFAULT_PRIOR_EXPONENT_FLOOR,
    ENERGY_CLIP_OFFSET,
    GRADIENT_KEEP_MODES,
    KERNEL_ARMS,
    check_choice,
)
from bouquet.gradient_gp import _JITTER as _GP_JITTER
from bouquet.gradient_gp import GradientEnhancedPeriodicGP
from bouquet.periodic_grad_kernel import StructuredPeriodicKernel, lengthscale_kwargs
from bouquet.topology import has_symmetric_rotor

if TYPE_CHECKING:
    from bouquet.config import RunOptions
    from bouquet.priors import DihedralPriorModule


# The expected, noisy warnings of a GP fit and acquisition: input scaling, fit and
# optimizer non-convergence, ill-conditioned covariances and jitter.
_FIT_WARNINGS = (BotorchWarning, GPInputWarning, NumericalWarning, PerformanceWarning)


@contextmanager
def suppress_fit_warnings():
    """Silence BoTorch/GPyTorch's expected fit and acquisition warnings, scoped to
    the wrapped block. Other warnings still surface."""
    with warnings.catch_warnings():
        for category in _FIT_WARNINGS:
            warnings.simplefilter("ignore", category)
        # optimize_acqf reports a failed L-BFGS restart as a plain RuntimeWarning.
        warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"botorch\.")
        yield


# Marginal-likelihood Adam iterations for a cold GP hyperparameter fit, shared by
# the value-only acquisition GP, the ensemble-selection GP, and the cold
# gradient-GP fit (see fit_gradient_gp); gradient-GP condition-only updates run 0
# steps. A benchmark found conformer quality is insensitive to fit convergence
# (50/100/200 steps gave statistically indistinguishable minima despite very
# different final NLLs), so 100 trims the cold fits at no quality cost; 50 showed a
# faint degradation and is under-converged for larger molecules.
_GP_FIT_STEPS = 100


# Covariance arms. The shipped kernel is a product of per-torsion periodic kernels
# sharing ONE lengthscale ("product"); "ard" gives each torsion its own;
# "hierarchical" shrinks per-torsion deviations around a shared baseline.
#
# A first-order ADDITIVE component and two pairwise ("trellis") variants were also
# built and measured, and all were removed. They are worth not re-deriving:
#   * pairwise psi+- terms lost to a plain no-pairwise control (-0.119 nats), and the
#     fitted sum/difference weights came out symmetric, i.e. no directional structure
#     was ever used;
#   * the additive term won held-out prediction decisively (+0.25 to +0.30 nats, 93%
#     of 509 trials, uniform in d and n) and then made the SEARCH WORSE end-to-end
#     (+0.41 kcal/mol vs product, 63% of paired trials worse), with the deficit
#     GROWING with budget -- the over-exploitation signature, since a sharper
#     posterior shrinks sigma and EI stops exploring.
# Predictive accuracy and search utility turned out anti-correlated here. Keep that
# in mind before trusting a cross-validation result about this surrogate again.
def make_covar_module(
    num_dims: int,
    lengthscale_prior: str = "none",
    arm: str = "product",
    symmetry_orders: Sequence[int] | None = None,
    hierarchical_std: float = DEFAULT_HIERARCHICAL_LENGTHSCALE_STD,
) -> gpykernels.ScaleKernel:
    """Build the periodic GP covariance shared by the acquisition GP and the
    ensemble-selection GP: a scaled product of per-dihedral periodic kernels.

    ``arm`` (see :data:`bouquet.config.KERNEL_ARMS`):
    - ``"product"``: shares one lengthscale across every torsion.
    - ``"ard"``: one independent lengthscale per torsion (``num_dims >= 2``;
      1D falls back to shared).
    - ``"hierarchical"``: shared baseline ``l_0`` with shrunk per-torsion log
      deviations ``l_j = l_0 * exp(delta_j)``, ``delta_j ~ Normal(0, sigma)``.

    ``lengthscale_prior`` selects the prior on the periodic lengthscale:
    - ``"none"`` (default): no prior -- the lengthscale is a free MLL fit.
    - ``"dim_scaled"``: the Hvarfner et al. (ICML 2024) dimensionality-scaled
      LogNormal prior, ``LogNormal(sqrt(2) + 0.5*ln d, sqrt(3))``, biasing the GP
      toward smoother fits as ``d`` grows; the lengthscale starts at its median.

    When ``symmetry_orders`` contains any ``m_j > 1``, scales dimension ``j``'s
    effective lengthscale by ``m_j^2`` (preserving physical angular curvature
    under ``u_j = m_j * x_j``). The period is fixed at 1.0 in every arm.
    """
    check_choice("arm", arm, KERNEL_ARMS)
    arm_kwargs = lengthscale_kwargs(arm, num_dims, hierarchical_std)

    base_kwargs: dict = dict(arm_kwargs)
    loc = None
    if lengthscale_prior == "dim_scaled":
        loc = math.sqrt(2.0) + 0.5 * math.log(num_dims)
        base_kwargs["lengthscale_prior"] = LogNormalPrior(loc, math.sqrt(3.0))
    elif lengthscale_prior != "none":
        raise ValueError(
            f"lengthscale_prior must be 'none' or 'dim_scaled', got {lengthscale_prior!r}"
        )

    base_kernel = StructuredPeriodicKernel(symmetry_orders=symmetry_orders, **base_kwargs)
    # Inputs are /360-normalized (symmetry-folded to one irreducible period), so the
    # period is exactly 1.0 by construction: a structural constant, not a fitted
    # hyperparameter, in every arm -- matching the gradient GP. A fitted period
    # would also break the exact wrap-around periodicity the acquisition domain has.
    base_kernel.period_length = 1.0
    base_kernel.raw_period_length.requires_grad_(False)
    if loc is not None:
        base_kernel.lengthscale = math.exp(loc)  # start at the prior median
    return gpykernels.ScaleKernel(base_kernel)


def fit_value_gp(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    *,
    covar_module: gpykernels.ScaleKernel,
    outcome_transform=None,
) -> SingleTaskGP:
    """Build and fit a value-only ``SingleTaskGP`` with the shared fit config.

    Both the acquisition GP and the ensemble-selection GP fit a periodic
    ``SingleTaskGP`` with ``fit_gpytorch_mll_torch`` (Adam, lr 0.01, capped at
    ``_GP_FIT_STEPS``); centralizing the construction and fit here keeps the two
    from drifting apart. ``covar_module`` carries the (optionally prior-equipped)
    kernel and ``outcome_transform`` is passed through (e.g. ``Standardize(m=1)``
    for the selection GP fitting energies in eV).
    """
    gp = SingleTaskGP(
        train_x,
        train_y,
        covar_module=covar_module,
        outcome_transform=outcome_transform,
    )
    mll = ExactMarginalLogLikelihood(gp.likelihood, gp).to(device=train_x.device)
    fit_gpytorch_mll_torch(
        mll,
        step_limit=_GP_FIT_STEPS,
        optimizer=lambda p: torch.optim.Adam(p, lr=0.01),
    )
    return gp


def resolve_gradient_window(
    n_points: int, num_dims: int, window: int, matrix_cap: int, window_min: int
) -> int:
    """Effective gradient window W for an augmented GP of size ``N = n + W*d``.

    Capping N rather than W is what actually bounds cost: a fixed W leaves N growing
    linearly in d, and measured per-step acquisition time is ~linear in N. The rule is

        W = clamp((matrix_cap - n) / d,  window_min,  n)

    with two escapes. ``window > 0`` pins W explicitly and ignores the cap (benchmark
    arms and anyone who wants a fixed W). ``matrix_cap <= 0`` disables capping, the
    pre-cap keep-all behaviour.

    Returns 0 -- meaning "keep every gradient", the no-op ``_restrict_gradient_mask``
    understands -- whenever the budget is already wide enough to cover all n points, so
    low-d runs are untouched. When ``n >= matrix_cap`` the budget goes negative and
    ``window_min`` takes over; that is not a failure but the regime where the step
    budget simply exceeds the cap (e.g. 5215 calls > 4000 at d=12), and no window can honour
    it.
    """
    if window > 0:
        return window
    if matrix_cap <= 0 or num_dims <= 0:
        return 0
    budget = (matrix_cap - n_points) // num_dims
    if budget >= n_points:
        return 0  # cap not binding at this n: every gradient fits
    return max(window_min, int(budget))


def _restrict_gradient_mask(
    mask: torch.Tensor, raw_y: torch.Tensor, window: int, mode: str
) -> torch.Tensor:
    """Keep gradients for only ``window`` high-leverage points (others stay
    value-only), shrinking the augmented GP from n*(1+d) to n + window*d.

    ``mode``: 'recent' (the last ``window`` gradient-valid points -- local
    navigation at the search frontier), 'best' (the ``window`` lowest-energy --
    refining the incumbent basin), or 'both' (half each, union). Points are
    selected only among those already in ``mask`` (gradient-valid, clamp-inactive);
    every point still contributes its value. No-op if <= window valid gradients."""
    check_choice("gradient keep mode", mode, GRADIENT_KEEP_MODES)
    valid = torch.nonzero(mask, as_tuple=False).flatten()  # ascending obs order
    if window <= 0 or valid.numel() <= window:
        return mask
    if mode == "recent":
        sel = valid[-window:]
    elif mode == "best":
        sel = valid[torch.argsort(raw_y[valid])[:window]]
    else:  # both: half lowest-energy + half most-recent, unioned
        n_best = window // 2
        best_sel = valid[torch.argsort(raw_y[valid])[:n_best]]
        recent_sel = valid[-(window - n_best) :]
        sel = torch.unique(torch.cat([best_sel, recent_sel]))
    new_mask = torch.zeros_like(mask)
    new_mask[sel] = True
    return new_mask


class _SymmetryScaledPrior(torch.nn.Module):
    """Score symmetry-folded ``u in [0, 1]^d`` under a ``DihedralPriorModule`` built
    in the ``[0, 1] = [0, 360 deg)`` convention.

    A folded ``u_j`` stands for all ``m_j`` equivalent full-turn angles
    ``(u_j + k) / m_j``; scoring only one of them (``u / m``) would ignore prior mass
    at the others and make the boundaries u=0 and u=1 -- the same physical angle --
    score differently. The prior module therefore combines every representative per
    factor (jointly for bivariate pairs); order-1 dimensions are unchanged."""

    def __init__(self, prior_module: torch.nn.Module, sym_orders: Sequence[int]):
        super().__init__()
        self.prior_module = prior_module
        self.sym_orders = tuple(int(m) for m in sym_orders)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.prior_module(X, symmetry_orders=self.sym_orders)


def periods_deg_array(num_dims: int, symmetry_orders: Sequence[int] | None) -> np.ndarray:
    """Per-dihedral irreducible period in degrees (``360 / m_j``)."""
    if symmetry_orders is None:
        return np.full(num_dims, 360.0, dtype=float)
    orders = np.asarray(symmetry_orders, dtype=float)
    if orders.shape != (num_dims,):
        raise ValueError(f"symmetry_orders length {orders.shape} != num_dims ({num_dims},)")
    return 360.0 / orders


def fold_periods(
    symmetry_orders: Sequence[int] | None,
    num_dims: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor | float, np.ndarray | float]:
    """Periods for mapping torsions into the GP's unit cube, as (torch, numpy).

    Per-dihedral ``360 / m_j`` when any rotor is symmetric (inputs are then wrapped
    into the irreducible cell); otherwise the scalar 360.0 for both, under which
    :func:`deg_to_unit` only rescales.
    """
    if has_symmetric_rotor(symmetry_orders):
        p_np = periods_deg_array(num_dims, symmetry_orders)
        return torch.as_tensor(p_np, dtype=dtype, device=device), p_np
    return 360.0, 360.0


def unit_bounds(num_dims: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """``[0, 1]^d`` box bounds (2 x d) for optimizing over the unit cube."""
    bounds = torch.zeros(2, num_dims, dtype=dtype, device=device)
    bounds[1, :] = 1.0
    return bounds


def deg_to_unit(x_deg: torch.Tensor, periods_deg: torch.Tensor | float) -> torch.Tensor:
    """Map torsions in degrees into the symmetry-reduced unit cube.

    With a per-dihedral period tensor, ``u_j = (theta_j mod period_j) / period_j``;
    with the scalar 360.0 (no symmetry) the input is only rescaled, not wrapped.
    """
    if torch.is_tensor(periods_deg):
        return torch.remainder(x_deg, periods_deg) / periods_deg
    return x_deg / float(periods_deg)


def fit_gradient_gp(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    raw_y: torch.Tensor,
    energy_cap: torch.Tensor,
    observed_gradients: torch.Tensor,
    y_std: torch.Tensor,
    frozen_hypers: dict | None = None,
    gradient_window: int = 0,
    gradient_matrix_cap: int = 0,
    gradient_window_min: int = 1,
    gradient_keep: str = "recent",
    kernel_arm: str = "product",
    symmetry_orders: Sequence[int] | None = None,
) -> GradientEnhancedPeriodicGP:
    """Build and fit the gradient-enhanced periodic GP on standardized data.

    Two modes (see ``_run_optimization_loop``):
    - ``frozen_hypers=None``: a cold fit -- optimize fresh hyperparameters with
      ``_GP_FIT_STEPS`` marginal-likelihood Adam iterations. The caller reads
      ``gp.state_dict()`` afterwards to carry the hyperparameters forward.
    - ``frozen_hypers`` set: a condition-only update -- load those hyperparameters
      and fold in the new data for one Cholesky, running NO Adam steps.

    We deliberately never optimize *from* loaded hyperparameters: warm-starting the
    fit drifts them and degrades the search, so loaded hypers are only ever used for
    conditioning. Collapsing the two knobs into one parameter makes that the only
    expressible behavior.

    The acquisition GP fits standardized values ``y' = (-clamp(E) - mean)/std``
    over symmetry-folded inputs ``u_j = (m_j * degrees / 360) mod 1`` where
    ``m_j`` is the dihedral's rotational symmetry order (1 for asymmetric rotors).
    The stored gradients are ``dE/dtheta`` in eV/rad, so the chain rule for the
    matching gradient observation is

        dy'/du_j = -(2*pi / (m_j * std)) * dE/dtheta_j   [clamp inactive]

    (``theta_rad_j = (2*pi / m_j) * u_j``; the maximization sign flip contributes
    the minus). ``y_std`` is the standardization std the caller applied to the
    values, so the gradients are scaled by exactly the same factor. Points where
    the energy clamp is active or whose gradient is NaN (failed evaluation) are
    dropped from the gradient observations via the mask, but still contribute
    their value.
    """
    grad = observed_gradients.to(train_x)  # (n, d), eV/rad
    if symmetry_orders is not None:
        sym = torch.as_tensor(symmetry_orders, dtype=train_x.dtype, device=train_x.device)
        grad_scaled = -(2.0 * math.pi / (y_std * sym)) * grad  # (n, d)
    else:
        grad_scaled = -(2.0 * math.pi / y_std) * grad  # (n, d)

    clamp_inactive = raw_y <= energy_cap  # (n,)
    grad_valid = ~torch.isnan(grad).any(dim=1)  # (n,)
    mask = clamp_inactive & grad_valid
    # High-leverage subset: keep gradients for only a window of points (caps the
    # augmented matrix at n + window*d -- the main high-d/late cost). The window is
    # resolved PER FIT, not once at setup, because it depends on the current n: the
    # cap keeps everything early and tightens as observations accumulate.
    window = resolve_gradient_window(
        train_x.shape[0],
        train_x.shape[1],
        gradient_window,
        gradient_matrix_cap,
        gradient_window_min,
    )
    mask = _restrict_gradient_mask(mask, raw_y, window, gradient_keep)
    grad_scaled = torch.nan_to_num(grad_scaled, nan=0.0)

    gp = GradientEnhancedPeriodicGP(
        train_x,
        train_y,
        grad_scaled,
        grad_mask=mask,
        period=1.0,
        kernel_arm=kernel_arm,
        condition=False,
        symmetry_orders=symmetry_orders,
    )
    if frozen_hypers is None:
        gp.fit(steps=_GP_FIT_STEPS, lr=0.05)  # cold fit: optimize fresh hypers
    else:
        # Condition-only: load the frozen hypers and re-condition (no Adam).
        gp.load_state_dict(frozen_hypers, strict=True)
        gp.condition()
    return gp


# Size of the Sobol space-filling pool used to estimate the stopping-rule
# certificate each step. The certificate is a smooth function of the posterior, so
# a modest pool localizes its min/max well; observed points and the chosen
# candidate are added on top (see _compute_certificate).
_CERT_POOL_SIZE = 1024
# Fixed scramble seed for the certificate's Sobol pool. Held constant so the pool
# is identical every step and every run: that isolates the certificate's
# step-to-step motion to the GP (and the growing observed set), instead of letting
# fresh Sobol scrambles add sampling noise to lb/alpha_max -- and makes the offline
# stopping-rule replay reproducible.
_CERT_POOL_SEED = 12345


@cache
def cert_sobol_pool(num_dims: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """The certificate's fixed Sobol space-filling pool over [0, 1]^num_dims.

    Size and scramble seed are constants, so the pool is identical every step and
    every run (see _CERT_POOL_SEED); caching draws it once per (dims, dtype,
    device) instead of regenerating 1024 points on every BO step. Returned
    read-only -- callers ``cat`` it with the step's observations, never mutate it.
    """
    bounds = unit_bounds(num_dims, dtype, device)
    return draw_sobol_samples(bounds=bounds, n=_CERT_POOL_SIZE, q=1, seed=_CERT_POOL_SEED).squeeze(
        1
    )


# Feasible-pool sizing for the clash-constrained acquisition. The pool is drawn in
# chunks until enough clash-free points are found (or the draw budget runs out),
# because the feasible fraction of the box collapses with dihedral count -- roughly
# 40% at d=5 but a few percent by d=12 (see bouquet.clash).
_FEASIBLE_CHUNK = 512
_FEASIBLE_MAX_CHUNKS = 8
_FEASIBLE_POOL_SEED = 4242


def _draw_feasible_pool(
    feasible,
    num_dims: int,
    n_target: int,
    dtype: torch.dtype,
    device: torch.device,
    seed_offset: int = 0,
    periods_deg: np.ndarray | float = 360.0,
) -> torch.Tensor | None:
    """Sobol points in [0, 1]^num_dims whose 3D geometry is clash-free.

    Draws in chunks until at least ``n_target`` feasible points are in hand or the
    chunk budget is exhausted. ``seed_offset`` advances the Sobol scramble across
    BO steps so each step explores a fresh feasible pool (while staying
    reproducible at a fixed run seed). ``periods_deg`` scales ``[0, 1]`` to the
    irreducible symmetry period ``[0, 360 / m_j)`` for each dihedral. Returns None
    if nothing feasible turned up, which tells the caller to fall back to the
    unconstrained optimizer rather than stall.
    """
    bounds = unit_bounds(num_dims, dtype, device)
    kept: list[torch.Tensor] = []
    found = 0
    base_seed = _FEASIBLE_POOL_SEED + seed_offset
    for chunk in range(_FEASIBLE_MAX_CHUNKS):
        x = draw_sobol_samples(
            bounds=bounds, n=_FEASIBLE_CHUNK, q=1, seed=base_seed + chunk
        ).squeeze(1)
        mask = feasible(x.detach().cpu().numpy() * periods_deg)
        n_ok = int(mask.sum())
        if n_ok:
            kept.append(x[torch.as_tensor(mask, device=x.device)])
            found += n_ok
        if found >= n_target:
            break
    return torch.cat(kept) if kept else None


@contextmanager
def _count_module_calls(
    module: torch.nn.Module | None,
    stats: dict | None,
    calls_key: str | None = None,
    points_key: str | None = None,
    time_key: str | None = None,
):
    """Accumulate call count, batch points and/or forward time of ``module`` into
    ``stats`` while the block runs (forward hooks, removed on exit).

    Diagnostics only: the hooks read the input shape and the clock, never the
    values, so the optimization is unchanged. ``points`` is the product of the
    input's batch dims (for an acquisition ``(b, q=1, d)`` input, the number of
    restarts still active in that call). No-op when ``module`` or ``stats`` is None.
    """
    if module is None or stats is None:
        yield
        return
    for k in (calls_key, points_key, time_key):
        if k is not None:
            stats.setdefault(k, 0)
    t_start: list[float] = []

    def pre(_mod, args):
        if time_key is not None:
            t_start.append(time.perf_counter())
        if calls_key is not None:
            stats[calls_key] += 1
        if points_key is not None and args:
            stats[points_key] += int(math.prod(args[0].shape[:-1]))

    def post(_mod, _args, _out):
        if time_key is not None and t_start:
            stats[time_key] += time.perf_counter() - t_start.pop()

    handles = [module.register_forward_pre_hook(pre), module.register_forward_hook(post)]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def botorch_fast_path_blockers() -> list[str]:
    """Why BoTorch would NOT use its batched L-BFGS-B for bouquet's acquisition.

    ``optimize_acqf`` runs each restart as its own problem through
    ``fmin_l_bfgs_b_batched`` only when the installed SciPy is in the range that
    BoTorch has tested (1.13-1.17 for BoTorch 0.17-0.18). Outside it, BoTorch logs at
    DEBUG and falls back to one coupled problem over all restarts, which runs until
    the whole batch converges. At d=12 that makes ~5-6x more acquisition calls and
    2-5x slower acquisition, with nothing in the output to show it.

    Returns:
        The reasons BoTorch gives, or an empty list when the fast path is used.
        bouquet calls ``optimize_acqf`` with default options and analytic
        gradients, so in practice only the SciPy-version gate can fire.
    """
    try:
        from botorch.generation.gen import get_reasons_against_fast_path
    except ImportError:  # BoTorch older than the batched L-BFGS-B
        return ["this BoTorch has no batched L-BFGS-B fast path"]
    return list(get_reasons_against_fast_path("L-BFGS-B", True, {}, None))


def _restart_seeds(
    acqf,
    score,
    bounds: torch.Tensor,
    num_restarts: int,
    raw_samples: int,
    feasible,
    seed_offset: int = 0,
    periods_deg: np.ndarray | float = 360.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Starting points (b, d) for the L-BFGS-B restarts, shared by both engines.

    With a clash test: the ``num_restarts`` best points of the clash-free Sobol pool
    under ``score`` ((m, d) -> (m,)). Without one, or when nothing feasible turned up:
    BoTorch's raw-sample initializer on ``acqf`` -- the one optimize_acqf would run
    itself, done here so its scoring stays out of the refinement counters. Returns
    ``(x0, fallback)``: ``fallback`` is the best clash-free pool point (1, d), for when
    every refined optimum drifts into a clash, or None on the unconstrained path.
    """
    pool = (
        None
        if feasible is None
        else _draw_feasible_pool(
            feasible,
            bounds.shape[1],
            num_restarts,
            bounds.dtype,
            bounds.device,
            seed_offset=seed_offset,
            periods_deg=periods_deg,
        )
    )
    if pool is None:
        x0 = gen_batch_initial_conditions(
            acq_function=acqf,
            bounds=bounds,
            q=1,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            options={},
        )
        return x0.squeeze(1), None
    with torch.no_grad():
        values = score(pool)
    x0 = pool[torch.topk(values, min(num_restarts, len(pool))).indices]  # best first
    return x0, x0[:1]


def optimize_acqf_clash_free(
    acqf,
    bounds: torch.Tensor,
    num_restarts: int,
    raw_samples: int,
    feasible,
    seed_offset: int = 0,
    periods_deg: np.ndarray | float = 360.0,
    stats: dict | None = None,
) -> torch.Tensor:
    """``optimize_acqf`` restricted to the clash-free region of the torsion box.

    botorch's ``nonlinear_inequality_constraints`` path wants a differentiable
    constraint and switches the inner solver to SLSQP; the clash test is a
    non-differentiable geometry build, so it is applied by construction instead:

      1. draw a Sobol pool and keep only the clash-free points,
      2. seed the L-BFGS-B restarts from the best-acquisition ones,
      3. accept the refined candidate only if it is *still* clash-free, otherwise
         return the best feasible pool point.

    Step 3 matters: seeding from a feasible point does not keep the local
    refinement inside the feasible set, and the constraint is worthless if the
    optimizer can walk back out of it.

    Falls back to the unconstrained optimizer when ``feasible`` is None or no
    feasible point is found, so a molecule whose box is (by this criterion)
    entirely clashed still makes progress.

    ``stats`` (optional, diagnostics only) receives the L-BFGS refinement's cost:
    ``acq_calls`` (acquisition forward calls -- with botorch's batched L-BFGS-B
    every call includes the slowest restart, so this tracks its evaluation count,
    plus one final scoring call), ``acq_points`` (sum of active restarts over those
    calls; ``acq_points / acq_restarts`` is the mean evaluations per restart) and
    ``acq_restarts``. Initialization scoring (feasible pool or raw samples) is excluded.
    """
    x0, fallback = _restart_seeds(
        acqf,
        lambda X: acqf(X.unsqueeze(1)),
        bounds,
        num_restarts,
        raw_samples,
        feasible,
        seed_offset,
        periods_deg,
    )
    if stats is not None:
        stats["acq_restarts"] = len(x0)
    with _count_module_calls(acqf, stats, "acq_calls", "acq_points"):
        candidate, _ = optimize_acqf(
            acqf, bounds=bounds, q=1, num_restarts=len(x0), batch_initial_conditions=x0.unsqueeze(1)
        )

    if fallback is None or bool(feasible(candidate.detach().cpu().numpy() * periods_deg)[0]):
        return candidate
    # The refined optimum drifted into a clash: fall back to the best pool point.
    return fallback


def _compute_certificate(
    gp,
    base_acqf,
    train_x: torch.Tensor,
    candidate: torch.Tensor,
    y_std: torch.Tensor,
    neg_mean: torch.Tensor,
    betas: tuple[float, ...],
    mean_var=None,
) -> dict:
    """Compute the per-step GP stopping-rule certificate, in run energy units.

    The acquisition GP is fit on the *negated, standardized* energy (minimize ->
    maximize), so a standardized posterior value ``v`` maps back to relative
    energy (eV, the ``e_e0`` convention) as ``E = -(v * y_std + neg_mean)``.
    Returns, all in relative eV:

      * ``mu_min``    -- the predicted global-minimum energy ``min_x mu_t(x)``;
      * ``lb``        -- list of high-probability lower bounds on it, one per beta
                         in ``betas``: ``min_x [mu_t(x) - beta * sigma_t(x)]`` (a
                         UCB on the maximized objective mapped back to energy). The
                         argmax shifts with beta, so the bound is logged across a
                         grid to let the offline replay pick/calibrate beta without
                         re-running;
      * ``alpha_max`` -- the maximum *plain* expected improvement (energy units,
                         not log) over the pool, the quantity the log-EI stopping
                         rule thresholds (beta-independent).

    The pool reuses the observed coordinates and the chosen candidate (so the
    incumbent basin is always represented, which guarantees ``lb <= e_best``)
    plus a fixed Sobol space-filling set over the normalized [0, 1]^d cube.

    ``mean_var`` (optional) maps an (M, d) pool to the posterior mean and raw
    variance in place of ``gp.posterior``. The fast engine passes its search-dtype
    :class:`bouquet.fast_gp.PeriodicPosteriorCache`: ~1e-10 from ``gp.posterior`` in
    float64; in float32 the variance near observed points loses precision to
    cancellation (it is floored at the GP jitter), a deliberate speed trade.
    """
    device = train_x.device
    num_dims = train_x.shape[1]
    y_std_s = float(y_std.reshape(-1)[0])
    neg_mean_s = float(neg_mean.reshape(-1)[0])

    # Query in the dtype the acquisition optimizer used (the candidate's): the
    # value-only GP caches its prediction strategy from that optimize_acqf pass
    # (typically float32), so a mismatched dtype here errors. The gradient GP casts
    # inputs to its training dtype internally, so this is safe for both paths.
    cand = torch.as_tensor(candidate, device=device).reshape(1, num_dims)
    dtype = cand.dtype
    sobol = cert_sobol_pool(num_dims, dtype, device)
    pool = torch.cat([sobol, train_x.to(dtype), cand], dim=0).unsqueeze(1)  # (M, 1, d)

    with torch.no_grad():
        if mean_var is None:
            posterior = gp.posterior(pool)
            mu_std = posterior.mean.reshape(-1)  # maximize-space mean
            var_std = posterior.variance.reshape(-1)
        else:
            mu_std, var_std = (t.to(dtype) for t in mean_var(pool.squeeze(1)))
            var_std = var_std.clamp_min(_GP_JITTER)  # the posterior's own floor
        sd_std = var_std.clamp_min(0).sqrt()
        # Plain EI from the SAME posterior: calling base_acqf(pool) would re-run the
        # posterior on the identical ~1024+n pool, doubling the certificate's cost
        # (~2.4 s/step at d=12).
        # The expression below is LogExpectedImprovement.forward verbatim (same
        # 1e-12 variance clamp, same helpers); base_acqf supplies best_f/maximize and
        # must stay the UNWRAPPED log-EI (no PiBO term) so the rule sees unbiased EI.
        log_ei = _log_ei(mu_std, var_std, base_acqf.best_f.to(mu_std), base_acqf.maximize)
        # exp() recovers plain EI; scale standardized -> energy units by y_std.
        ei_energy = torch.exp(log_ei) * y_std_s

    # min predicted energy = -(max standardized mean) mapped back.
    mu_min = -(float(mu_std.max()) * y_std_s + neg_mean_s)
    # min_x [E_mean - beta*E_sd] = -(neg_mean + y_std * max_x(mu_std + beta*sd_std)),
    # one bound per beta (the argmax point differs per beta, so compute each).
    lb = [-(neg_mean_s + y_std_s * float((mu_std + beta * sd_std).max())) for beta in betas]
    alpha_max = float(ei_energy.max())
    return {"mu_min": mu_min, "lb": lb, "alpha_max": alpha_max}


@dataclass(frozen=True, slots=True)
class SurrogateSettings:
    """GP and acquisition settings for one search, fixed for the whole run.

    A run builds one with :meth:`from_run_options`; the per-step inputs (data,
    decayed prior exponent, frozen hyperparameters, feasibility region) are passed to
    :func:`select_next_point` directly. The defaults are the library defaults for a
    caller that sets nothing (a value-only product-kernel GP that keeps every
    gradient), not a run's configuration: ``RunOptions`` caps the gradient matrix.
    """

    kernel_arm: str = "product"
    # Resolved value-only-GP lengthscale prior: "none" or "dim_scaled".
    lengthscale_prior: str = "none"
    # Per-dihedral rotational symmetry orders; normalized to None when every rotor
    # is asymmetric, so `symmetry_orders is not None` means "fold by symmetry".
    symmetry_orders: tuple[int, ...] | None = None
    # Gradient-GP window (see resolve_gradient_window).
    gradient_window: int = 0
    gradient_matrix_cap: int = 0
    gradient_window_min: int = 1
    gradient_keep: str = "both"
    acq_num_restarts: int = ACQ_NUM_RESTARTS
    acq_raw_samples: int = ACQ_RAW_SAMPLES
    # PiBO is applied only while the decayed exponent exceeds this floor.
    prior_exponent_floor: float = DEFAULT_PRIOR_EXPONENT_FLOOR
    # Confidence multipliers for the certificate lower bound mu - beta * sigma.
    cert_betas: tuple[float, ...] = DEFAULT_CERTIFICATE_BETAS
    # Gradient-GP acquisition optimizer (see config.ACQ_ENGINES). Appended after the
    # existing fields to keep their positional slots.
    acq_engine: str = DEFAULT_ACQ_ENGINE

    def __post_init__(self) -> None:
        orders = self.symmetry_orders
        normalized = tuple(orders) if has_symmetric_rotor(orders) else None
        object.__setattr__(self, "symmetry_orders", normalized)
        check_choice("acq_engine", self.acq_engine, ACQ_ENGINES)

    @classmethod
    def from_run_options(
        cls,
        opts: RunOptions,
        *,
        lengthscale_prior: str,
        symmetry_orders: Sequence[int] | None,
    ) -> SurrogateSettings:
        """Settings for a run: the same-named ``opts`` fields plus the resolved
        lengthscale prior and the molecule's symmetry orders."""
        shared = {f.name: getattr(opts, f.name) for f in fields(cls) if hasattr(opts, f.name)}
        shared.update(lengthscale_prior=lengthscale_prior, symmetry_orders=symmetry_orders)
        return cls(**shared)


@dataclass(frozen=True, slots=True)
class AcquisitionResult:
    """What one :func:`select_next_point` call produced."""

    # Proposed torsions in degrees, each in [0, 360 / m_j).
    candidate_deg: np.ndarray
    # Hyperparameters of a cold gradient-GP fit (only when requested and the
    # gradient GP was fit), for the refit schedule to freeze on.
    gp_hypers: dict | None = None
    # Stopping-rule certificate (mu_min, lb, alpha_max; relative eV) and the step's
    # cost diagnostics (t_gp_fit, t_acq, t_prior, t_cert, acq_* counters), when
    # requested.
    certificate: dict | None = None


def feasible_pool_seed(seed: int, stream: int) -> int:
    """Sobol scramble offset for the ``stream``-th feasible pool of a run.

    Each pool may draw up to ``_FEASIBLE_MAX_CHUNKS`` consecutive scramble seeds, so
    streams are spaced that far apart and never share a draw.
    """
    return seed + stream * _FEASIBLE_MAX_CHUNKS


def _log_ei(
    mean: torch.Tensor, var: torch.Tensor, best_f, maximize: bool, var_floor: float = 1e-12
) -> torch.Tensor:
    """``log EI`` from a posterior mean and variance, exactly as BoTorch's
    ``LogExpectedImprovement.forward`` computes it (``var_floor`` is its 1e-12 clamp).

    BoTorch's private helpers (stable through 0.18) are used rather than the textbook
    ``u * Phi(u) + phi(u)``: that form cancels catastrophically for ``u << 0``, which is
    where the stopping certificate operates.
    """
    sigma = var.clamp_min(var_floor).sqrt()
    return _log_ei_helper(_scaled_improvement(mean, sigma, best_f, maximize)) + sigma.log()


def standardize_targets(
    energies: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Turn relative energies (eV, lower is better) into GP targets.

    Each energy is capped at ``ENERGY_CLIP_OFFSET + log10(max(E, 1))`` -- with the
    offset of 2 this only bites above E ~ 2.38 eV -- so a few very high (clashed or
    failed) points cannot dominate the fit; the targets are
    then negated (BoTorch maximizes) and standardized like ``botorch.standardize``.

    Returns ``(targets, energy_cap, y_std, neg_mean)``: ``energy_cap`` marks where the
    clip is active (the gradient GP drops those gradients), and ``y_std`` /
    ``neg_mean`` invert the standardization (gradients are scaled by the same
    ``y_std``; the certificate maps posteriors back to energies).
    """
    energy_cap = ENERGY_CLIP_OFFSET + torch.log10(torch.clamp(energies, min=1))
    neg = (-torch.minimum(energies, energy_cap))[:, None]
    y_std = neg.std(dim=0, keepdim=True)
    y_std = torch.where(y_std >= 1e-9, y_std, torch.ones_like(y_std))
    neg_mean = neg.mean(dim=0, keepdim=True)
    return (neg - neg_mean) / y_std, energy_cap, y_std, neg_mean


def _build_acquisition(
    gp,
    targets: torch.Tensor,
    settings: SurrogateSettings,
    prior_module: DihedralPriorModule | None,
    prior_exponent: float,
):
    """Log-EI on ``gp``, wrapped in PiBO while the decayed prior still matters.

    Returns ``(acqf, base_acqf, prior)``: ``base_acqf`` is the unwrapped log-EI (the
    certificate needs the unbiased acquisition) and ``prior`` the module PiBO scores
    with, or None when the prior is off.
    """
    # LogExpectedImprovement has been the best-performing botorch acquisition here.
    base_acqf = LogExpectedImprovement(gp, best_f=torch.max(targets), maximize=True)
    floor = max(settings.prior_exponent_floor, 0.0)
    if prior_module is None or not (math.isfinite(prior_exponent) and prior_exponent > floor):
        return base_acqf, base_acqf, None
    # The acquisition is optimized over normalized [0, 1] inputs, so the prior must
    # read its inputs the same way; a module built with input_in_degrees=True would
    # silently mis-scale.
    if getattr(prior_module, "input_in_degrees", False):
        raise ValueError(
            "prior_module expects inputs in degrees, but the acquisition "
            "optimizer operates in normalized [0, 1] space. Build the "
            "module with create_prior_module (or input_in_degrees=False)."
        )
    prior = (
        prior_module
        if settings.symmetry_orders is None
        else _SymmetryScaledPrior(prior_module, settings.symmetry_orders)
    )
    # Log-EI and the prior's log probability combine additively under log=True
    # (logEI + exponent * log_prior), the correct PiBO form; without it botorch would
    # multiply log-EI by prior**exponent and invert the prior.
    acqf = PriorGuidedAcquisitionFunction(
        acq_function=base_acqf, prior_module=prior, log=True, prior_exponent=prior_exponent
    )
    return acqf, base_acqf, prior


def select_next_point(
    train_X: torch.Tensor,
    energies: torch.Tensor,
    settings: SurrogateSettings | None = None,
    *,
    prior_module: DihedralPriorModule | None = None,
    prior_exponent: float = 0.0,
    observed_gradients: torch.Tensor | None = None,
    use_gradients: bool = False,
    gp_frozen_hypers: dict | None = None,
    return_hypers: bool = False,
    return_certificate: bool = False,
    feasible=None,
    feasible_seed_offset: int = 0,
) -> AcquisitionResult:
    """Fit a GP to the observations and propose the next torsions to evaluate.

    Args:
        train_X: Observed torsions in degrees, shape (n, d).
        energies: Observed relative energies (eV), shape (n,).
        settings: The run's GP and acquisition settings (default: a plain
            value-only product-kernel GP).
        prior_module: Optional PiBO prior (normalized-input convention).
        prior_exponent: Current (decayed) prior exponent; 0 = no prior.
        observed_gradients: Optional dE/dtheta (eV/rad), shape (n, d), aligned with
            ``train_X``; NaN rows are dropped.
        use_gradients: Fit the gradient-enhanced GP (when gradients are given)
            instead of the value-only GP.
        gp_frozen_hypers: Gradient-GP hyperparameters to condition on without
            refitting; None does a cold fit. Ignored on the value-only path.
        return_hypers: Return the hyperparameters of a cold gradient-GP fit.
        return_certificate: Compute the stopping-rule certificate from the fitted GP
            (see :func:`_compute_certificate`) and the step's cost diagnostics.
        feasible: Optional clash test restricting the acquisition to sterically
            feasible torsions: called with an (m, d) array in degrees, returns a
            boolean mask. None searches the full box (see :mod:`bouquet.clash`).
        feasible_seed_offset: Sobol scramble offset for the feasible pool (see
            :func:`feasible_pool_seed`).
    """
    # Fold degrees into the symmetry-reduced unit cube: a dihedral of symmetry order
    # m_j has period 360 / m_j, so u_j = (theta_j mod period_j) / period_j has unit
    # period in the GP.
    settings = settings or SurrogateSettings()
    num_dims = train_X.shape[1]
    symmetry = settings.symmetry_orders
    periods_t, periods_deg = fold_periods(symmetry, num_dims, train_X.dtype, train_X.device)
    train_x = deg_to_unit(train_X, periods_t)
    targets, energy_cap, y_std, neg_mean = standardize_targets(energies)

    gp_hypers = certificate = None
    t_fit0 = time.perf_counter()
    with suppress_fit_warnings():
        if use_gradients and observed_gradients is not None:
            gp = fit_gradient_gp(
                train_x,
                targets,
                energies,
                energy_cap,
                observed_gradients,
                y_std,
                frozen_hypers=gp_frozen_hypers,
                gradient_window=settings.gradient_window,
                gradient_matrix_cap=settings.gradient_matrix_cap,
                gradient_window_min=settings.gradient_window_min,
                gradient_keep=settings.gradient_keep,
                kernel_arm=settings.kernel_arm,
                symmetry_orders=symmetry,
            )
            if return_hypers:
                gp_hypers = {k: v.detach().clone() for k, v in gp.state_dict().items()}
        else:
            gp = fit_value_gp(
                train_x,
                targets,
                covar_module=make_covar_module(
                    num_dims,
                    lengthscale_prior=settings.lengthscale_prior,
                    arm=settings.kernel_arm,
                    symmetry_orders=symmetry,
                ),
            )
        t_gp_fit = time.perf_counter() - t_fit0

        t_acq0 = time.perf_counter()
        acqf, base_acqf, prior = _build_acquisition(
            gp, targets, settings, prior_module, prior_exponent
        )
        acq_stats: dict | None = {} if return_certificate else None
        bounds = unit_bounds(num_dims, train_x.dtype, train_x.device)
        # The fast engine covers plain log-EI on the gradient GP; value-only GPs and
        # PiBO-wrapped steps (prior still above its floor) stay on BoTorch.
        cache = None
        if (
            settings.acq_engine != "botorch"
            and prior is None
            and isinstance(gp, GradientEnhancedPeriodicGP)
        ):
            from bouquet.fast_gp import FAST_ENGINES, PeriodicPosteriorCache, optimize_acqf_fast

            dtype = FAST_ENGINES[settings.acq_engine].search_dtype
            cache = PeriodicPosteriorCache(gp, dtype)
            candidate = optimize_acqf_fast(
                base_acqf,
                settings.acq_engine,
                bounds,
                settings.acq_num_restarts,
                settings.acq_raw_samples,
                feasible,
                seed_offset=feasible_seed_offset,
                periods_deg=periods_deg,
                stats=acq_stats,
                cache=cache,
            )
        else:
            with _count_module_calls(prior, acq_stats, time_key="t_prior"):
                candidate = optimize_acqf_clash_free(
                    acqf,
                    bounds,
                    settings.acq_num_restarts,
                    settings.acq_raw_samples,
                    feasible,
                    seed_offset=feasible_seed_offset,
                    periods_deg=periods_deg,
                    stats=acq_stats,
                )
        t_acq = time.perf_counter() - t_acq0

    # The certificate is evaluated on the just-fitted GP while it is in hand (deriving
    # it offline would cost a re-run), with the unwrapped log-EI so the stopping rule
    # sees the unbiased acquisition.
    if return_certificate:
        certificate = {"t_gp_fit": t_gp_fit, "t_acq": t_acq, "t_prior": 0.0, **acq_stats}
        t_cert0 = time.perf_counter()
        certificate.update(
            _compute_certificate(
                gp,
                base_acqf,
                train_x,
                candidate,
                y_std,
                neg_mean,
                settings.cert_betas,
                # The search-dtype cache: float32 for the fast-f32-* arms.
                mean_var=None if cache is None else cache.mean_var,
            )
        )
        certificate["t_cert"] = time.perf_counter() - t_cert0

    # Map the candidate from [0, 1]^d back to degrees in [0, 360 / m_j) (.cpu() so a
    # CUDA run can hand the array to numpy).
    candidate_deg = candidate.detach().cpu().numpy()[0, :] * periods_deg
    return AcquisitionResult(candidate_deg, gp_hypers, certificate)
