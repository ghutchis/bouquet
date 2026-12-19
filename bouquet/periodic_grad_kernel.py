"""Gradient-enhanced periodic GP kernel for torsion-angle Bayesian optimization.

bouquet's surrogate is a product of per-torsion periodic kernels (see
:func:`bouquet.surrogate.make_covar_module`). To feed analytic torsion
gradients ``dE/dtheta`` (see :mod:`bouquet.gradients`) into the GP we need the
*gradient-enhanced* covariance: the joint covariance of the function values and
their first derivatives. gpytorch ships :class:`~gpytorch.kernels.RBFKernelGrad`
but no periodic analogue, so this module supplies it.

Closed forms
------------
The base (product) periodic kernel, matching gpytorch's ``PeriodicKernel``
parameterization (per-dim lengthscale ``l_m`` and period ``p_m``). Note that,
following gpytorch, the ``sin^2`` term is divided by ``l_m`` to the *first*
power (not ``l_m^2``), so this shares hyperparameter semantics with the existing
``PeriodicKernel`` surrogate:

    u_m   = pi * (x1_m - x2_m) / p_m
    K     = prod_m exp(-2 sin^2(u_m) / l_m)

The blocks of the gradient-enhanced covariance are (derivations validated
against autograd in ``tests/test_periodic_grad_kernel.py``):

    dK/dx1_m            = K * g_m                     g_m = -(2 pi / (l_m p_m)) sin(2 u_m)
    dK/dx2_m            = -K * g_m
    d2K/dx1_m dx2_m'    = K * (delta_mm' D_m - g_m g_m')   D_m = (4 pi^2/(l_m p_m^2)) cos(2 u_m)

Layout
------
For inputs ``x1`` (n1 x d) and ``x2`` (n2 x d) the kernel returns an
``n1 (d+1) x n2 (d+1)`` matrix in gpytorch's interleaved (MultiTask) ordering:
per point, the value is followed by the ``d`` partial derivatives
``[f, df/dx_1, ..., df/dx_d]``. This matches ``RBFKernelGrad`` so the existing
gradient-GP machinery (and the perfect-shuffle convention) applies unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from gpytorch.kernels.periodic_kernel import PeriodicKernel
from gpytorch.priors import NormalPrior

from bouquet.topology import has_symmetric_rotor

PI = math.pi


def _shuffle_index(n: int, d: int, device) -> torch.Tensor:
    """Perfect-shuffle permutation mapping grouped -> interleaved ordering.

    Grouped order is ``[f(0..n-1), df/dx_1(0..n-1), ..., df/dx_d(0..n-1)]``;
    interleaved order is ``[f_0, df/dx_1|_0, ..., df/dx_d|_0, f_1, ...]``. Same
    convention as :class:`gpytorch.kernels.RBFKernelGrad`.
    """
    return torch.arange(n * (d + 1), device=device).view(d + 1, n).t().reshape(n * (d + 1))


def lengthscale_kwargs(arm: str, num_dims: int, hierarchical_std: float) -> dict:
    """Kernel constructor kwargs selecting the lengthscale structure of a covariance arm.

    ``"product"`` shares one lengthscale (no kwargs), ``"ard"`` gives each torsion its
    own (``ard_num_dims``), and ``"hierarchical"`` adds pooled per-torsion
    log-deviations (``hierarchical_std`` + ``num_dims``). With a single torsion every
    arm is the shared kernel. ``ard_num_dims`` is omitted rather than set to None
    because gpytorch's PeriodicKernel sizes its period from
    ``kwargs.get("ard_num_dims", 1)``.
    """
    if num_dims < 2 or arm == "product":
        return {}
    if arm == "ard":
        return {"ard_num_dims": num_dims}
    return {"hierarchical_std": hierarchical_std, "num_dims": num_dims}


class StructuredPeriodicKernel(PeriodicKernel):
    """PeriodicKernel with structured per-dimension lengthscales.

    Supports any combination of:
    - ``symmetry_orders``: per-dimension ``m_j^2`` lengthscale compensation so
      symmetry-folded coordinates ``u_j = (m_j * theta_j / 360) mod 1`` preserve
      physical angular curvature locally while keeping exact ``360 / m_j``
      periodicity globally.
    - ``hierarchical_std`` + ``num_dims``: partially-pooled ARD with a shared
      baseline ``l_0`` and shrunk per-dimension log-deviations
      ``l_j = l_0 * exp(delta_j)``, ``delta_j ~ Normal(0, hierarchical_std)``
      (a registered prior, so gpytorch's marginal likelihood picks it up).

    :meth:`forward` is the value-only covariance; :class:`PeriodicKernelGrad`
    overrides it with the gradient-enhanced one.
    """

    def __init__(
        self,
        symmetry_orders: Sequence[int] | None = None,
        hierarchical_std: float | None = None,
        num_dims: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if has_symmetric_rotor(symmetry_orders):
            self.register_buffer(
                "_sym_sq",
                torch.tensor([float(m * m) for m in symmetry_orders], dtype=torch.float64),
            )
        else:
            self._sym_sq = None

        if hierarchical_std is None:
            self.log_lengthscale_delta = None
        else:
            if hierarchical_std <= 0:
                raise ValueError(f"hierarchical_std must be > 0, got {hierarchical_std!r}")
            self.log_lengthscale_delta = torch.nn.Parameter(
                torch.zeros(num_dims, dtype=torch.float64)
            )
            self.register_prior(
                "log_delta_prior",
                NormalPrior(0.0, float(hierarchical_std)),
                "log_lengthscale_delta",
            )

    def effective_lengthscales(self) -> torch.Tensor:
        """Per-dimension effective lengthscales, shape (*batch, 1 or d)."""
        ell = self.lengthscale[..., 0, :]
        if self.log_lengthscale_delta is not None:
            ell = ell * torch.exp(self.log_lengthscale_delta.to(ell))
        if self._sym_sq is not None:
            ell = ell * self._sym_sq.to(ell)
        return ell

    def forward(self, x1, x2, diag=False, **params):
        last_dim_is_batch = params.pop("last_dim_is_batch", False)
        x1_ = x1.div(self.period_length / math.pi)
        x2_ = x2.div(self.period_length / math.pi)
        diff = self.covar_dist(x1_, x2_, diag=diag, last_dim_is_batch=True, **params)

        lengthscale = self.effective_lengthscales().to(diff)  # (*batch, d)
        if diag:
            lengthscale = lengthscale[..., :, None]
        else:
            lengthscale = lengthscale[..., :, None, None]
        exp_term = diff.sin().pow(2.0).div(lengthscale).mul(-2.0)

        if not last_dim_is_batch:
            exp_term = exp_term.sum(dim=(-2 if diag else -3))

        return exp_term.exp()


class PeriodicKernelGrad(StructuredPeriodicKernel):
    r"""Periodic kernel that also models value/derivative covariances.

    A drop-in periodic analogue of :class:`gpytorch.kernels.RBFKernelGrad`. Like
    that kernel it carries **no** output scale; wrap it in a
    :class:`~gpytorch.kernels.ScaleKernel` to add one. Length scale and period
    follow :class:`~gpytorch.kernels.PeriodicKernel`; the lengthscale structure
    (shared, ARD, hierarchical, symmetry-compensated) is
    :class:`StructuredPeriodicKernel`'s -- see :func:`lengthscale_kwargs`.
    """

    def _perdim_params(self):
        """Per-dimension lengthscale and period, each broadcastable to (..., 1, 1, d)."""
        # PeriodicKernel stores the period as (*batch, 1, ard_num_dims); ard is 1 or d.
        ell = self.effective_lengthscales()[..., None, None, :]  # (*batch, 1, 1, 1 or d)
        period = self.period_length[..., 0, :][..., None, None, :]  # (*batch, 1, 1, 1 or d)
        return ell, period

    # ---- block accessors ----------------------------------------------------
    # The augmented covariance is assembled from three blocks. Exposing them
    # separately is what lets a caller build ONLY the sub-matrix it conditions on:
    # with a gradient window, `forward` would materialize the full
    # n1(d+1) x n2(d+1) matrix just to have most of it discarded, which at d=8 and
    # n=2138 is 2.76 GB plus a 2.18 GB Hessian intermediate -- enough to OOM a node
    # even though the retained matrix is 40x smaller. See
    # GradientEnhancedPeriodicGP._kept_train_cov.

    def _terms(self, x1, x2, need_curv: bool = True):
        """Shared per-dimension intermediates: value kernel, dK/dx factor, curvature."""
        ell, period = self._perdim_params()
        u = PI * (x1.unsqueeze(-2) - x2.unsqueeze(-3)) / period
        k11 = torch.exp((-2.0 * torch.sin(u).pow(2) / ell).sum(dim=-1))
        g = -(2.0 * PI) / (ell * period) * torch.sin(2.0 * u)
        curv = (4.0 * PI**2) / (ell * period.pow(2)) * torch.cos(2.0 * u) if need_curv else None
        return k11, g, curv

    def cos_form_params(self, num_dims: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-dimension ``(1 / l_m, 2 pi / p_m)``, each (num_dims,), for an unbatched
        kernel: the cosine form ``K = exp(sum_m (cos(w_m (x1_m - x2_m)) - 1) / l_m)``
        that :meth:`value_value` evaluates (``-2 sin^2(u) = cos(2u) - 1``)."""
        ell, period = self._perdim_params()
        inv_l = (1.0 / ell.reshape(-1)).expand(num_dims)
        return inv_l, (2.0 * PI / period.reshape(-1)).expand(num_dims)

    def value_value(self, x1, x2):
        """cov(f_i, f_j), shape (..., n1, n2).

        Uses ``-2 sin^2(u_m) / l_m = (cos(2 u_m) - 1) / l_m`` and the angle-difference
        identity ``cos(a - b) = cos a cos b + sin a sin b`` to write the exponent as
        ``F1 @ F2^T - sum_m 1/l_m``, with ``F = [cos(2 pi x / p), sin(2 pi x / p)]``
        (``F1`` scaled by ``1/l_m``). That is one (n1, 2d) x (2d, n2) GEMM and only
        (n1, n2) memory -- this block is the one evaluated on the FULL point set
        (the others only touch the windowed subset), so avoiding both an (n1, n2, d)
        intermediate (293 MB at d=8, n=2138) and a per-torsion Python loop over
        (n1, n2) buffers is what keeps it cheap. Agrees with the direct form to
        ~1e-14.
        """
        d = x1.shape[-1]
        ell, period = self._perdim_params()
        batch = ell.shape[:-3]
        inv_l = (1.0 / ell[..., 0, 0, :]).expand(*batch, d)  # (*batch, d)
        omega = (2.0 * PI / period[..., 0, 0, :]).unsqueeze(-2)  # (*batch, 1, ard)
        a1, a2 = x1 * omega, x2 * omega
        scale = torch.cat([inv_l, inv_l], dim=-1).unsqueeze(-2)  # (*batch, 1, 2d)
        f1 = torch.cat([torch.cos(a1), torch.sin(a1)], dim=-1) * scale
        f2 = torch.cat([torch.cos(a2), torch.sin(a2)], dim=-1)
        return torch.exp(f1 @ f2.transpose(-1, -2) - inv_l.sum(-1)[..., None, None])

    @staticmethod
    def _value_grad_block(k11, g):
        """cov(f_i, df_j/dx2_m) = -K g_m from :meth:`_terms`, columns grouped m-major."""
        n1, n2, d = g.shape[-3], g.shape[-2], g.shape[-1]
        batch = g.shape[:-3]
        return (-k11.unsqueeze(-1) * g).transpose(-1, -2).reshape(*batch, n1, n2 * d)

    @staticmethod
    def _grad_grad_block(k11, g, curv):
        """cov(df_i/dx1_m, df_j/dx2_m') = K (delta_mm' D_m - g_m g_m') from
        :meth:`_terms`, reordered (i, j, m, m') -> (m, i, m', j) and flattened."""
        n1, n2, d = g.shape[-3], g.shape[-2], g.shape[-1]
        batch = g.shape[:-3]
        hess = k11.unsqueeze(-1).unsqueeze(-1) * (
            torch.diag_embed(curv) - g.unsqueeze(-1) * g.unsqueeze(-2)
        )
        b = len(batch)
        perm = list(range(b)) + [b + 2, b, b + 3, b + 1]
        return hess.permute(*perm).reshape(*batch, n1 * d, n2 * d)

    def value_grad(self, x1, x2):
        """cov(f_i, df_j/dx_m), shape (..., n1, n2*d), columns grouped m-major."""
        k11, g, _ = self._terms(x1, x2, need_curv=False)
        return self._value_grad_block(k11, g)

    def grad_grad(self, x1, x2):
        """cov(df_i/dx_m, df_j/dx_m'), shape (..., n1*d, n2*d)."""
        return self._grad_grad_block(*self._terms(x1, x2))

    def forward(self, x1, x2, diag=False, **params):
        batch_shape = x1.shape[:-2]
        n1, d = x1.shape[-2:]
        n2 = x2.shape[-2]

        if diag:
            if not (n1 == n2 and torch.equal(x1, x2)):
                raise RuntimeError("diag=True only works when x1 == x2")
            ell, period = self._perdim_params()  # (..., 1, 1, ard); ard is 1 or d
            # u = 0 along the diagonal: value 1, gradient variance D_m = 4 pi^2/(l p^2).
            value = torch.ones(*batch_shape, n1, device=x1.device, dtype=x1.dtype)
            D = (4.0 * PI**2) / (ell * period.pow(2))  # (..., 1, 1, ard); ard is 1 or d
            # Broadcast per-dim variances from ard (shared: 1, or ARD: d) to d.
            D = D.squeeze(-2).squeeze(-2).expand(*batch_shape, d)  # (*batch, d)
            grad = D.unsqueeze(-2).expand(*batch_shape, n1, d)  # (*batch, n1, d)
            # grouped [value(n1), grad dim-major (d*n1)] then interleave
            k_diag = torch.cat(
                [value, grad.transpose(-1, -2).reshape(*batch_shape, n1 * d)], dim=-1
            )
            pi = _shuffle_index(n1, d, x1.device)
            return k_diag[..., pi]

        K11, g, D = self._terms(x1, x2)
        vg = self._value_grad_block(K11, g)
        # grad-value block: cov(df_i/dx1_m, f_j) = K * g_m ; rows grouped m-major
        gv = (K11.unsqueeze(-1) * g).movedim(-1, -3).reshape(*batch_shape, n1 * d, n2)
        hess = self._grad_grad_block(K11, g, D)

        # Every quadrant below is written, so no need to zero-initialize.
        K = torch.empty(*batch_shape, n1 * (d + 1), n2 * (d + 1), device=x1.device, dtype=x1.dtype)
        K[..., :n1, :n2] = K11
        K[..., :n1, n2:] = vg
        K[..., n1:, :n2] = gv
        K[..., n1:, n2:] = hess

        if n1 == n2 and torch.equal(x1, x2):
            K = 0.5 * (K + K.transpose(-1, -2))

        pi1 = _shuffle_index(n1, d, x1.device)
        pi2 = _shuffle_index(n2, d, x1.device)
        return K[..., pi1, :][..., :, pi2]

    def num_outputs_per_input(self, x1, x2):
        return x1.size(-1) + 1
