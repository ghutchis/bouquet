"""Dihedral angle priors for PiBO-guided conformer optimization.

This module provides:
- Prior distributions for dihedral angles (univariate and bivariate)
- JSON loading for custom fitted priors

SMARTS-based type assignment lives in :mod:`bouquet.torsion_types` (torch-free).
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributions import Categorical, MixtureSameFamily, VonMises

from bouquet.config import DEFAULT_PRIOR_BACKGROUND_WEIGHT, DEFAULT_PRIOR_MAX_CONCENTRATION

# Re-exported (``X as X``) for callers that imported the SMARTS types from here.
from bouquet.torsion_types import BUILTIN_UNIVARIATE_SMARTS as BUILTIN_UNIVARIATE_SMARTS
from bouquet.torsion_types import BivariateAssignment as BivariateAssignment
from bouquet.torsion_types import BivariateSMARTS as BivariateSMARTS
from bouquet.torsion_types import BivariateTopology as BivariateTopology
from bouquet.torsion_types import DihedralPriorMatcher as DihedralPriorMatcher
from bouquet.torsion_types import PriorTypeId as PriorTypeId
from bouquet.torsion_types import UnivariateSMARTS as UnivariateSMARTS

if TYPE_CHECKING:
    from rdkit import Chem

logger = logging.getLogger(__name__)

# Library defaults for search priors; defined once in bouquet.config (the CLI uses
# the same values): kappa cap 50 (~8 deg basins, climbable by the acquisition
# optimizer; raw fits reach kappa ~ 1e4) and a 0.05 uniform background, which
# bounds the prior's dynamic range with a smooth floor instead of a hard clamp.
DEFAULT_MAX_CONCENTRATION: float = DEFAULT_PRIOR_MAX_CONCENTRATION
DEFAULT_BACKGROUND_WEIGHT: float = DEFAULT_PRIOR_BACKGROUND_WEIGHT


def _try_int(value: Any) -> PriorTypeId:
    """Convert to int if possible, otherwise return as-is."""
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return value


# ============================================================================
# Built-in Prior Definitions (Generic Fallbacks)
# ============================================================================

BUILTIN_UNIVARIATE_PRIORS: dict[PriorTypeId, dict[str, Any]] = {
    # Generic patterns - these serve as fallbacks
    "sp3_sp3": {
        "description": "Generic sp3-sp3 single bond (gauche/anti)",
        "means_deg": [60.0, 180.0, 300.0],
        "concentrations": [5.0, 6.0, 5.0],
        "weights": [0.28, 0.44, 0.28],
    },
    "sp3_sp2": {
        "description": "sp3-sp2 bond (eclipsed/anti)",
        "means_deg": [0.0, 180.0],
        "concentrations": [4.0, 4.0],
        "weights": [0.5, 0.5],
    },
    "uniform": {
        "description": "No angular preference (uniform)",
        "means_deg": [],
        "concentrations": [],
        "weights": [],
    },
}


# ============================================================================
# Bivariate Von Mises Mixture
# ============================================================================


def _log_cosine_normalizer(
    kappa1: Tensor, kappa2: Tensor, corr: Tensor, n_grid: int = 360
) -> Tensor:
    """log Z of exp(k1 cos d1 + k2 cos d2 + corr cos(d1 - d2)) over the torus.

    A periodic rectangle-rule sum, which converges exponentially for smooth
    periodic integrands: at 1 degree the narrowest component allowed by a kappa
    cap of 500 (width ~2 degrees) is resolved to ~e^-60. (The Bessel series
    4 pi^2 sum_r I_r(k1) I_r(k2) I_r(corr) is exact on paper but alternates for
    corr < 0 and cancels catastrophically at these concentrations.)
    Vectorised over components; only used outside the acquisition loop.
    """
    theta = torch.arange(n_grid, dtype=torch.float64) * (2.0 * math.pi / n_grid)
    c, s = torch.cos(theta), torch.sin(theta)
    log_da = 2.0 * math.log(2.0 * math.pi / n_grid)
    out = []
    for k1, k2, lam in zip(kappa1.tolist(), kappa2.tolist(), corr.tolist()):
        S = (
            k1 * c[:, None]
            + k2 * c[None, :]
            + lam * (c[:, None] * c[None, :] + s[:, None] * s[None, :])
        )
        out.append(torch.logsumexp(S.reshape(-1), dim=0) + log_da)
    return torch.stack(out) if out else torch.zeros(0, dtype=torch.float64)


class BivariateVonMisesMixture(nn.Module):
    """Mixture of bivariate von Mises distributions for correlated angles.

    ``log_prob`` is UNNORMALISED: it adds ``log w_k`` straight to each
    component's cosine term, so ``w_k`` is the mixture proportion divided by the
    component's normaliser. With concentrations near 500 that normaliser is
    ~e^1000 and sharp components' ``w_k`` underflow float64 to 0 -- silently
    deleting them. Fitted files therefore carry exact ``log_weights``, which take
    precedence over ``weights`` when given.
    """

    def __init__(
        self,
        components: list[dict[str, float]],
        weights: list[float] | None = None,
        max_concentration: float | None = None,
        log_weights: list[float] | None = None,
    ):
        super().__init__()

        if log_weights is not None:
            lw = torch.tensor(log_weights, dtype=torch.float64)
            # -inf is a legitimate zero-mass component; NaN or +inf is a broken file.
            if (
                len(lw) != len(components)
                or torch.isnan(lw).any()
                or torch.isposinf(lw).any()
                or not torch.isfinite(lw).any()
            ):
                raise ValueError(
                    "log_weights needs one entry per component, no NaN or +inf, "
                    "and at least one finite value"
                )
            lw = lw - torch.logsumexp(lw, dim=0)
            weights_t = torch.exp(lw)  # may underflow; log_weights is authoritative
        else:
            if weights is None:
                raise ValueError("BivariateVonMisesMixture needs weights or log_weights")
            weights_t = torch.tensor(weights, dtype=torch.float64)
            if weights_t.sum() == 0:
                raise ValueError("Weights must sum to a non-zero value")
            weights_t = weights_t / weights_t.sum()
            lw = torch.log(weights_t)
        self.register_buffer("weights", weights_t)
        self.register_buffer("log_weights", lw)

        mu1 = [math.radians(c["mu1_deg"]) for c in components]
        mu2 = [math.radians(c["mu2_deg"]) for c in components]
        k1 = torch.tensor([c["kappa1"] for c in components], dtype=torch.float64)
        k2 = torch.tensor([c["kappa2"] for c in components], dtype=torch.float64)
        corr_t = torch.tensor([c.get("correlation", 0.0) for c in components], dtype=torch.float64)

        # Cap concentrations so a near-delta histogram fit becomes a usable, smooth
        # *search* prior. See DihedralPriorModule.max_concentration for rationale.
        if max_concentration is not None:
            k1 = k1.clamp(max=max_concentration)
            k2 = k2.clamp(max=max_concentration)
            # The correlation is a concentration along the (phi - psi) diagonal;
            # left unclamped it can be a near-delta ridge whatever kappa is.
            corr_t = corr_t.clamp(min=-max_concentration, max=max_concentration)

        self.register_buffer("mu1", torch.tensor(mu1, dtype=torch.float64))
        self.register_buffer("mu2", torch.tensor(mu2, dtype=torch.float64))
        self.register_buffer("kappa1", k1)
        self.register_buffer("kappa2", k2)
        self.register_buffer("correlation", corr_t)

    def mixture_proportions(self) -> Tensor:
        """Normalised share of probability mass in each component (pi_k).

        Not ``weights``: those are pi_k / Z_k in the unnormalised form, which
        ranks a flat background far above every sharp peak.
        """
        log_z = _log_cosine_normalizer(self.kappa1, self.kappa2, self.correlation)
        log_pi = self.log_weights + log_z.to(self.log_weights.device)
        return torch.softmax(log_pi, dim=0)

    def log_prob(self, phi: Tensor, psi: Tensor) -> Tensor:
        """Compute log probability (unnormalized)."""
        phi_exp = phi.unsqueeze(-1)
        psi_exp = psi.unsqueeze(-1)

        d_phi = phi_exp - self.mu1
        d_psi = psi_exp - self.mu2

        # use the cosine form, e.g.
        # BOKEI - https://doi.org/10.1039/C9CP06688H
        component_log_probs = (
            self.kappa1 * torch.cos(d_phi)
            + self.kappa2 * torch.cos(d_psi)
            + self.correlation * torch.cos(d_phi - d_psi)
        )

        return torch.logsumexp(component_log_probs + self.log_weights, dim=-1)


# ============================================================================
# Prior Registry
# ============================================================================


T = TypeVar("T")


def remap_dims(mapping: dict[int, T] | None, indices: Sequence[int]) -> dict[int, T] | None:
    """Restrict a ``{dihedral_index: value}`` map to ``indices``, renumbered
    ``0..len(indices)-1`` in ``indices`` order (``None`` passes through)."""
    if mapping is None:
        return None
    return {new: mapping[old] for new, old in enumerate(indices) if old in mapping}


class DihedralPriorModule(nn.Module):
    """
    Combined prior module for PiBO optimization.

    Supports both independent (1D) and correlated (2D) dihedral priors.

    Usage with PiBO (forward returns a LOG probability, so pair it with a
    log-scale acquisition and log=True):
        prior_module = DihedralPriorModule(...)
        pibo_acqf = PriorGuidedAcquisitionFunction(
            acq_function=LogExpectedImprovement(...),
            prior_module=prior_module,
            log=True,
            prior_exponent=0.5,
        )
    """

    def __init__(
        self,
        dim: int,
        univariate_assignments: dict[int, PriorTypeId],
        bivariate_assignments: dict[tuple[int, int], PriorTypeId | BivariateAssignment],
        univariate_priors: dict[PriorTypeId, dict],
        bivariate_priors: dict[PriorTypeId, dict],
        fallback_type: PriorTypeId = "sp3_sp3",
        input_in_degrees: bool = True,
        max_concentration: float | None = DEFAULT_MAX_CONCENTRATION,
        background_weight: float = DEFAULT_BACKGROUND_WEIGHT,
    ):
        """
        Args:
            dim: Number of dihedral dimensions
            univariate_assignments: {dim_index: prior_type_id}
            bivariate_assignments: {(dim_i, dim_j): prior_type_id}
            univariate_priors: Prior type definitions for 1D
            bivariate_priors: Prior type definitions for 2D
            fallback_type: Default type for unassigned dimensions
            input_in_degrees: If True, input is in degrees [0, 360); else [0, 1]
            max_concentration: Upper bound applied to every von Mises concentration
                (kappa). Histogram fits can produce kappa ~ 1e4 (a ~0.5 deg-wide
                spike) for near-rigid bonds; as a PiBO *search* prior that collapses
                to a near-delta that is flat (and gradient-free) across virtually the
                entire domain, so the acquisition optimizer cannot follow it. Capping
                kappa turns each mode into a finite-width basin the optimizer can
                actually climb. ``None`` disables the cap (use the raw fitted values).
            background_weight: Weight ``w`` in [0, 1) of a uniform background mixed
                into each univariate factor: ``(1-w) * vonMises_mixture + w * U``,
                where ``U = 1/(2*pi)`` is the uniform density on the circle. This
                bounds the log-prob range a single mode can contribute (so the prior
                informs without dominating/trapping the search) and gives a smooth
                lower floor in place of the hard log-prob clamp. 0.0 disables it.
        """
        super().__init__()

        if not 0.0 <= background_weight < 1.0:
            raise ValueError("background_weight must be in [0, 1)")

        if max_concentration is not None and max_concentration <= 0:
            raise ValueError("max_concentration must be > 0 or None")

        self.dim = dim
        self.fallback_type = fallback_type
        self.input_in_degrees = input_in_degrees
        self.max_concentration = max_concentration
        self.background_weight = background_weight
        self.univariate_assignments = univariate_assignments
        # Values may be a bare prior id or a BivariateAssignment carrying the
        # terminal-atom offsets; normalise to (prior_id, offsets) once here so
        # forward() and peak_modes() do not each have to branch.
        self.bivariate_assignments = {
            dims: (a.prior_type if isinstance(a, BivariateAssignment) else a)
            for dims, a in bivariate_assignments.items()
        }
        self.bivariate_offsets: dict[tuple[int, int], tuple[float, float]] = {
            dims: (
                (a.offset1_deg, a.offset2_deg) if isinstance(a, BivariateAssignment) else (0.0, 0.0)
            )
            for dims, a in bivariate_assignments.items()
        }

        # Merge built-in with custom priors. There are no built-in bivariate
        # priors, but the dict still has to be stored: _build_bivariate and
        # describe() both read it, so without this any non-empty
        # bivariate_assignments raised AttributeError at construction.
        self.univariate_priors = {**BUILTIN_UNIVARIATE_PRIORS, **univariate_priors}
        self.bivariate_priors = dict(bivariate_priors)

        # Build distributions
        self._build_univariate()
        self._build_bivariate()

    @cached_property
    def bivariate_dims(self) -> set[int]:
        """Dimensions handled by bivariate priors."""
        return {d for pair in self.bivariate_assignments for d in pair}

    @cached_property
    def n_active_dims(self) -> int:
        """Number of dihedral dimensions carrying a non-uniform prior factor.

        A bivariate pair spans two dihedrals, so it counts as 2; a univariate
        dimension whose distribution is ``None`` (uniform) does not count.
        ``forward`` divides the summed log-prior by this so the joint log-prior is
        the *mean* over informative dihedrals rather than a sum (see ``forward``).
        """
        n_uni = sum(1 for dist in self.univariate_dists.values() if dist is not None)
        return n_uni + 2 * len(self.bivariate_dists)

    def subset(self, indices: Sequence[int]) -> DihedralPriorModule:
        """Return a new :class:`DihedralPriorModule` restricted to ``indices``.

        Remaps univariate assignments to ``0..len(indices)-1`` and keeps any
        bivariate pair whose two dimensions both lie in ``indices`` (preserving
        their angular offsets). Used by Stage 1 of ``--core-first`` so PiBO
        priors match the reduced core dihedral space.
        """
        old_to_new = {old: new for new, old in enumerate(indices)}
        uni = remap_dims(self.univariate_assignments, indices)
        biv = {
            (old_to_new[d1], old_to_new[d2]): BivariateAssignment(
                ptype, *self.bivariate_offsets[(d1, d2)]
            )
            for (d1, d2), ptype in self.bivariate_assignments.items()
            if d1 in old_to_new and d2 in old_to_new
        }
        return DihedralPriorModule(
            dim=len(indices),
            univariate_assignments=uni,
            bivariate_assignments=biv,
            univariate_priors=self.univariate_priors,
            bivariate_priors=self.bivariate_priors,
            fallback_type=self.fallback_type,
            input_in_degrees=self.input_in_degrees,
            max_concentration=self.max_concentration,
            background_weight=self.background_weight,
        )

    def _build_univariate(self):
        """Build 1D von Mises mixture distributions."""
        self.univariate_dists: dict[int, MixtureSameFamily | None] = {
            d: self._create_univariate_dist(d)
            for d in range(self.dim)
            if d not in self.bivariate_dims
        }

    def _create_univariate_dist(self, d: int) -> MixtureSameFamily | None:
        """Create a univariate von Mises distribution for a dimension."""
        type_id = self.univariate_assignments.get(d, self.fallback_type)
        type_def = self.univariate_priors.get(type_id)

        if type_def is None:
            logger.warning(f"Unknown prior type '{type_id}' for dim {d}, using fallback")
            type_def = self.univariate_priors[self.fallback_type]

        if not type_def.get("means_deg"):
            return None  # Uniform

        means = torch.tensor([math.radians(m) for m in type_def["means_deg"]], dtype=torch.float64)
        concs = torch.tensor(type_def["concentrations"], dtype=torch.float64)
        if self.max_concentration is not None:
            concs = concs.clamp(max=self.max_concentration)
        weights = torch.tensor(type_def["weights"], dtype=torch.float64)
        if weights.sum() == 0:
            raise ValueError(f"Weights must sum to a non-zero value for dim {d}")
        weights = weights / weights.sum()

        # Always return MixtureSameFamily for consistency
        return MixtureSameFamily(Categorical(weights), VonMises(means, concs))

    def _build_bivariate(self):
        """Build 2D bivariate von Mises distributions."""
        self.bivariate_dists: dict[tuple[int, int], BivariateVonMisesMixture] = {}
        # Register as a ModuleDict too so .to(device) moves bivariate buffers.
        self._bivariate_modules = nn.ModuleDict()

        for (d1, d2), type_id in self.bivariate_assignments.items():
            type_def = self.bivariate_priors.get(type_id)

            if type_def is None:
                logger.warning(f"Unknown bivariate type '{type_id}' for dims ({d1}, {d2})")
                continue

            mod = BivariateVonMisesMixture(
                components=type_def["components"],
                weights=type_def.get("weights"),
                max_concentration=self.max_concentration,
                log_weights=type_def.get("log_weights"),
            )
            self.bivariate_dists[(d1, d2)] = mod
            self._bivariate_modules[f"{d1}_{d2}"] = mod

    def _to_radians(self, x: Tensor) -> Tensor:
        """Convert a dihedral value to radians, wrapped to [-π, π).

        The input is the *dihedral angle itself* -- the same value that is handed
        to ``set_dihedral`` when the geometry is built -- so 0 in must map to 0
        radians. The component means are stored as ``math.radians(mu)``, unshifted,
        so any offset here would score every mode away from where it is declared
        (a half-turn shift puts sp3_sp3 gauche minima on eclipsed positions) and
        make ``forward`` disagree with ``peak_modes``, which reports ``degrees(mu)``.
        """
        if self.input_in_degrees:
            # Input is [0, 360) degrees
            theta = x * (math.pi / 180.0)
        else:
            # Input is [0, 1) normalized
            theta = x * (2.0 * math.pi)
        # Only cosine differences are used downstream, so wrapping is cosmetic --
        # but it keeps the documented range honest.
        return torch.remainder(theta + math.pi, 2.0 * math.pi) - math.pi

    def _representatives(self, X: Tensor, d: int, orders) -> Tensor:
        """Full-turn representatives of dim ``d``, shape (..., q, m_d).

        Without ``orders`` (or for an order-1 rotor) X is already the full-turn angle
        and there is a single representative. For a symmetry-folded ``u`` in one
        irreducible period, the m physically equivalent full-turn angles are
        ``(u + k) / m`` for ``k = 0..m-1`` (in the module's input units).
        """
        x = X[..., d].unsqueeze(-1)
        m = 1 if orders is None else int(orders[d])
        if m <= 1:
            return x
        full_turn = 360.0 if self.input_in_degrees else 1.0
        k = torch.arange(m, dtype=X.dtype, device=X.device) * full_turn
        return (x + k) / m

    def forward(self, X: Tensor, symmetry_orders: Sequence[int] | None = None) -> Tensor:
        """
        Compute the LOG probability of X under the prior.

        This is paired with ``PriorGuidedAcquisitionFunction(..., log=True)`` and a
        log-scale base acquisition (``LogExpectedImprovement``). In that mode
        botorch forms the PiBO objective additively:

            weighted_af = logEI(X) + prior_exponent * log_prior(X)

        which is the correct PiBO formula (Hvarfner 2022). Returning a *probability*
        here instead (and using ``log=False``) would multiply a log-scale, almost
        always negative ``logEI`` by ``prior**exponent``, which inverts the prior's
        influence and steers the search away from the prior's own modes.

        Args:
            X: Shape (..., q, dim) - dihedral values
            symmetry_orders: Optional per-dihedral symmetry order ``m_d``. When
                given, ``X[..., d]`` is a symmetry-folded coordinate covering one
                irreducible period (``360 / m_d`` degrees), and each factor scores
                the MEAN density over all ``m_d`` equivalent full-turn angles (all
                ``m_d1 * m_d2`` angle pairs jointly for a bivariate factor, which
                keeps its fitted correlation), so equivalent angles -- including the
                period boundaries u=0 and u=1 -- score identically. Order-1
                dihedrals are unchanged.

        The per-dihedral log-densities are *averaged*, not summed: the joint
        log-prior is ``mean_d log p_d(x_d)`` over the informative dihedrals
        (``n_active_dims``). A summed prior grows like O(dim), so under the additive
        PiBO objective it swamps ``logEI`` on larger molecules and freezes the search
        at the prior's joint mode; averaging keeps the prior's magnitude -- and hence
        ``prior_exponent``'s strength-vs-data tradeoff -- invariant to dimensionality.

        Returns:
            Mean log probability (unnormalized), shape (..., q). With
            ``background_weight == 0`` the (averaged) far field is clamped at -20;
            with a background the uniform component provides the (smooth) lower floor.
        """
        log_prob = torch.zeros(X.shape[:-1], dtype=X.dtype, device=X.device)

        # Each univariate factor is a normalized circular density, so we can mix in
        # a uniform background per-dimension: log[(1-w)*vM(theta) + w/(2*pi)].
        w_bg = self.background_weight
        if w_bg > 0.0:
            log_uniform = -math.log(2.0 * math.pi)  # uniform density on the circle
            log_one_minus_w = math.log(1.0 - w_bg)
            log_w = math.log(w_bg)

        # Univariate contributions
        for d, dist in self.univariate_dists.items():
            if dist is None:
                continue
            reps = self._representatives(X, d, symmetry_orders)
            angle = self._to_radians(reps)
            # Move univariate distribution tensors lazily if X lives on another device (e.g. CUDA).
            if dist.component_distribution.loc.device != angle.device:
                dist = MixtureSameFamily(
                    Categorical(dist.mixture_distribution.probs.to(angle.device)),
                    VonMises(
                        dist.component_distribution.loc.to(angle.device),
                        dist.component_distribution.concentration.to(angle.device),
                    ),
                )
                self.univariate_dists[d] = dist
            vm_lp = dist.log_prob(angle)
            if w_bg > 0.0:
                bg_lp = torch.full_like(vm_lp, log_w + log_uniform)
                vm_lp = torch.logaddexp(log_one_minus_w + vm_lp, bg_lp)
            # Mean density over the equivalent representatives (exactly vm_lp for m=1).
            vm_lp = torch.logsumexp(vm_lp, dim=-1) - math.log(reps.shape[-1])
            log_prob = log_prob + vm_lp

        # Bivariate contributions. These factors are *unnormalized*, so the uniform
        # background (which needs a normalized density to mix against) is not applied
        # to them. NOTE: with a background weight > 0 the function returns before the
        # -20 clamp below, so bivariate terms then have no floor beyond their cosine
        # form's own lower bound.
        for (d1, d2), dist in self.bivariate_dists.items():
            # The prior was fitted on the SMARTS pattern's own quartets; subtract
            # the constant offset (stored in degrees) AFTER converting X to radians
            # so both input_in_degrees=True and input_in_degrees=False shift identically.
            if dist.mu1.device != X.device:
                dist.to(X.device)
            off1, off2 = self.bivariate_offsets.get((d1, d2), (0.0, 0.0))
            reps1 = self._representatives(X, d1, symmetry_orders)  # (..., q, m1)
            reps2 = self._representatives(X, d2, symmetry_orders)  # (..., q, m2)
            # Every (k1, k2) combination jointly, so the fitted correlation holds.
            angle1 = (self._to_radians(reps1) - math.radians(off1)).unsqueeze(-1)
            angle2 = (self._to_radians(reps2) - math.radians(off2)).unsqueeze(-2)
            pair_lp = dist.log_prob(angle1, angle2).flatten(-2)  # (..., q, m1*m2)
            log_prob = log_prob + (torch.logsumexp(pair_lp, dim=-1) - math.log(pair_lp.shape[-1]))

        # Average over informative dihedrals (mean, not sum) so the prior's
        # magnitude is O(1) in dim. n_active_dims == 0 means an all-uniform prior
        # (no preference anywhere); leave log_prob at its zero init.
        if self.n_active_dims > 0:
            log_prob = log_prob / self.n_active_dims

        if w_bg > 0.0:
            # The per-dimension uniform background already bounds log_prob from
            # below (>= log(w/(2*pi))), so no hard clamp is needed -- clamping here
            # would flatten the smooth background floor back to a dead region.
            return log_prob
        # No background: clamp the floor so a candidate far from every prior mode
        # incurs a bounded penalty (still carrying a gradient) instead of -inf.
        return torch.clamp(log_prob, min=-20.0)

    def peak_modes(
        self,
    ) -> tuple[
        list[tuple[tuple[int, ...], list[tuple[tuple[float, ...], float]]]],
        list[int],
    ]:
        """Per-axis peak locations, for seeding initial points from the prior.

        A univariate dihedral is one axis; a correlated bivariate pair is a
        single *joint* axis, so taking the product over axes does not break the
        correlation between the paired dihedrals.

        Returns:
            ``(axes, uniform_dims)`` where:

            - ``axes`` is a list of ``(dims, candidates)``. ``dims`` is a tuple
              of dihedral indices (length 1 for a univariate axis, 2 for a
              bivariate pair). ``candidates`` is a list of
              ``(values_deg, weight)``: one mode of that axis, with
              ``values_deg`` aligned to ``dims`` (degrees in [0, 360)) and
              ``weight`` the normalized mixture weight.
            - ``uniform_dims`` lists dihedral indices with no angular preference
              (a uniform prior); callers should leave these to the optimizer.
        """
        axes: list[tuple[tuple[int, ...], list[tuple[tuple[float, ...], float]]]] = []
        uniform_dims: list[int] = []

        # Univariate axes (one dim each); a None distribution is uniform (no peaks).
        for d, dist in self.univariate_dists.items():
            if dist is None:
                uniform_dims.append(d)
                continue
            locs = dist.component_distribution.loc.detach().cpu().numpy()
            probs = dist.mixture_distribution.probs.detach().cpu().numpy()
            candidates = [
                ((float(math.degrees(loc) % 360.0),), float(w)) for loc, w in zip(locs, probs)
            ]
            axes.append(((d,), candidates))

        # Bivariate axes: a correlated pair is one joint axis of (mu1, mu2) peaks.
        for (d1, d2), dist in self.bivariate_dists.items():
            mu1 = dist.mu1.detach().cpu().numpy()
            mu2 = dist.mu2.detach().cpu().numpy()
            # Rank by mixture proportion, not the unnormalised weights (which
            # would put the flat background first), and drop components with no
            # angular preference at all. A correlation-only component has no
            # marginal peak but does prefer phi - psi = mu1 - mu2, and (mu1, mu2)
            # lies on that ridge, so it keeps its joint seed.
            probs = dist.mixture_proportions().detach().cpu().numpy()
            peaked = (
                ((dist.kappa1 > 1e-6) | (dist.kappa2 > 1e-6) | (dist.correlation.abs() > 1e-6))
                .detach()
                .cpu()
                .numpy()
            )
            total = float(probs[peaked].sum())
            if total <= 0.0:
                uniform_dims.extend([d1, d2])
                continue
            # Peaks are reported in X's frame, so the offset that forward()
            # subtracts has to be added back here -- otherwise seeding and
            # scoring would disagree.
            off1, off2 = self.bivariate_offsets.get((d1, d2), (0.0, 0.0))
            candidates = [
                (
                    (
                        float((math.degrees(m1) + off1) % 360.0),
                        float((math.degrees(m2) + off2) % 360.0),
                    ),
                    float(w) / total,
                )
                for m1, m2, w, keep in zip(mu1, mu2, probs, peaked)
                if keep
            ]
            axes.append(((d1, d2), candidates))

        return axes, uniform_dims

    def describe(self) -> str:
        """Human-readable description of assignments."""
        lines = [f"DihedralPriorModule (dim={self.dim})"]

        if self.bivariate_assignments:
            lines.append("\nCorrelated pairs (2D):")
            for (d1, d2), type_id in self.bivariate_assignments.items():
                desc = self.bivariate_priors.get(type_id, {}).get("description", "")
                lines.append(f"  ({d1}, {d2}): {type_id} - {desc}")

        lines.append("\nIndependent dihedrals (1D):")
        for d in range(self.dim):
            if d in self.bivariate_dims:
                continue
            type_id = self.univariate_assignments.get(d, self.fallback_type)
            is_fb = d not in self.univariate_assignments
            desc = self.univariate_priors.get(type_id, {}).get("description", "")
            fb_str = " (fallback)" if is_fb else ""
            lines.append(f"  {d}: {type_id}{fb_str} - {desc}")

        return "\n".join(lines)


# ============================================================================
# JSON Loading
# ============================================================================


# Fitted-parameter fields carried from a priors JSON entry, per prior kind.
_PRIOR_FIELDS = {
    "univariate": ("means_deg", "concentrations", "weights"),
    "bivariate": ("components", "weights"),
}


def _load_prior_json(filepath: str | Path, kind: str) -> dict[str, Any]:
    """Shared reader for :func:`load_univariate_priors_from_json` and
    :func:`load_bivariate_priors_from_json` (``kind`` selects which)."""
    filepath = Path(filepath)
    with filepath.open("r") as f:
        data = json.load(f)

    result: dict[str, Any] = {"priors": {}, "smarts": []}
    for type_id, defn in data.items():
        type_key = _try_int(type_id)
        description = defn.get("description", "")
        smarts = defn.get("smarts")
        if smarts:
            if kind == "univariate":
                pattern = UnivariateSMARTS(
                    smarts=smarts, prior_type=type_key, description=description, priority=50
                )
            else:
                pattern = BivariateSMARTS(
                    smarts=smarts,
                    prior_type=type_key,
                    topology=BivariateTopology(defn.get("topology", "adjacent")),
                    description=description,
                    priority=50,
                )
            result["smarts"].append(pattern)
        # The prior definition, without the SMARTS, for the prior module.
        result["priors"][type_key] = {
            "description": description,
            **{field: defn.get(field, []) for field in _PRIOR_FIELDS[kind]},
        }
        # Patterns the fitter judged indistinguishable from a built-in generic carry
        # only "generic_type"; without resolving it they had no means and silently
        # became uniform priors.
        generic = defn.get("generic_type")
        if kind == "univariate" and generic is not None and not defn.get("means_deg"):
            if generic in BUILTIN_UNIVARIATE_PRIORS:
                builtin = BUILTIN_UNIVARIATE_PRIORS[generic]
                for field in _PRIOR_FIELDS["univariate"]:
                    result["priors"][type_key][field] = list(builtin[field])
            else:
                logger.warning(
                    f"Prior {type_id} in {filepath}: unknown generic_type {generic!r}; "
                    "treating it as uniform"
                )
        # Exact log-space weights (see BivariateVonMisesMixture); preferred when present.
        if defn.get("log_weights") is not None:
            result["priors"][type_key]["log_weights"] = defn["log_weights"]

    logger.info(
        f"Loaded {len(result['priors'])} {kind} priors with "
        f"{len(result['smarts'])} SMARTS patterns from {filepath}"
    )
    return result


def load_univariate_priors_from_json(filepath: str | Path) -> dict[str, Any]:
    """Load univariate prior definitions from a JSON file.

    Expected format::

        {"type_id": {"smarts": "[*:1]~[CX4:2]!@[n:3]~[*:4]", "description": "...",
                     "means_deg": [...], "concentrations": [...], "weights": [...]}, ...}

    Returns ``{"priors": {type_id: fit parameters}, "smarts": [UnivariateSMARTS]}``.
    """
    return _load_prior_json(filepath, "univariate")


def load_bivariate_priors_from_json(filepath: str | Path) -> dict[str, Any]:
    """Load bivariate prior definitions from a JSON file.

    Expected format::

        {"type_id": {"smarts": "[CX4:1]-[CX4:2]-[CX4:3]-[CX4:4]-[CX4:5]",
                     "topology": "adjacent", "description": "...",
                     "components": [{"mu1_deg": ..., "mu2_deg": ..., "kappa1": ...,
                                     "kappa2": ..., "correlation": ...}, ...],
                     "weights": [...]}, ...}

    Returns ``{"priors": {type_id: fit parameters}, "smarts": [BivariateSMARTS]}``.
    """
    return _load_prior_json(filepath, "bivariate")


def create_prior_module(
    mol: Chem.Mol,
    dihedrals: list[tuple[int, int, int, int]],
    univariate_file: str | Path | None = None,
    bivariate_file: str | Path | None = None,
    fallback_type: PriorTypeId = "sp3_sp3",
    max_concentration: float | None = DEFAULT_MAX_CONCENTRATION,
    background_weight: float = DEFAULT_BACKGROUND_WEIGHT,
) -> DihedralPriorModule:
    """
    Create a DihedralPriorModule for a molecule.

    Args:
        mol: RDKit molecule
        dihedrals: List of dihedral atom tuples (from detect_dihedrals)
        univariate_file: Optional JSON file with univariate priors
        bivariate_file: Optional JSON file with bivariate priors
        fallback_type: Default prior type for unmatched dihedrals
        max_concentration: Cap on von Mises concentration (kappa); see
            DihedralPriorModule. ``None`` disables the cap.
        background_weight: Uniform background weight mixed into each univariate
            prior; see DihedralPriorModule. 0.0 disables it.

    Returns:
        Configured DihedralPriorModule
    """
    # Load custom priors if provided
    univariate_priors = {}
    bivariate_priors = {}
    custom_uni_smarts = []
    custom_bi_smarts = []

    if univariate_file is not None:
        loaded = load_univariate_priors_from_json(univariate_file)
        univariate_priors = loaded["priors"]
        custom_uni_smarts = loaded["smarts"]

    if bivariate_file is not None:
        loaded = load_bivariate_priors_from_json(bivariate_file)
        bivariate_priors = loaded["priors"]
        custom_bi_smarts = loaded["smarts"]

    # Combine built-in and custom SMARTS
    all_uni_smarts = BUILTIN_UNIVARIATE_SMARTS + custom_uni_smarts

    # Match patterns to dihedrals
    matcher = DihedralPriorMatcher(all_uni_smarts, custom_bi_smarts)
    univariate_assignments, bivariate_assignments = matcher.assign_all(mol, dihedrals)

    logger.info(
        f"Assigned {len(univariate_assignments)} univariate, "
        f"{len(bivariate_assignments)} bivariate priors to {len(dihedrals)} dihedrals"
    )

    return DihedralPriorModule(
        dim=len(dihedrals),
        univariate_assignments=univariate_assignments,
        bivariate_assignments=bivariate_assignments,
        univariate_priors=univariate_priors,
        bivariate_priors=bivariate_priors,
        fallback_type=fallback_type,
        input_in_degrees=False,  # PiBO operates in [0,1] normalized space
        max_concentration=max_concentration,
        background_weight=background_weight,
    )
