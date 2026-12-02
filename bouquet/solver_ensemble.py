"""Boltzmann-ensemble selection, harvest, and active level-set exploration.

The stateful orchestration around the state-free primitives in
:mod:`bouquet.ensemble`:

* passive harvest -- select observed conformers by GP posterior inclusion
  probability, tightly optimize, dedup, and Boltzmann-weight
  (:func:`_perform_ensemble_relaxation`);
* active exploration -- drive a level-set / boundary acquisition to push the
  low-energy manifold outward and discover new basins before the harvest reads the
  enriched ``state`` (:func:`_perform_ensemble_exploration`).

Runs after the main loop; enriches an :class:`bouquet.solver.OptimizationState`.
"""

from __future__ import annotations

# See bouquet/__init__.py for the lazy-import rationale.
__lazy_modules__ = [
    "numpy",
    "torch",
    "botorch.optim",
    "botorch.models",
    "botorch.models.transforms.outcome",
]

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize

from bouquet.assess import _reset_calculators, relax_structure
from bouquet.config import (
    ENSEMBLE_BASIN_DEG,
    ENSEMBLE_BOUNDARY_HI_KCAL,
    ENSEMBLE_BOUNDARY_KAPPA,
    ENSEMBLE_BOUNDARY_LO_KCAL,
    ENSEMBLE_ENERGY_TOL_KCAL,
    ENSEMBLE_EXPLORE_KCAL,
    ENSEMBLE_P_THRESHOLD,
    ENSEMBLE_RMSD_THRESHOLD,
    ENSEMBLE_SATURATION_ITERS,
    ENSEMBLE_SIGMA_FLOOR_KCAL,
    ENSEMBLE_SIGMA_STOP_KCAL,
    ENSEMBLE_TEMPERATURE,
    ENSEMBLE_WINDOW_KCAL,
    FAILURE_ENERGY_EV,
    KCAL_TO_EV,
    ROTAMER_POLISH_ENSEMBLE_MEMBERS,
    ROTAMER_POLISH_MIN_GAIN_KCAL,
    RunOptions,
)
from bouquet.ensemble import (
    _boltzmann_weights,
    _BoundaryAcquisition,
    _dedup,
    _exploration_plan,
    _LevelSetAcquisition,
    _periodic_min_dist,
    _resolve_ensemble_budget,
    _rmsd,
)
from bouquet.setup import DihedralInfo, geometry_bond_set
from bouquet.surrogate import (
    _FEASIBLE_MAX_CHUNKS,
    _cert_sobol_pool,
    _deg_to_unit,
    _fit_value_gp,
    _optimize_acqf_clash_free,
    _periodic_covar_module,
    _suppress_fit_warnings,
)

if TYPE_CHECKING:
    from bouquet.solver import OptimizationState

logger = logging.getLogger(__name__)


def _state_periods(
    state: OptimizationState, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor | float, np.ndarray | float]:
    """Per-dihedral irreducible periods in degrees (torch + numpy), or scalar 360.0."""
    orders = getattr(state, "symmetry_orders", None)
    if orders is not None and any(m > 1 for m in orders):
        p_np = 360.0 / np.asarray(orders, dtype=float)
        p_t = torch.as_tensor(p_np, dtype=dtype, device=device)
        return p_t, p_np
    return 360.0, 360.0


def _build_selection_gp(
    train_X_deg: torch.Tensor,
    train_y_eV: torch.Tensor,
    periods_deg: torch.Tensor | float = 360.0,
    symmetry_orders: Sequence[int] | None = None,
) -> SingleTaskGP:
    """Fit a GP for ensemble selection.

    Reuses the acquisition GP's kernel and symmetry-reduced [0, 1] input
    normalization, but fits energies in their natural (minimization) sense with
    a ``Standardize`` outcome transform, so the posterior is returned directly
    in eV (relative energies).
    """
    train_x = _deg_to_unit(train_X_deg, periods_deg)
    train_y = train_y_eV.clone().unsqueeze(-1)  # (n, 1), eV, lower = better
    return _fit_value_gp(
        train_x,
        train_y,
        covar_module=_periodic_covar_module(train_x.shape[1], symmetry_orders=symmetry_orders),
        outcome_transform=Standardize(m=1),
    )


def _select_ensemble_candidates(
    state: OptimizationState,
    window_eV: float,
    p_threshold: float,
    sigma_floor_eV: float,
    failure_energy_eV: float,
) -> list[tuple[np.ndarray, Atoms]]:
    """Select observed conformers to tightly optimize, ordered by predicted energy.

    A conformer ``i`` is included iff EITHER

    * its own observed energy is already within the window
      (``E_i <= E_min + window``), or
    * its GP posterior gives ``P(E_i <= E_min + window) >= p_threshold``.

    The first (observed-energy) clause is exact and guarantees no known-good
    conformer is discarded: the candidates are all *observed* points, whose
    energies we measured, and the subsequent tight optimization is unconstrained,
    so it can only *lower* the energy -- a point at or below the window now is
    certainly in-window after tight-opt. The GP clause only *adds* speculative
    candidates whose posterior is uncertain; it must never *remove* an observed
    in-window point, since the GP (smoothing + likelihood noise) regresses sharp
    minima upward and the observed energies are the higher, constrained-relaxation
    values -- both of which would otherwise drop genuine low-energy basins,
    especially when the observed set is large (e.g. seeded from an RDKit pool).
    The posterior sigma supplies a per-candidate, data-driven buffer for the GP
    clause: tight where the surface is well sampled, wide where it is sparse. No
    candidate cap is applied.
    """
    assert len(state.observed_atoms) == state.observed_energies.shape[0], (
        "observed_atoms is misaligned with observed_energies"
    )

    energies = state.observed_energies
    coords = state.observed_coords

    # Drop failed evaluations BEFORE fitting (the ~1000 eV sentinel wrecks the GP).
    valid = energies < failure_energy_eV
    idx = torch.nonzero(valid, as_tuple=False).flatten()
    if idx.numel() == 0:
        logger.warning("No valid observations for ensemble selection.")
        return []
    e = energies[idx]
    x = coords[idx]

    # Fit selection GP and evaluate the posterior at the observed coordinates.
    periods_t, _ = _state_periods(state, x.dtype, x.device)
    if idx.numel() < 3:
        # Too few points for a meaningful posterior: fall back to a flat window.
        mu, sigma = e, torch.full_like(e, sigma_floor_eV)
    else:
        with _suppress_fit_warnings():
            gp = _build_selection_gp(
                x,
                e,
                periods_deg=periods_t,
                symmetry_orders=getattr(state, "symmetry_orders", None),
            )
            gp.eval()
            xq = _deg_to_unit(x, periods_t)
            with torch.no_grad():
                post = gp.posterior(xq)
        mu = post.mean.flatten()
        sigma = post.variance.clamp_min(0.0).sqrt().flatten()
    sigma = sigma.clamp_min(sigma_floor_eV)

    # Inclusion = observed-in-window (exact) OR probabilistic GP inclusion.
    e_min = e.min()
    keep_obs = e <= e_min + window_eV
    z = (e_min + window_eV - mu) / sigma
    keep_gp = torch.special.ndtr(z) >= p_threshold  # standard-normal CDF
    keep = keep_obs | keep_gp

    # Map survivors back to global indices, ordered by the best available energy
    # estimate (observed vs predicted), so the cheapest-looking basins are tight-
    # optimized first. No cap on the number kept.
    order_key = torch.minimum(mu, e)
    sel_global = idx[keep][torch.argsort(order_key[keep])]

    logger.info(
        f"Ensemble selection: {sel_global.numel()} candidates "
        f"(from {idx.numel()} valid observations; "
        f"{int(keep_obs.sum())} observed-in-window, "
        f"{int((keep_gp & ~keep_obs).sum())} GP-only)."
    )
    return [(coords[i].cpu().numpy(), state.observed_atoms[i]) for i in sel_global.tolist()]


def _perform_ensemble_relaxation(
    state: OptimizationState,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relaxCalc: Calculator,
    extra_candidates: list[Atoms] | None = None,
    graft_candidates: list[Atoms] | None = None,
    graft_validator: Callable[[Atoms], str | None] | None = None,
) -> list[tuple[Atoms, float, float]]:
    """Select -> tight (unconstrained) optimize -> dedup -> Boltzmann weight.

    Returns ``[(atoms, relative_energy_eV, weight)]`` sorted by energy ascending,
    where ``relative_energy_eV`` is measured against the run's start energy.

    ``extra_candidates`` are full geometries (the initial ETKDG embeddings, and any
    ``--conformer-file`` structures) tight-optimized alongside the GP-selected
    observed points. They carry distinct RING PUCKERS -- which the BO loop can never
    reach, since it turns rotatable bonds only and every evaluated point inherits the
    single start structure's ring geometry -- so injecting their full geometries here
    (not their dihedral angles, which is all the BO path keeps) is the only way those
    ring conformations enter the ensemble. Unconstrained tight-opt keeps each in its
    own basin; the dedup below merges any that collapse together.

    ``graft_candidates`` (post-BO ring grafts) are optimized the same way, but each
    relaxed graft must also pass ``graft_validator`` (returns a rejection reason, or
    ``None`` to accept) -- e.g. connectivity vs. the start structure and retained
    stereochemistry, which the per-candidate pre/post bond check cannot see.

    TODO(longer-term): systematically enumerate ring conformers rather than relying
    on whatever ETKDG happened to embed -- see the ensemble ring-coverage plan.
    """
    window_eV = ENSEMBLE_WINDOW_KCAL * KCAL_TO_EV
    sigma_floor_eV = ENSEMBLE_SIGMA_FLOOR_KCAL * KCAL_TO_EV

    candidates = _select_ensemble_candidates(
        state,
        window_eV=window_eV,
        p_threshold=ENSEMBLE_P_THRESHOLD,
        sigma_floor_eV=sigma_floor_eV,
        failure_energy_eV=FAILURE_ENERGY_EV,
    )

    # GP-selected observed points (dihedral basins) + the seed full geometries (ring
    # puckers). Tight, UNCONSTRAINED optimization of each, then dedup + weight.
    extras = list(extra_candidates or [])
    grafts = list(graft_candidates or [])
    to_optimize = extras + grafts + [atoms for _, atoms in candidates]

    validate = None
    if grafts and graft_validator is not None:
        graft_range = range(len(extras), len(extras) + len(grafts))

        def validate(k: int, relaxed: Atoms) -> str | None:
            if k not in graft_range:
                return None
            reason = graft_validator(relaxed)
            return None if reason is None else f"ring graft {reason}"

    return tight_optimize_and_weight(
        to_optimize,
        calc,
        relaxCalc,
        state.start_energy,
        dihedrals=dihedrals,
        add_entry=state.add_entry,
        validate=validate,
    )


def tight_optimize_and_weight(
    to_optimize: list[Atoms],
    calc: Calculator,
    relaxCalc: Calculator,
    start_energy: float,
    dihedrals: list[DihedralInfo] | None = None,
    add_entry=None,
    validate: Callable[[int, Atoms], str | None] | None = None,
) -> list[tuple[Atoms, float, float]]:
    """Tight (unconstrained) optimize each candidate -> dedup -> Boltzmann weight.

    The shared tail of the ensemble path. Takes an explicit candidate list --
    GP-selected observed points plus seed geometries in the normal run, or (for a
    zero-rotor molecule, where the BO loop has nothing to search) just the seed ring
    puckers -- and returns ``[(atoms, relative_energy_eV, weight)]`` sorted by energy
    ascending, with energies relative to ``start_energy``. Candidates whose
    unconstrained relaxation exceeds the failure cutoff or changes connectivity are
    dropped. ``validate(k, relaxed)`` (if given) is an extra post-relaxation check on
    candidate ``k``: a non-``None`` return is the rejection reason and drops it.
    ``add_entry`` (if given) records each surviving optimum in the run state.

    Every dropped candidate resets the calculators, so a broken SCF solution from a
    failed or different-species relaxation cannot carry over into the next one
    (see :func:`bouquet.assess._reset_calculators`).
    """
    optimized: list[tuple[Atoms, float]] = []
    for k, atoms in enumerate(to_optimize):
        a = atoms.copy()
        a.set_constraint()  # remove any dihedral constraints
        bonds_before = geometry_bond_set(a)  # connectivity before unconstrained opt
        energy, a = relax_structure(a, calc, relaxCalc, steps=None)
        rel = energy - start_energy
        if rel >= FAILURE_ENERGY_EV:  # relative cutoff, as in candidate selection
            _reset_calculators(calc, relaxCalc)
            continue
        # A tight, unconstrained opt that formed/broke a bond is a different species,
        # not a conformer of the input candidate -- discard it (cf. the final-relax
        # connectivity guard in solver.py).
        if geometry_bond_set(a) != bonds_before:
            logger.info(
                f"Tight opt {k + 1}/{len(to_optimize)}: connectivity changed "
                f"(formed/broke a bond); discarding."
            )
            _reset_calculators(calc, relaxCalc)
            continue
        if validate is not None:
            reason = validate(k, a)
            if reason is not None:
                logger.info(f"Tight opt {k + 1}/{len(to_optimize)}: {reason}; discarding.")
                _reset_calculators(calc, relaxCalc)
                continue
        optimized.append((a, rel))
        if add_entry is not None:
            add_entry(np.array([d.get_angle(a) for d in (dihedrals or [])]), a, energy)
        logger.info(f"Tight opt {k + 1}/{len(to_optimize)}: E-E0 = {rel:12.6f} eV")

    return _dedup_window_weight(optimized)


def _dedup_window_weight(
    optimized: list[tuple[Atoms, float]],
) -> list[tuple[Atoms, float, float]]:
    """Dedup -> reporting window -> Boltzmann weights on tight-optimized minima.

    ``optimized`` is ``[(atoms, relative_energy_eV)]`` in any order; returns
    ``[(atoms, relative_energy_eV, weight)]`` sorted by energy ascending.
    """
    if not optimized:
        return []
    window_eV = ENSEMBLE_WINDOW_KCAL * KCAL_TO_EV
    e_tol_eV = ENSEMBLE_ENERGY_TOL_KCAL * KCAL_TO_EV

    # Post-optimization dedup: pre-opt duplicates can split, distinct points merge.
    optimized = sorted(optimized, key=lambda t: t[1])
    unique = _dedup(optimized, rmsd_thr=ENSEMBLE_RMSD_THRESHOLD, e_tol_eV=e_tol_eV)

    # Final reporting cut + Boltzmann populations on the deduped set.
    e_min = min(e for _, e in unique)
    unique = [(a, e) for a, e in unique if (e - e_min) <= window_eV]
    energies = np.array([e for _, e in unique])
    weights = _boltzmann_weights(energies, ENSEMBLE_TEMPERATURE)

    logger.info(
        f"Final ensemble: {len(unique)} unique conformer(s) within {ENSEMBLE_WINDOW_KCAL} kcal/mol."
    )
    return [(a, e, float(w)) for (a, e), w in zip(unique, weights)]


def _merge_new_minima(
    existing: list[tuple[Atoms, float]],
    new: list[tuple[Atoms, float]],
) -> list[tuple[Atoms, float, float]]:
    """Add ``new`` minima to ``existing`` members WITHOUT re-deduplicating the members.

    Each new minimum (lowest first) is kept unless it duplicates (energy AND RMSD
    close, the :func:`bouquet.ensemble._dedup` criterion) an existing member or an
    already-added new one. Existing members are never merged with each other, so
    the result is a superset of ``existing`` -- apart from the reporting window,
    re-applied relative to the (possibly lower) new minimum -- even when the
    members came from a run whose dedup settings differed. Returns
    ``[(atoms, relative_energy_eV, weight)]`` sorted by energy ascending.
    """
    e_tol_eV = ENSEMBLE_ENERGY_TOL_KCAL * KCAL_TO_EV
    window_eV = ENSEMBLE_WINDOW_KCAL * KCAL_TO_EV
    kept = list(existing)
    for atoms, energy in sorted(new, key=lambda t: t[1]):
        if any(
            abs(energy - ue) < e_tol_eV and _rmsd(ua, atoms) < ENSEMBLE_RMSD_THRESHOLD
            for ua, ue in kept
        ):
            continue
        kept.append((atoms, energy))
    kept.sort(key=lambda t: t[1])
    e_min = kept[0][1]
    kept = [(a, e) for a, e in kept if (e - e_min) <= window_eV]
    weights = _boltzmann_weights(np.array([e for _, e in kept]), ENSEMBLE_TEMPERATURE)
    logger.info(
        f"Final ensemble: {len(kept)} unique conformer(s) within {ENSEMBLE_WINDOW_KCAL} kcal/mol."
    )
    return [(a, e, float(w)) for (a, e), w in zip(kept, weights)]


def _expand_ensemble_with_rotamers(
    ensemble: list[tuple[Atoms, float, float]],
    state: OptimizationState,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relaxCalc: Calculator,
    max_members: int = ROTAMER_POLISH_ENSEMBLE_MEMBERS,
    max_rounds: int = 2,
) -> list[tuple[Atoms, float, float]]:
    """Ensemble-mode rotamer polish: add the rotor-flip minima of the lowest members.

    For each of the ``max_members`` lowest-energy members, every eligible single-rotor
    flip (:func:`bouquet.solver_moves.rotamer_flip_moves`) is tight-relaxed
    unconstrained. Every valid result -- not only improvements -- is merged with the
    existing members (:func:`_merge_new_minima`: members are never dropped or merged
    with each other; only the new minima are deduplicated), then the reporting window
    and Boltzmann weights are re-applied, so distinct rotamers the search never visited join the ensemble, and a lower global
    minimum (the constrained-vs-unconstrained rotamer ranking flip) becomes the
    reported best. If that happens, a second round flips the new minimum (up to
    ``max_rounds``) so coupled two-rotor improvements are reached too.

    A flip whose relaxation changes connectivity relative to its parent member is
    discarded (e.g. a nitrile swung onto an aromatic ring cyclizes).

    Cost: at most ``max_members * 3 * d`` tight relaxations in the first round, plus
    ``3 * d`` per further round.
    """
    from bouquet.solver_moves import rotamer_flip_moves, rotamer_flip_start

    moves = rotamer_flip_moves(dihedrals)
    if not ensemble or not moves:
        return ensemble

    pool = [(a, e) for a, e, _w in ensemble]
    parents = [a for a, _e, _w in ensemble[:max_members]]
    best_e = ensemble[0][1]
    n_tried = n_rejected = n_valid = 0

    for _round in range(max_rounds):
        found_lower = None
        for parent in parents:
            ref_bonds = geometry_bond_set(parent)
            for k, offset in moves:
                trial = rotamer_flip_start(parent, dihedrals, k, offset)
                if trial is None:
                    continue
                n_tried += 1
                energy, rel_a = relax_structure(trial, calc, relaxCalc, steps=None)
                rel = energy - state.start_energy
                if not np.isfinite(rel) or rel >= FAILURE_ENERGY_EV:
                    n_rejected += 1
                    _reset_calculators(calc, relaxCalc)
                    continue
                if geometry_bond_set(rel_a) != ref_bonds:
                    n_rejected += 1
                    _reset_calculators(calc, relaxCalc)
                    logger.info(
                        f"Ensemble rotamer polish: rotor {k} {offset:+.0f} deg changed "
                        f"connectivity; discarding."
                    )
                    continue
                n_valid += 1
                pool.append((rel_a, rel))
                if state.add_entry is not None:
                    state.add_entry(
                        np.array([d.get_angle(rel_a) for d in dihedrals]), rel_a, energy
                    )
                if rel < best_e - ROTAMER_POLISH_MIN_GAIN_KCAL * KCAL_TO_EV and (
                    found_lower is None or rel < found_lower[1]
                ):
                    found_lower = (rel_a, rel)
        if found_lower is None:
            break
        logger.info(
            f"Ensemble rotamer polish: new lowest conformer "
            f"{(best_e - found_lower[1]) / KCAL_TO_EV:.2f} kcal/mol below the previous one."
        )
        best_e = found_lower[1]
        parents = [found_lower[0]]

    n_before = len(ensemble)
    expanded = _merge_new_minima([(a, e) for a, e, _w in ensemble], pool[len(ensemble) :])
    logger.info(
        f"Ensemble rotamer polish: {n_tried} flip(s), {n_rejected} rejected, "
        f"{n_valid} valid; ensemble {n_before} -> {len(expanded)} conformer(s)."
    )
    return expanded


# ---------------------------------------------------------------------------
# Active level-set exploration (ensemble mode)
#
# The passive harvest above can only report basins the minimum-seeking search
# happened to visit. This phase runs AFTER the main loop: it fits the same
# selection GP (energies in eV, minimization sense) and drives a level-set
# acquisition -- P(E(x) <= E_min + delta) * sigma(x) -- to push the boundary of
# the low-energy manifold outward and discover NEW basins. Each proposal is
# evaluated with the same constrained relaxation as a normal BO step and
# appended to ``state``; the passive harvest then finalizes the enriched set for
# free (selection -> tight opt -> dedup -> Boltzmann).
# ---------------------------------------------------------------------------


def _valid_observation_idx(state: OptimizationState) -> torch.Tensor:
    """Indices of observations that are not failure sentinels (rel E below the
    ~1000 eV cutoff), which would otherwise wreck a GP fit or basin seeding."""
    return torch.nonzero(state.observed_energies < FAILURE_ENERGY_EV, as_tuple=False).flatten()


def _fit_selection_gp_valid(
    state: OptimizationState,
) -> tuple[SingleTaskGP | None, float | None]:
    """Fit the selection GP on valid (non-failed) observations.

    Returns ``(gp, e_min_eV)`` or ``(None, None)`` when fewer than three valid
    observations exist (too few for a meaningful posterior). Failure sentinels
    are dropped exactly as in ``_select_ensemble_candidates``.
    """
    idx = _valid_observation_idx(state)
    if idx.numel() < 3:
        return None, None
    e = state.observed_energies[idx]
    x = state.observed_coords[idx]
    periods_t, _ = _state_periods(state, x.dtype, x.device)
    with _suppress_fit_warnings():
        gp = _build_selection_gp(
            x,
            e,
            periods_deg=periods_t,
            symmetry_orders=getattr(state, "symmetry_orders", None),
        )
    gp.eval()
    return gp, float(e.min())


def _max_posterior_sigma(
    gp: SingleTaskGP, num_dims: int, dtype: torch.dtype, device: torch.device
) -> float:
    """Max posterior sigma (eV) of the selection GP over the fixed Sobol pool.

    Reuses the certificate's space-filling pool. The selection GP carries a
    ``Standardize`` outcome transform, so the posterior variance is already in
    natural (eV^2) units. Queried in ``dtype`` -- the dtype ``optimize_acqf`` used
    -- so the GP's cached prediction strategy is not re-triggered at a mismatch.
    """
    pool = _cert_sobol_pool(num_dims, dtype, device).unsqueeze(1)  # (M, 1, d)
    with torch.no_grad():
        sd = gp.posterior(pool).variance.clamp_min(0).sqrt()
    return float(sd.max())


def _initial_basins(state: OptimizationState, delta_eV: float, basin_deg: float) -> torch.Tensor:
    """Seed known-basin torsion vectors from low-energy observations.

    Takes the valid observations within ``delta`` of the best, orders them by
    energy, and greedily keeps those at least ``basin_deg`` (wrapped RMS angular
    distance) from an already-kept seed. Returns shape ``(m, d)`` in the coords'
    dtype/device (``m`` may be 0).
    """
    coords = state.observed_coords
    d = coords.shape[1]
    idx = _valid_observation_idx(state)
    if idx.numel() == 0:
        return coords.new_zeros((0, d))
    e = state.observed_energies[idx]
    within = e <= (e.min() + delta_eV)
    xw = coords[idx][within]
    order = torch.argsort(e[within])
    # Greedy dedup into a preallocated buffer (at most one seed per in-window
    # observation), filling the first ``m`` rows -- avoids re-stacking the whole
    # growing seed list on every iteration.
    periods_t, _ = _state_periods(state, coords.dtype, coords.device)
    seeds = xw.new_zeros((xw.shape[0], d))
    m = 0
    for i in order.tolist():
        c = xw[i]
        if m == 0 or float(_periodic_min_dist(c, seeds[:m], periods_deg=periods_t)) >= basin_deg:
            seeds[m] = c
            m += 1
    return seeds[:m]


def _select_exploration_point(
    state: OptimizationState,
    mode: str,
    offset_eV: float,
    kappa: float,
    minima_deg: torch.Tensor,
    diversity_lambda: float,
    opts: RunOptions,
    feasible_seed_offset: int = 0,
) -> tuple[np.ndarray | None, SingleTaskGP | None]:
    """Propose one exploration point by optimizing the exploration acquisition.

    ``mode`` selects the acquisition: ``"levelset"`` (``P_in * sigma`` with
    threshold ``E_min + offset``) or ``"boundary"`` (``-|mu - (E_min + offset)| +
    kappa*sigma``). Returns ``(coords_deg, gp)`` -- the proposed torsion vector
    (degrees) and the fitted selection GP (so the caller can read its posterior
    sigma for the stop rule) -- or ``(None, None)`` when there are too few valid
    points to fit.
    """
    if mode not in ("levelset", "boundary"):
        raise ValueError(f"exploration step mode must be levelset or boundary; got {mode!r}")
    gp, e_min = _fit_selection_gp_valid(state)
    if gp is None:
        return None, None
    d = state.observed_coords.shape[1]
    tx = state.observed_coords
    periods_t, periods_np = _state_periods(state, tx.dtype, tx.device)
    p_buf = periods_t if torch.is_tensor(periods_t) else None
    if mode == "boundary":
        acqf = _BoundaryAcquisition(
            gp,
            e_min + offset_eV,
            kappa,
            minima_deg=minima_deg,
            diversity_lambda=diversity_lambda,
            periods_deg=p_buf,
        )
    else:
        acqf = _LevelSetAcquisition(
            gp,
            e_min + offset_eV,
            minima_deg=minima_deg,
            diversity_lambda=diversity_lambda,
            periods_deg=p_buf,
        )
    bounds = torch.zeros(2, d, dtype=tx.dtype, device=tx.device)
    bounds[1, :] = 1.0
    with _suppress_fit_warnings():
        # Level-set exploration deliberately walks *up* to an energy offset, so it
        # is more likely than the main loop to wander into clashed geometry; apply
        # the same feasibility region here.
        candidate = _optimize_acqf_clash_free(
            acqf,
            bounds,
            opts.acq_num_restarts,
            opts.acq_raw_samples,
            state.clash_feasibility,
            seed_offset=feasible_seed_offset,
            periods_deg=periods_np,
        )
    coords_deg = candidate.detach().cpu().numpy()[0, :] * periods_np
    return coords_deg, gp


def _perform_ensemble_exploration(
    state: OptimizationState,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relaxCalc: Calculator,
    relax: bool,
    opts: RunOptions,
    seed: int = 0,
) -> None:
    """Active exploration; enriches ``state`` in place with new basins.

    Runs a hard budget of q=1 steps (auto-scaled by rotor count) following the
    ``opts.ensemble_explore_mode`` schedule (see :func:`_exploration_plan`). Pure
    ``levelset`` stops early once the search saturates -- no new basin for
    ``ENSEMBLE_SATURATION_ITERS`` steps AND the posterior sigma has collapsed below
    ``ENSEMBLE_SIGMA_STOP_KCAL``; ``boundary``/``hybrid`` run the full budget so the
    annealed target marches through every energy shell. New observations are
    appended exactly like the main loop, so the passive harvest picks them up.
    """
    # _evaluate_point lives in bouquet.solver (the run layer); import it here to
    # avoid a solver <-> solver_ensemble import cycle (bouquet already uses
    # function-level deferred imports for the same reason -- see _low_mode_move).
    from bouquet.solver import _evaluate_point

    n_dihedrals = state.observed_coords.shape[1]
    budget = _resolve_ensemble_budget(opts.ensemble_steps, n_dihedrals)
    if budget <= 0:
        return

    mode = opts.ensemble_explore_mode
    delta_eV = ENSEMBLE_EXPLORE_KCAL * KCAL_TO_EV
    sigma_stop_eV = ENSEMBLE_SIGMA_STOP_KCAL * KCAL_TO_EV
    dtype = state.observed_coords.dtype
    device = state.observed_coords.device

    periods_t, _ = _state_periods(state, dtype, device)
    minima_deg = _initial_basins(state, delta_eV, ENSEMBLE_BASIN_DEG)
    state.reserve(budget)  # loop appends at most one observation per step

    plan = _exploration_plan(mode, budget, delta_eV)
    # Only pure level-set exploration may stop early; boundary/hybrid run the full
    # budget so the annealed target marches through every energy shell.
    allow_early_stop = mode == "levelset"
    if mode == "levelset":
        logger.info(
            f"Ensemble exploration: up to {budget} level-set step(s), "
            f"delta = {ENSEMBLE_EXPLORE_KCAL} kcal/mol, "
            f"{minima_deg.shape[0]} seed basin(s)."
        )
    else:
        n_ls = sum(m == "levelset" for m, _, _ in plan)
        pre = f"{n_ls} level-set + " if n_ls else ""
        logger.info(
            f"Ensemble exploration ({mode}): up to {budget} step(s) "
            f"({pre}boundary target annealed {ENSEMBLE_BOUNDARY_LO_KCAL}->"
            f"{ENSEMBLE_BOUNDARY_HI_KCAL} kcal/mol, kappa={ENSEMBLE_BOUNDARY_KAPPA}), "
            f"{minima_deg.shape[0]} seed basin(s)."
        )

    no_new = 0
    for step, (step_mode, offset_eV, kappa) in enumerate(plan):
        coords_deg, gp = _select_exploration_point(
            state,
            step_mode,
            offset_eV,
            kappa,
            minima_deg,
            opts.ensemble_diversity,
            opts,
            feasible_seed_offset=seed + (step + 10000) * _FEASIBLE_MAX_CHUNKS,
        )
        if coords_deg is None:
            logger.info(
                "Ensemble exploration: too few valid observations to fit the "
                "selection GP; stopping."
            )
            break

        energy, atoms, gradient = _evaluate_point(
            state, coords_deg, dihedrals, calc, relaxCalc, relax
        )
        rel = energy - state.start_energy
        if state.add_entry is not None:
            state.add_entry(coords_deg, atoms, energy)
        state.append_observation(coords_deg, rel, atoms, gradient)

        # New-basin bookkeeping: only in-window, non-failed points can seed a
        # basin, and only if far enough (in wrapped torsion space) from every
        # known basin -- a coarse in-search analog of the final RMSD dedup.
        e_min = state.observed_energies.min().item()
        is_new = False
        if rel < FAILURE_ENERGY_EV and rel <= e_min + delta_eV:
            c = torch.as_tensor(coords_deg, dtype=dtype, device=device)
            if minima_deg.shape[0] == 0 or (
                float(_periodic_min_dist(c, minima_deg, periods_deg=periods_t))
                >= ENSEMBLE_BASIN_DEG
            ):
                minima_deg = torch.cat([minima_deg, c.unsqueeze(0)], dim=0)
                is_new = True
        no_new = 0 if is_new else no_new + 1

        # The Sobol-pool sigma only gates the (level-set-only) early stop, so skip
        # its 1024-point posterior solve entirely when it can't fire.
        max_sigma = (
            _max_posterior_sigma(gp, n_dihedrals, dtype, device) if allow_early_stop else None
        )
        tgt = f"tgt = {offset_eV / KCAL_TO_EV:4.1f}  " if step_mode == "boundary" else ""
        sig = (
            f"  max_sigma = {max_sigma / KCAL_TO_EV:6.2f} kcal/mol" if max_sigma is not None else ""
        )
        logger.info(
            f"Explore {step + 1: >3}/{budget}: {tgt}E-E0 = {rel:12.6f} eV  "
            f"{'NEW basin ' if is_new else 'known     '}"
            f"basins = {minima_deg.shape[0]: >3}{sig}"
        )

        if allow_early_stop and no_new >= ENSEMBLE_SATURATION_ITERS and max_sigma < sigma_stop_eV:
            logger.info(
                f"Ensemble exploration converged after {step + 1} step(s) "
                f"(no new basin for {no_new} step(s) and sigma collapsed)."
            )
            break

    logger.info(f"Ensemble exploration complete: {minima_deg.shape[0]} candidate basin(s).")
