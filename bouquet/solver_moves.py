"""Collective (non-local) proposal moves for high-dimensional conformer search.

Two alternatives to a standard axis-wise BO step, both a committed geometry change
followed by an UNCONSTRAINED relaxation so the dihedrals can slide along the curved
fold valley a dihedral-pinned step cannot cross:

* Phase 2.5 low-mode / basin-hopping (:func:`_low_mode_move`) -- a kick along a
  data-derived (position-PCA) soft mode;
* Phase 3 category-tied move (:func:`_category_move`) -- a low-dimensional move over
  per-SMARTS-category dihedral values (a chemistry-defined REMBO embedding).

Both reach back into :mod:`bouquet.surrogate` for the reduced-space selector but only
reference :class:`bouquet.solver.OptimizationState` for typing (see TYPE_CHECKING).

Also home to the graph-cut crossover proposal and the post-BO ring-exocyclic grafts
(:func:`build_ring_graft_candidates`), which share a short MMFF quench for ranking.
"""

from __future__ import annotations

# See bouquet/__init__.py for the lazy-import rationale.
__lazy_modules__ = ["numpy", "torch"]

import logging
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator

from bouquet.assess import _reset_calculators, evaluate_energy, relax_structure
from bouquet.config import (
    DEFAULT_CLASH_RATIO,
    DEFAULT_RING_DEDUP_RMSD,
    FAILURE_ENERGY_EV,
    KCAL_TO_EV,
    RELAX_FAILURE_ENERGY_EV,
    ROTAMER_POLISH_OFFSETS_DEG,
)
from bouquet.setup import (
    DihedralInfo,
    _greedy_distinct,
    _heavy_atom_indices,
    _kabsch_rmsd,
    _periodic_torsion_rms_deg,
    bonds_broken,
    bonds_formed,
    ff_optimize_confs,
    geometry_bond_set,
)
from bouquet.surrogate import _select_next_points_botorch

if TYPE_CHECKING:
    from rdkit import Chem

    from bouquet.solver import OptimizationState

logger = logging.getLogger(__name__)


# Phase 2.5 low-mode move relaxation budgets. The constrained pre-relax removes the
# worst clashes at the kicked dihedrals; the UNCONSTRAINED relax then lets every DOF
# (dihedrals included) slide to the nearest local minimum -- the step that bends a
# straight kick onto the curved fold valley (the straight-line dihedral path is
# clash-barrier-blocked; see the Phase 2.4 diagnostics in bouquet_hdbo_plan.md).
_LOWMODE_CONSTRAINED_STEPS = 20
# Unconstrained relax budget for a collective (low-mode / category) move.
_LOWMODE_FREE_STEPS = 100


def _collective_kick_relax(
    target_deg: np.ndarray,
    anchor: Atoms,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relaxCalc: Calculator,
) -> tuple[float, Atoms]:
    """Shared collective-move evaluation: set the proposed dihedrals and short CONSTRAINED
    relax (clash cleanup), then release the constraint and relax UNCONSTRAINED to a local
    minimum -- so the geometry can slide along the curved fold valley a standard, dihedral-
    pinned BO step cannot cross. Used by both the low-mode kick and the category broadcast.
    Returns (energy [eV], relaxed atoms). A failed constrained stage returns the
    failure sentinel immediately, without starting the free relaxation."""
    constrained_energy, atoms = evaluate_energy(
        target_deg,
        anchor,
        dihedrals,
        calc,
        relaxCalc,
        relax=True,
        steps=_LOWMODE_CONSTRAINED_STEPS,
    )
    if _relax_failed(constrained_energy):
        return RELAX_FAILURE_ENERGY_EV, atoms
    atoms.set_constraint()
    return relax_structure(atoms, calc, relaxCalc, _LOWMODE_FREE_STEPS)


def _relax_failed(energy: float) -> bool:
    """True for a calculator failure: the sentinel energy or a non-finite value."""
    return not np.isfinite(energy) or energy >= RELAX_FAILURE_ENERGY_EV


def _collective_clash_reject(
    state: OptimizationState,
    target_deg: np.ndarray,
    anchor: Atoms | None = None,
    dihedrals: list[DihedralInfo] | None = None,
) -> bool:
    """True if a proposed collective geometry fails the clash feasibility region.

    ``anchor`` is the geometry the move applies ``target_deg`` to (the incumbent, see
    :func:`_collective_kick_relax`). When given with ``dihedrals``, the target is screened on THAT
    geometry with the run's clash detector, rather than on the start structure the
    shared feasibility region was built from, so the screen judges the structure the
    calculator actually sees.

    Collective moves must be screened by the SAME region the acquisition optimizer
    uses. They were not, originally, and that was the one hole left in the guards:
    a low-mode kick is a committed geometry change followed by an UNCONSTRAINED
    relaxation, which is precisely where a clashed structure collapses -- and a
    collapsed structure poisons xtb's restart wavefunction for the remainder of the
    run (see assess._reset_calculators). Low-mode auto-enables at
    HIGH_D_DIHEDRAL_THRESHOLD, so the hole opened exactly at the high d it was
    meant to help: two d=12 molecules in the kernel A/B collapsed mid-run and
    stayed collapsed in every arm, reporting energies near -6000 kcal/mol.
    """
    if state.clash_feasibility is None:
        return False
    feasibility = state.clash_feasibility
    detector = getattr(feasibility, "detector", None)
    if anchor is not None and dihedrals is not None and detector is not None:
        from bouquet.clash import TorsionFeasibility, TorsionGeometry

        feasibility = TorsionFeasibility(TorsionGeometry(anchor, dihedrals), detector)
    feasible = bool(feasibility(np.asarray(target_deg, dtype=float)[None, :])[0])
    if not feasible:
        state.n_collective_clash_rejects += 1
    return not feasible


def _collective_result(
    state: OptimizationState,
    atoms: Atoms,
    energy: float,
    dihedrals: list[DihedralInfo],
    calc: Calculator | None = None,
    relaxCalc: Calculator | None = None,
) -> tuple[np.ndarray, Atoms, float] | None:
    """Finish a collective move: reject it (return None) if the relaxation failed or
    the UNCONSTRAINED relax changed connectivity, else return (relaxed dihedrals [deg], atoms, energy).

    The same species guard ``_evaluate_point`` applies to ordinary BO steps, and for
    the same reason -- but it matters MORE here, because a collective move relaxes
    without dihedral constraints and so has far more freedom to collapse. Bond
    FORMATION is checked by default; bond BREAKING stays behind --retain-bonds, as
    on the BO path. A rejected geometry also resets the calculators, since it may
    have left a broken SCF solution that would corrupt every later evaluation.
    """
    if _relax_failed(energy):
        # Failed relaxation: reset the calculators (the guard does so on the
        # sentinel) and fall back to BO without committing the failed geometry.
        _species_guard(state, atoms, RELAX_FAILURE_ENERGY_EV, calc, relaxCalc)
        return None
    if _species_guard(state, atoms, energy, calc, relaxCalc):
        return None
    new_coords = np.array([di.get_angle(atoms) for di in dihedrals])
    return new_coords, atoms, energy


def _species_guard(
    state: OptimizationState,
    atoms: Atoms,
    energy: float,
    *calcs: Calculator | None,
) -> bool:
    """Apply the species guard to one evaluated geometry; return True if rejected.

    A relaxed geometry that changed connectivity is a different species, not a
    conformer. Bond FORMATION is checked by default; bond BREAKING only under
    --retain-bonds. Rejections bump ``state.n_bond_forms`` / ``n_bond_breaks``.

    A rejected or failed evaluation may have left the calculator holding a broken
    SCF solution that would corrupt every later point, so ``calcs`` are reset on
    that path only (the normal path keeps the wavefunction restart and its speedup).
    """
    rejected = False
    if state.required_bonds is not None and energy < RELAX_FAILURE_ENERGY_EV:
        if state.check_bond_forms and bonds_formed(atoms, state.required_bonds):
            state.n_bond_forms += 1
            rejected = True
        elif state.check_bond_breaks and bonds_broken(atoms, state.required_bonds):
            state.n_bond_breaks += 1
            rejected = True
    if rejected or energy >= RELAX_FAILURE_ENERGY_EV:
        _reset_calculators(*(c for c in calcs if c is not None))
    return rejected


def _low_mode_move(
    state: OptimizationState,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relaxCalc: Calculator,
    rng: np.random.Generator,
) -> tuple[np.ndarray, Atoms, float] | None:
    """One low-mode / basin-hopping move: kick the incumbent along a soft (position-PCA)
    direction, then relax UNCONSTRAINED, returning (relaxed dihedrals [deg], relaxed
    atoms, energy [eV]).

    Unlike a standard BO step -- which relaxes only the non-dihedral DOF with the
    dihedrals pinned -- the unconstrained relaxation lets the dihedrals move, so the
    geometry can slide along the curved fold valley instead of stalling on the
    straight-line clash ridge (Kolossvary-Guida low-mode search). Returns ``None`` to
    fall back to a standard step (too few elite points, or a move that broke bonds)."""
    from bouquet.subspace import LowEnergySubspace

    coords = state.observed_coords.detach().cpu().numpy()
    energies = state.observed_energies.detach().cpu().numpy()
    # Clamp to the torsion count: the PCA basis has at most `d` columns, so a larger
    # k would let the `rng.integers(k)` mode pick index past the available columns.
    k = min(state.lowmode_modes, coords.shape[1])
    ss = LowEnergySubspace(
        n_dihedrals=coords.shape[1],
        symmetry_orders=getattr(state, "symmetry_orders", None),
    )
    ss.update(coords, energies)
    if ss.n_elite < k + 1:
        return None

    # Anchor = the incumbent's actual 3D structure (lowest-energy observation).
    best_idx = int(state.observed_energies.argmin().item())
    anchor = state.observed_atoms[best_idx]

    # Kick direction: a random one of the k soft modes (random sign), amplitude
    # ~ lowmode_kick_deg RMS/dih.
    #  "pca" -- top-k position-PCA of the low-energy set (the default and benchmark
    #           winner: adaptive directions that re-aim as relaxation walks the incumbent).
    #  "enm" -- softest elastic-network modes projected into torsion space (bouquet.enm);
    #           DORMANT: data-independent, lost to PCA in the Phase-C benchmark.
    V = None
    if state.lowmode_kick_dir == "enm":
        from bouquet.enm import enm_dihedral_modes

        chains = [tuple(di.chain) for di in dihedrals]
        V = enm_dihedral_modes(anchor.get_positions(), chains, k)
        if V.shape[1] == 0:  # no usable ENM mode
            V = None
    if V is None:  # PCA (default, or ENM fallback)
        _, V = ss.pca_basis(k)  # (d, k) tangent (radian) directions
    direction = V[:, rng.integers(V.shape[1])]
    nrm = float(np.linalg.norm(direction))
    if nrm < 1e-12:
        return None
    direction = direction / nrm
    if rng.random() < 0.5:
        direction = -direction
    # incumbent + amp*direction, wrapped to torsion degrees (reuse LowEnergySubspace.line).
    amp = math.radians(state.lowmode_kick_deg) * math.sqrt(direction.shape[0])
    target_deg = ss.line(direction, np.array([amp]))[0]

    if _collective_clash_reject(state, target_deg, anchor, dihedrals):
        return None
    energy, atoms = _collective_kick_relax(target_deg, anchor, dihedrals, calc, relaxCalc)
    return _collective_result(state, atoms, energy, dihedrals, calc, relaxCalc)


def _build_category_groups(category_assignments: dict | None, n_dihedrals: int) -> list[list[int]]:
    """Partition dihedral indices into tied categories for the category move.

    Two dihedrals share a group iff the SMARTS matcher assigned them the same
    *specific* torsion-library category (an integer type id) -- i.e. they are the same
    chemical rotor (e.g. the k-th dihedral of every monomer in a foldamer). The generic
    builtin fallbacks (``sp3_sp3``/``sp3_sp2``, string type ids), unassigned dihedrals,
    and bivariate-pair dihedrals are NOT a shared rotor, so each becomes its own singleton
    group -- matching the ``max_spec`` in scripts/cat_suitability.py and the
    ``CAT_MAXSPEC_THRESHOLD`` auto-enable calibration. A homopolymer foldamer thus collapses
    to a handful of groups (the repeat unit); a molecule with no specific repeats stays at
    one group per dihedral (the move degenerates to ordinary REMBO). Returns the groups as
    sorted lists of indices, ordered by first member.

    ``category_assignments`` is the ``{dihedral_index: type_id}`` map from
    :func:`bouquet.priors.assign_categories` (torlib SMARTS ids) -- independent of the
    fitted priors, so categories are available with PiBO steering off.
    """
    key_to_members: dict = {}
    assignments = category_assignments or {}
    for d in range(n_dihedrals):
        t = assignments.get(d)
        # Only an integer (fitted-library) id is a real shared rotor; generic string ids
        # and unassigned/bivariate dihedrals get their own singleton group.
        key = ("cat", t) if isinstance(t, int) else ("solo", d)
        key_to_members.setdefault(key, []).append(d)
    groups = sorted(key_to_members.values(), key=lambda m: m[0])
    return groups


def _sample_category_z_from_prior(state: OptimizationState, rng: np.random.Generator) -> np.ndarray:
    """Draw one reduced-space point (one value per category group, degrees) from the
    prior, for warming up the reduced-space GP. Each group's value is sampled from a
    mode of that category's fitted 1D von Mises mixture (weighted by mixture weight,
    with a small angular jitter); a uniform (no-preference) category draws uniformly.
    """
    groups = state.category_groups or []
    pm = state.prior_module
    uni_dists = getattr(pm, "univariate_dists", {}) if pm is not None else {}
    z = np.empty(len(groups), dtype=float)
    for gi, members in enumerate(groups):
        dist = uni_dists.get(members[0])
        if dist is None:
            z[gi] = rng.uniform(0.0, 360.0)
            continue
        locs = dist.component_distribution.loc.detach().cpu().numpy()  # radians
        probs = dist.mixture_distribution.probs.detach().cpu().numpy()
        probs = probs / probs.sum()
        k = int(rng.choice(len(locs), p=probs))
        z[gi] = (math.degrees(float(locs[k])) + rng.normal(0.0, 15.0)) % 360.0
    return z


def _category_move(
    state: OptimizationState,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relaxCalc: Calculator,
    rng: np.random.Generator,
) -> tuple[np.ndarray, Atoms, float] | None:
    """One category-tied collective move: choose a per-category value vector (from the
    prior while the reduced buffer is small, else by reduced-space LogEI), set every
    dihedral in a category to its category's value on top of the incumbent, then
    constrained + UNCONSTRAINED relax -- returning (relaxed dihedrals [deg], relaxed
    atoms, energy [eV]).

    This is the chemistry-defined counterpart of :func:`_low_mode_move`: instead of
    kicking along a data-derived PCA direction, it moves along the fixed block-constant
    embedding implied by the SMARTS categories, so a correlated fold is one reduced-space
    point and is reachable from the very first move. The reduced point is recorded in
    ``state._cat_Z/_cat_Y`` (the low-D BO buffer) before the connectivity check, so even a
    rejected move informs the reduced GP. Returns ``None`` to fall back to a standard step
    (no groups, or a move that broke bonds under --retain-bonds).

    NOTE (prototype): the reduced coordinates use period 360 for every category. Aromatic
    categories are physically 180-periodic (theta == theta+180), so their search domain is
    2x larger than necessary -- correct, just not maximally efficient. Per-category period
    is the obvious next refinement.
    """
    groups = state.category_groups
    if not groups:
        return None

    best_idx = int(state.observed_energies.argmin().item())
    anchor = state.observed_atoms[best_idx]

    # Reduced-space point z (one value per category), in degrees. Below the warmup the
    # prior seeds it; after that the reduced-space GP picks it -- the same value-only
    # periodic-GP + LogEI selector the outer loop uses, just over the n_group-dim buffer.
    if len(state._cat_Z) < state.category_min_moves:
        z = _sample_category_z_from_prior(state, rng)
    else:
        z = _select_next_points_botorch(
            torch.tensor(np.asarray(state._cat_Z), dtype=torch.float64, device=state.device),
            torch.tensor(np.asarray(state._cat_Y), dtype=torch.float64, device=state.device),
            acq_num_restarts=state.acq_num_restarts,
            acq_raw_samples=state.acq_raw_samples,
        )

    # Broadcast: every dihedral takes its group's value (groups partition all indices).
    target_deg = np.empty(len(dihedrals), dtype=float)
    for gi, members in enumerate(groups):
        target_deg[members] = z[gi] % 360.0

    if _collective_clash_reject(state, target_deg, anchor, dihedrals):
        # A clashed z still teaches the low-D GP -- record it at the failure energy
        # rather than evaluating it, matching the "record before the connectivity
        # check" intent below without paying for (or risking) the evaluation.
        state._cat_Z.append([float(v) for v in z])
        state._cat_Y.append(float(RELAX_FAILURE_ENERGY_EV - state.start_energy))
        return None

    energy, atoms = _collective_kick_relax(target_deg, anchor, dihedrals, calc, relaxCalc)
    result = _collective_result(state, atoms, energy, dihedrals, calc, relaxCalc)

    # Record the reduced-space observation (energy relative to the run's start).
    # If the species guard rejected a collapsed geometry, record the failure energy
    # rather than the bogus negative collapse energy so it cannot poison the low-D GP.
    recorded_energy = energy if result is not None else RELAX_FAILURE_ENERGY_EV
    state._cat_Z.append([float(v) for v in z])
    state._cat_Y.append(float(recorded_energy - state.start_energy))
    return result


# ---------------------------------------------------------------------------
# Graph-aware genetic subtree crossover (Phase 3)
# ---------------------------------------------------------------------------
# Recombines distinct low-energy basins along connected molecular subgraphs
# (splitting at rotatable bridge bonds) to preserve local correlated motifs
# (H-bonds, turns) while synthesizing combinations single-point BO misses.
# Novel clash-free offspring are screened with a fast 20-step RDKit MMFF94
# quench (UFF fallback) and the winner is evaluated on the SAME energy surface
# as standard BO (zero mixed-surface bias).
_GC_TOP_K = 10
_GC_ELITE_SEP_DEG = 25.0
_GC_NOVEL_DEG = 15.0
_GC_POOL_SIZE = 64
_GC_MMFF_QUENCH_ITERS = 20


def build_graph_cuts(mol, dihedrals: list[DihedralInfo]) -> list[np.ndarray]:
    """Build deduplicated connected-subtree bipartition masks over ``dihedrals``.

    Cutting any rotatable bridge bond ``k`` splits the molecule into two
    connected atom components. Assigning every other dihedral ``j != k`` to the
    component containing both its bond atoms, and placing cut bond ``k`` with
    either side, produces connected-subgraph bipartitions (internal cuts first,
    then branch cuts for star-like scaffolds).
    """
    d = len(dihedrals)
    if d < 2:
        return []
    all_atoms = set(range(mol.GetNumAtoms()))
    seen: set[frozenset[frozenset[int]]] = set()
    internal: list[np.ndarray] = []
    branch: list[np.ndarray] = []

    for k, dk in enumerate(dihedrals):
        comp_r = set(dk.group)
        comp_l = all_atoms - comp_r
        left = [
            j
            for j, dj in enumerate(dihedrals)
            if j != k and dj.chain[1] in comp_l and dj.chain[2] in comp_l
        ]
        right = [
            j
            for j, dj in enumerate(dihedrals)
            if j != k and dj.chain[1] in comp_r and dj.chain[2] in comp_r
        ]
        is_internal = bool(left) and bool(right)
        for side_a, side_b in ((left + [k], right), (left, right + [k])):
            if not side_a or not side_b:
                continue
            key = frozenset((frozenset(side_a), frozenset(side_b)))
            if key in seen:
                continue
            seen.add(key)
            mask = np.zeros(d, dtype=bool)
            mask[side_a] = True
            (internal if is_internal else branch).append(mask)

    return internal + branch


def _elite_basins_for_gc(
    coords_deg: np.ndarray,
    rel_energies: np.ndarray,
    periods_deg: np.ndarray,
) -> np.ndarray:
    """Select up to ``_GC_TOP_K`` distinct low-energy basins (wrapped RMSD >= 25 deg)."""
    valid = np.nonzero(rel_energies < FAILURE_ENERGY_EV)[0]
    if valid.size < 3:
        return np.empty((0, coords_deg.shape[1]), dtype=float)
    order = valid[np.argsort(rel_energies[valid])]
    elites: list[np.ndarray] = []
    for i in order:
        c = coords_deg[i] % periods_deg
        if all(
            _periodic_torsion_rms_deg(c, prev, periods_deg) >= _GC_ELITE_SEP_DEG for prev in elites
        ):
            elites.append(c)
            if len(elites) >= _GC_TOP_K:
                break
    return (
        np.asarray(elites, dtype=float)
        if elites
        else np.empty((0, coords_deg.shape[1]), dtype=float)
    )


def _propose_gc_crossover(
    state: OptimizationState,
    dihedrals: list[DihedralInfo],
) -> np.ndarray | None:
    """Propose one novel, clash-free graph-subtree crossover torsion vector.

    Generates up to ``_GC_POOL_SIZE`` unique rank-weighted crosses between the
    top distinct basins along connected molecular graph cuts, filters for steric
    feasibility and novelty (>= 15 deg wrapped RMSD from all observed points),
    and picks the lowest-energy candidate under a fast 20-step RDKit MMFF94
    quench (UFF fallback). Returns ``None`` if fewer than 3 distinct basins or
    no novel clash-free offspring exist (caller falls back to standard BO).
    """
    cuts = state.gc_cuts
    mol_ref = state.gc_mol
    rng = state.gc_rng
    if not cuts or mol_ref is None or rng is None:
        return None

    periods_deg = np.array([di.period_deg for di in dihedrals], dtype=float)
    obs_coords = state.observed_coords.cpu().numpy() % periods_deg
    obs_e = state.observed_energies.cpu().numpy()
    elites = _elite_basins_for_gc(obs_coords, obs_e, periods_deg)
    n_el = len(elites)
    if n_el < 3:
        return None

    weights = 1.0 / np.arange(1, n_el + 1, dtype=float)
    weights /= weights.sum()

    raw_cands: list[np.ndarray] = []
    seen_keys: set[tuple[int, ...]] = set()
    for _ in range(_GC_POOL_SIZE * 4):
        i, j = rng.choice(n_el, size=2, replace=False, p=weights)
        mask = cuts[int(rng.integers(len(cuts)))]
        child = np.where(mask, elites[i], elites[j]) % periods_deg
        key = tuple(np.round(child, 1).astype(int))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        raw_cands.append(child)
        if len(raw_cands) >= _GC_POOL_SIZE * 2:
            break
    if not raw_cands:
        return None

    cand_arr = np.asarray(raw_cands, dtype=float)
    if state.clash_feasibility is not None:
        ok = np.asarray(state.clash_feasibility(cand_arr), dtype=bool)
        cand_arr = cand_arr[ok]
    if len(cand_arr) == 0:
        return None

    # Vectorized novelty filter against every observed point
    min_rms = _periodic_torsion_rms_deg(
        cand_arr[:, None, :], obs_coords[None, :, :], periods_deg
    ).min(axis=-1)
    pool = cand_arr[min_rms >= _GC_NOVEL_DEG][:_GC_POOL_SIZE]
    if len(pool) == 0:
        return None
    if len(pool) == 1:
        return pool[0]

    # Fast MMFF94 (UFF fallback) 20-step quench on 3D offspring coordinates
    from bouquet.clash import TorsionGeometry

    if state.gc_geom is None:
        state.gc_geom = (
            state.clash_feasibility.geometry
            if state.clash_feasibility is not None
            else TorsionGeometry(state.start_atoms, dihedrals)
        )
    quenched = _mmff_quench(mol_ref, state.gc_geom.build_batch(pool))
    if quenched is None:
        # No ranking is possible, so let the caller fall back to a standard BO step.
        return None
    _, energies = quenched
    return pool[int(np.nanargmin(np.where(np.isfinite(energies), energies, np.nan)))]


def _mmff_quench(mol_ref, positions) -> tuple[Chem.Mol, np.ndarray] | None:
    """Short MMFF94 (UFF fallback) quench of each geometry in ``positions``.

    Returns a copy of ``mol_ref`` holding one quenched conformer per position (in
    order) and their force-field energies, or None when the geometries cannot be
    ranked: no positions, both force fields failed (e.g. unparameterized atoms),
    or no finite energy.
    """
    from rdkit import Chem

    work = Chem.Mol(mol_ref)
    work.RemoveAllConformers()
    n_atoms = work.GetNumAtoms()
    for pos in positions:
        conf = Chem.Conformer(n_atoms)
        conf.SetPositions(np.ascontiguousarray(pos, dtype=np.float64))
        work.AddConformer(conf, assignId=True)
    if work.GetNumConformers() == 0:
        return None

    try:
        res = ff_optimize_confs(work, max_iters=_GC_MMFF_QUENCH_ITERS)
    except Exception:
        return None
    energies = np.array([float(e) for _, e in res], dtype=float)
    if len(energies) != work.GetNumConformers() or not np.isfinite(energies).any():
        return None
    return work, energies


# ---------------------------------------------------------------------------
# Post-BO ring-exocyclic grafting
# ---------------------------------------------------------------------------
# The BO loop perturbs rotatable dihedrals on a single starting ring pucker.
# After BO finishes optimizing the exocyclic folds, we graft its top distinct
# exocyclic torsion states onto the alternate flexible-ring puckers already
# stored in `mol`'s unified ETKDG pool, clash-screen + 20-step MMFF-quench,
# and tightly relax the best grafts (stereo + connectivity guarded).
_RING_GRAFT_MAX_SCAFFOLDS = 8
_RING_GRAFT_TOP_EXO = 4
_RING_GRAFT_RING_RMSD = 0.15
_RING_GRAFT_EXO_SEP_DEG = 25.0


def _flex_ring_heavy_indices(mol) -> list[int]:
    """Heavy-atom indices belonging to non-aromatic (flexible) rings."""
    ri = mol.GetRingInfo()
    idx: set[int] = set()
    for ring in ri.AtomRings():
        if not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            idx.update(i for i in ring if mol.GetAtomWithIdx(i).GetAtomicNum() > 1)
    return sorted(idx)


def build_ring_graft_candidates(
    state: OptimizationState,
    mol,
    dihedrals: list[DihedralInfo],
    max_grafts: int,
    *,
    clash_constraint: bool = True,
    clash_threshold: float = DEFAULT_CLASH_RATIO,
    clash_exclude_hbonds: bool = True,
) -> list[Atoms]:
    """Build up to ``max_grafts`` distinct alternate-ring x BO-best-exocyclic
    candidate ``Atoms`` for post-BO tight relaxation.

    Returns an empty list when the molecule has no flexible rings, ``mol`` has
    fewer than 2 conformers, or no alternate clash-free ring grafts survive.
    """
    if max_grafts <= 0 or mol is None or not dihedrals or mol.GetNumConformers() < 2:
        return []
    ring_idx = _flex_ring_heavy_indices(mol)
    if not ring_idx:
        return []

    # 1. Up to _RING_GRAFT_MAX_SCAFFOLDS distinct alternate ring puckers from mol's
    #    conformer pool, lowest MMFF energy first (unscored conformers last),
    #    excluding start_atoms's own pucker.
    confs = sorted(
        mol.GetConformers(),
        key=lambda c: c.GetDoubleProp("ff_energy") if c.HasProp("ff_energy") else math.inf,
    )
    pool_pos = [np.asarray(c.GetPositions(), dtype=float) for c in confs]
    keep = _greedy_distinct(
        [pos[ring_idx] for pos in pool_pos],
        _RING_GRAFT_RING_RMSD,
        _kabsch_rmsd,
        max_keep=_RING_GRAFT_MAX_SCAFFOLDS,
        exclude=[state.start_atoms.get_positions()[ring_idx]],
    )
    alt_scaffolds = [pool_pos[i] for i in keep]
    if not alt_scaffolds:
        return []

    # 2. BO's top distinct lowest-energy exocyclic torsion states.
    periods_deg = np.array([di.period_deg for di in dihedrals], dtype=float)
    obs_coords = state.observed_coords.cpu().numpy() % periods_deg
    obs_e = state.observed_energies.cpu().numpy()
    valid = np.nonzero(obs_e < FAILURE_ENERGY_EV)[0]
    order = valid[np.argsort(obs_e[valid])]
    keep = _greedy_distinct(
        obs_coords[order],
        _RING_GRAFT_EXO_SEP_DEG,
        lambda a, b: _periodic_torsion_rms_deg(a, b, periods_deg),
        max_keep=_RING_GRAFT_TOP_EXO,
    )
    if not keep:
        return []
    exo_arr = np.asarray(obs_coords[order[keep]], dtype=float)

    # 3. Graft each alternate scaffold x BO-best exocyclic state (clash-screened),
    #    then rank by a fast 20-step MMFF94 (UFF fallback) quench.
    from bouquet.clash import TorsionGeometry, build_feasibility

    graft_pos: list[np.ndarray] = []
    for spos in alt_scaffolds:
        scaffold = state.start_atoms.copy()
        scaffold.set_positions(spos)
        feas = (
            build_feasibility(
                scaffold,
                mol,
                dihedrals,
                threshold=clash_threshold,
                exclude_hbonds=clash_exclude_hbonds,
            )
            if clash_constraint
            else None
        )
        if feas is None:
            geom, thetas = TorsionGeometry(scaffold, dihedrals), exo_arr
        else:
            geom, thetas = feas.geometry, exo_arr[np.asarray(feas(exo_arr), dtype=bool)]
        if len(thetas):
            graft_pos.extend(geom.build_batch(thetas))

    quenched = _mmff_quench(mol, graft_pos)
    if quenched is None:
        return []
    work, energies = quenched

    # 4. Keep the lowest-energy, heavy-atom-distinct quenched grafts.
    quenched_pos = [np.asarray(c.GetPositions(), dtype=float) for c in work.GetConformers()]
    ranked = [i for i in np.argsort(energies) if np.isfinite(energies[i])]
    heavy_idx = _heavy_atom_indices(mol)
    keep = _greedy_distinct(
        [quenched_pos[i][heavy_idx] for i in ranked],
        DEFAULT_RING_DEDUP_RMSD,
        _kabsch_rmsd,
        max_keep=max_grafts,
    )
    grafts: list[Atoms] = []
    for k in keep:
        graft = state.start_atoms.copy()
        graft.set_constraint()
        graft.set_positions(quenched_pos[ranked[k]])
        grafts.append(graft)
    return grafts


def make_graft_validator(mol, start_atoms: Atoms) -> Callable[[Atoms], str | None]:
    """Post-relaxation guard for ring grafts: returns a rejection reason, or None.

    A graft sits on a different ring scaffold than the start structure, so its own
    pre-relaxation bonds are no reference: connectivity is compared against the
    START structure, and stereochemistry against the start's stereo signature.
    """
    from bouquet.rings.harvest import stereo_retained, stereo_signature

    start_sig = stereo_signature(mol, start_atoms)
    ref_bonds = geometry_bond_set(start_atoms)

    def validate(relaxed: Atoms) -> str | None:
        if geometry_bond_set(relaxed) != ref_bonds:
            return "connectivity changed vs start structure"
        if not stereo_retained(mol, relaxed, start_sig):
            return "stereochemistry inverted"
        return None

    return validate


def _evaluate_ring_grafts(
    grafts: list[Atoms],
    best_atoms: Atoms,
    best_e_e0: float,
    state: OptimizationState,
    mol,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relaxCalc: Calculator,
) -> tuple[Atoms, float]:
    """Tightly relax post-BO ring grafts (stereo + connectivity guarded) and
    return the lowest-energy valid structure between the BO final and grafts.

    A failed or rejected relaxation resets the calculators so a broken SCF
    solution cannot carry over into the next graft (cf. :func:`_species_guard`).
    """
    if not grafts:
        return best_atoms, best_e_e0

    validate = make_graft_validator(mol, state.start_atoms)
    best_energy = initial_best = state.start_energy + best_e_e0
    n_valid = 0

    for k, graft in enumerate(grafts):
        energy, relaxed = relax_structure(graft.copy(), calc, relaxCalc, steps=None)
        if _relax_failed(energy):
            _reset_calculators(calc, relaxCalc)
            continue
        reason = validate(relaxed)
        if reason is not None:
            logger.info(f"Ring graft {k + 1}/{len(grafts)}: {reason}; discarding.")
            _reset_calculators(calc, relaxCalc)
            continue
        n_valid += 1
        if energy < best_energy - 1e-6:
            best_energy = float(energy)
            best_atoms = relaxed
            best_e_e0 = best_energy - state.start_energy
            if state.add_entry is not None:
                coords = np.array([d.get_angle(relaxed) for d in dihedrals])
                state.add_entry(coords, relaxed, best_energy)

    if best_energy < initial_best - 1e-6:
        gain_kcal = (initial_best - best_energy) / KCAL_TO_EV
        logger.info(
            f"Post-BO ring grafting: found lower-energy alternate ring conformer "
            f"(-{gain_kcal:.2f} kcal/mol across {n_valid}/{len(grafts)} valid grafts); "
            f"E: {best_energy}. E-E0: {best_e_e0}"
        )
    else:
        logger.info(
            f"Post-BO ring grafting: evaluated {n_valid}/{len(grafts)} valid alternate-ring "
            f"graft(s); BO ring conformer remained lowest."
        )
    return best_atoms, best_e_e0


# --------------------------------------------------------------------------- #
# Rotamer flips (post-relaxation polish, single-best and ensemble modes)
# --------------------------------------------------------------------------- #
def rotamer_flip_moves(dihedrals: list[DihedralInfo]) -> list[tuple[int, float]]:
    """Eligible ``(rotor index, offset_deg)`` pairs for the rotamer polish.

    Each rotor gets the offsets in ``ROTAMER_POLISH_OFFSETS_DEG`` except those
    equivalent to the current angle under its own symmetry (180 for a phenyl).
    C3-or-higher tops (CF3, tBu, NH3+) are skipped entirely: they have a single
    distinct staggered rotamer, so every offset maps onto itself or onto an
    eclipsed point that relaxes straight back.
    """
    moves = []
    for k, di in enumerate(dihedrals):
        if di.symmetry_order >= 3:
            continue
        period = di.period_deg
        for offset in ROTAMER_POLISH_OFFSETS_DEG:
            r = offset % period
            if min(r, period - r) >= 1.0:
                moves.append((k, offset))
    return moves


def rotamer_flip_start(
    atoms: Atoms, dihedrals: list[DihedralInfo], k: int, offset: float
) -> Atoms | None:
    """Unconstrained copy of ``atoms`` with rotor ``k`` turned by ``offset`` degrees
    (its rotating group moved rigidly), or None if a dihedral is degenerate."""
    from bouquet.clash import DegenerateDihedralError, TorsionGeometry

    trial = atoms.copy()
    trial.set_constraint()
    try:
        # ASE raises ZeroDivisionError measuring a collinear (undefined) torsion.
        angles = np.array([d.get_angle(trial) for d in dihedrals])
        angles[k] += offset
        trial.positions[:] = TorsionGeometry(trial, dihedrals).build(angles)
    except (ZeroDivisionError, DegenerateDihedralError):
        return None
    return trial
