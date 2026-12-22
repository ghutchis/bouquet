"""The Bayesian-optimization conformer search: run state, initial design, the search
loop and the final relaxation (:func:`run_optimization`)."""

from __future__ import annotations

# With annotations evaluated as strings (PEP 563), the heavy numeric stack is only
# touched inside function bodies, so defer it until an optimization actually runs
# (Python 3.15+); see bouquet/__init__.py. The GP/acquisition, collective-move, and
# ensemble machinery now live in the split modules imported below, each of which
# defers its own heavy imports the same way.
__lazy_modules__ = [
    "numpy",
    "torch",
    "ase",
    "ase.calculators.calculator",
]

import functools
import inspect
import itertools
import logging
import time
from collections.abc import Callable
from dataclasses import InitVar, asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator

from bouquet.assess import (
    current_tight_log,
    evaluate_energy,
    evaluate_energy_with_gradient,
    is_failed,
    relax_structure,
    reset_calculators,
    single_point,
    tight_relaxation,
)
from bouquet.calculator import float64_torch_device
from bouquet.clash import build_feasibility
from bouquet.config import (
    DEFAULT_CORE_SEED_SEP_DEG,
    DEFAULT_PRIOR_EXPONENT,
    DEFAULT_RELAXATION_STEPS,
    FAILURE_ENERGY_EV,
    INITIAL_GUESS_STD,
    KCAL_TO_EV,
    ROTAMER_POLISH_MIN_GAIN_KCAL,
    RUN_RESULT_SCHEMA,
    RunOptions,
)
from bouquet.evaluation import GuardStats, evaluate_point, relax_released
from bouquet.geometry import distinct_torsions
from bouquet.io import (
    append_xyz_frame,
    create_certificate_logger,
    create_structure_logger,
    initialize_structure_log,
    save_structure,
    start_xyz_trail,
    write_run_result,
)
from bouquet.priors import DihedralPriorModule, remap_dims
from bouquet.topology import (
    DihedralInfo,
    bonds_broken,
    dihedral_angles,
    dihedral_periods,
    geometry_bond_set,
    partition_core_dihedrals,
    species_changed,
)

if TYPE_CHECKING:
    from rdkit import Chem

# The GP/acquisition, collective-move, and ensemble machinery split out of this
# file; the loop/orchestrator below call into them.
from bouquet.solver_ensemble import (
    expand_ensemble_with_rotamers,
    perform_ensemble_exploration,
    perform_ensemble_relaxation,
    tight_optimize_and_weight,
)
from bouquet.solver_moves import (
    CategoryState,
    CrossoverState,
    LowModeState,
    build_category_groups,
    build_graph_cuts,
    build_ring_graft_candidates,
    category_move,
    evaluate_ring_grafts,
    low_mode_move,
    make_graft_validator,
    propose_gc_crossover,
    rotamer_flip_moves,
    rotamer_flip_start,
)
from bouquet.surrogate import (
    SurrogateSettings,
    feasible_pool_seed,
    fold_periods,
    periods_deg_array,
    select_next_point,
)

logger = logging.getLogger(__name__)


def _get_device() -> torch.device:
    """Get the appropriate torch device (CUDA if available, else CPU)."""
    return torch.device(float64_torch_device())


@dataclass(slots=True)
class OptimizationState:
    """Tracks the state of a Bayesian optimization run."""

    start_atoms: Atoms
    start_coords: np.ndarray
    start_energy: float
    # Observations live in pre-sized buffers grown once per phase (see reserve /
    # _append_observation) so accumulating N points is O(N) copy cost, not O(N^2).
    # They are exposed as index-aligned tensors via the observed_coords /
    # observed_energies / observed_gradients properties below; the constructor
    # takes the initial rows through these InitVar parameters (kwarg names differ
    # from the properties to avoid shadowing them).
    initial_coords: InitVar[torch.Tensor]  # Shape: (n_initial, n_dihedrals)
    initial_energies: InitVar[torch.Tensor]  # Shape: (n_initial,)
    # dE/dtheta (eV/rad) per observation, index-aligned with the tensors above;
    # NaN where the gradient is unavailable (failed eval, or use_gradients off).
    # None keeps gradients unrecorded entirely (never appended to in that case).
    initial_gradients: InitVar[torch.Tensor | None] = None  # (n_initial, n_dihedrals)
    # Per-observation Atoms, aligned index-for-index with the observed_* tensors.
    observed_atoms: list[Atoms] = field(default_factory=list)
    device: torch.device = field(default_factory=_get_device)
    init_steps: int = 0
    # Energy evaluations an earlier stage of the same run already spent (Stage 1 of
    # --core-first); every reported call count (n_calls) includes them.
    call_offset: int = 0
    # 0-based BO step of the last best-so-far improvement; None until the BO loop
    # improves on the initial observations (including when it runs no steps).
    best_step: int | None = None
    # Species guard: the covalent bond set of the initial structure, used as the
    # reference for both directions of connectivity change (None disables both
    # checks). Rejected evaluations get a failure energy so they're never selected.
    #
    # opts.species_guard (default on) rejects geometries that gained a bond -- a
    # relaxation that drove atoms through each other. This is not a rare edge
    # case: in the d=8-12 benchmark it was an absorbing state, one run entering
    # it at step 0 and spending 1159 of 1232 steps there, and one such run was
    # reported as a *success* at -4856 kcal/mol.
    #
    # opts.retain_bonds (--retain-bonds, default off) additionally rejects
    # geometries that lost a bond. Left opt-in because dissociation is sometimes
    # legitimate chemistry on these surfaces (zwitterion proton transfer), so
    # forcing it on would change answers for reasons unrelated to the collapse.
    required_bonds: set | None = None
    guard_stats: GuardStats = field(default_factory=GuardStats)
    # E-E0 (eV) of the final constrained relaxation, for result.json; None until the
    # single-best finish runs it (the ensemble finish usually does not).
    e_e0_constrained: float | None = None
    # Final re-rank summary for result.json (see _rerank_distinct_minima); None when
    # it did not run (disabled, ensemble finish, or nothing to re-rank).
    rerank: dict | None = None
    # Steric-clash feasibility test restricting the acquisition domain to the
    # clash-free region (None searches the full torsion box). See bouquet.clash.
    clash_feasibility: Callable | None = None
    add_entry: Callable | None = None
    # Optional per-BO-step stopping-rule certificate logger (see
    # _run_optimization_loop / io.create_certificate_logger). When set, each step
    # logs mu_min/lb/alpha_max alongside e_eval/e_best/n_calls/wall_s, one lower
    # bound per beta in opts.cert_betas.
    cert_log: Callable | None = None
    # The run's search/surrogate/move settings. The fields below hold only what is
    # resolved from them at run time (the "auto" choices) and mutable run state.
    opts: RunOptions = field(default_factory=RunOptions)
    # Hyperparameters of the last cold gradient-GP fit, reused (frozen) on the
    # condition-only steps of the refit schedule (see _run_optimization_loop).
    grad_gp_hypers: dict | None = None
    # The acquisition GP's settings, fixed for the run (built from opts with the
    # resolved lengthscale prior and the molecule's symmetry orders).
    surrogate: SurrogateSettings = field(default_factory=SurrogateSettings)

    # Collective moves and crossover: resolved settings, RNGs and tallies.
    lowmode: LowModeState = field(default_factory=LowModeState)
    category: CategoryState = field(default_factory=CategoryState)
    crossover: CrossoverState = field(default_factory=CrossoverState)

    # PiBO: the prior and its current (decaying) exponent.
    prior_module: DihedralPriorModule | None = None
    prior_exponent: float = DEFAULT_PRIOR_EXPONENT
    # Exact per-dihedral rotational symmetry orders (m_j in {1, 2, 3, 6});
    # each dihedral j has irreducible period 360 / m_j degrees.
    symmetry_orders: tuple[int, ...] | None = None

    # Observation buffers: pre-sized tensors whose first `_n` rows are the logical
    # observations (exposed via the observed_* properties). init=False -- populated
    # from the InitVar args in __post_init__ and grown by reserve().
    _coords_buf: torch.Tensor = field(init=False, repr=False, default=None)
    _energies_buf: torch.Tensor = field(init=False, repr=False, default=None)
    _grads_buf: torch.Tensor | None = field(init=False, repr=False, default=None)
    _n: int = field(init=False, repr=False, default=0)

    def __post_init__(
        self,
        initial_coords: torch.Tensor,
        initial_energies: torch.Tensor,
        initial_gradients: torch.Tensor | None,
    ) -> None:
        # Adopt the initial rows as the starting buffers; reserve() grows them in
        # place (exact, single allocation per phase) as observations are appended.
        self._n = int(initial_coords.shape[0])
        self._coords_buf = initial_coords.clone()
        self._energies_buf = initial_energies.clone()
        self._grads_buf = None if initial_gradients is None else initial_gradients.clone()

    @property
    def observed_coords(self) -> torch.Tensor:
        """Observed dihedral coordinates, shape (n_observations, n_dihedrals)."""
        return self._coords_buf[: self._n]

    @property
    def observed_energies(self) -> torch.Tensor:
        """Observed relative energies, shape (n_observations,)."""
        return self._energies_buf[: self._n]

    @property
    def observed_gradients(self) -> torch.Tensor | None:
        """Observed dE/dtheta (n_observations, n_dihedrals), or None if unrecorded."""
        return None if self._grads_buf is None else self._grads_buf[: self._n]

    @property
    def n_calls(self) -> int:
        """Cumulative energy evaluations of the run, earlier stages included."""
        return self.call_offset + self._n

    @property
    def use_gradients(self) -> bool:
        """Whether evaluations record dE/dtheta for the gradient-enhanced GP."""
        return self.opts.use_gradients

    @property
    def best_index(self) -> int:
        """Index of the lowest-energy observation."""
        return int(self.observed_energies.argmin().item())

    @property
    def best_energy(self) -> float:
        """Lowest observed relative energy (eV)."""
        return self.observed_energies.min().item()

    @property
    def incumbent_atoms(self) -> Atoms:
        """Structure of the lowest-energy observation."""
        return self.observed_atoms[self.best_index]

    def reserve(self, additional: int) -> None:
        """Ensure room for ``additional`` more observations without reallocating.

        Grows the observation buffers once, to exactly ``_n + additional`` rows (a
        single copy), when they are too small; a no-op otherwise. Call it at the
        start of each append phase (the initial guesses and the BO loop, whose
        sizes are known up front) so the per-append writes never reallocate --
        keeping accumulation O(N) instead of the O(N^2) of a per-append torch.cat.
        """
        need = self._n + additional
        if self._coords_buf.shape[0] >= need:
            return
        d = self._coords_buf.shape[1]

        def _grown(buf: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
            new = buf.new_empty(shape)
            new[: self._n] = buf[: self._n]
            return new

        self._coords_buf = _grown(self._coords_buf, (need, d))
        self._energies_buf = _grown(self._energies_buf, (need,))
        if self._grads_buf is not None:
            self._grads_buf = _grown(self._grads_buf, (need, d))

    def record(
        self,
        coords: np.ndarray,
        energy: float,
        atoms: Atoms,
        gradient: np.ndarray | None = None,
    ) -> None:
        """Record an evaluation: append it as an observation (relative energy) and
        write it to the structure log (absolute energy ``energy``, eV)."""
        self._append_observation(coords, energy - self.start_energy, atoms, gradient)
        if self.add_entry is not None:
            self.add_entry(coords, atoms, energy)

    def log_structure(self, atoms: Atoms, energy: float, dihedrals: list[DihedralInfo]) -> None:
        """Write a structure (absolute energy, eV) to the structure log without
        recording it as an observation (e.g. final relaxations, polish, grafts)."""
        if self.add_entry is not None:
            self.add_entry(dihedral_angles(atoms, dihedrals), atoms, energy)

    def fold_periods(
        self, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor | float, np.ndarray | float]:
        """:func:`bouquet.surrogate.fold_periods` for this run's dihedrals."""
        return fold_periods(self.symmetry_orders, self.observed_coords.shape[1], dtype, device)

    def valid_indices(self, cutoff_eV: float = FAILURE_ENERGY_EV) -> torch.Tensor:
        """Indices of observations below the relative-energy failure cutoff (drops
        the ~1000 eV failure sentinels, which would wreck a GP fit)."""
        return torch.nonzero(self.observed_energies < cutoff_eV, as_tuple=False).flatten()

    def _append_observation(
        self,
        coords: np.ndarray,
        energy: float,
        atoms: Atoms,
        gradient: np.ndarray | None = None,
    ) -> None:
        """Append a new observation, keeping observed_atoms index-aligned.

        Writes into the pre-sized buffers (see reserve); it only reallocates if the
        caller under-reserved, so the common path -- a phase-level reserve followed
        by that phase's appends -- does no per-append copy.

        Args:
            coords: Dihedral coordinates as numpy array
            energy: Relative energy value
            atoms: Structure at this observation (copied for retention)
            gradient: Optional dE/dtheta (eV/rad) for each dihedral; stored as
                NaN when not provided so the gradient tensor stays index-aligned.
                Ignored when gradients are unrecorded (``observed_gradients`` None).
        """
        self.reserve(1)  # no-op after a phase-level reserve; safety net otherwise
        i = self._n
        self._coords_buf[i] = torch.as_tensor(coords, dtype=torch.float64, device=self.device)
        self._energies_buf[i] = energy
        if self._grads_buf is not None:
            if gradient is None:
                self._grads_buf[i] = torch.nan
            else:
                self._grads_buf[i] = torch.as_tensor(
                    np.asarray(gradient, dtype=float),
                    dtype=torch.float64,
                    device=self.device,
                )
        self._n = i + 1
        self.observed_atoms.append(atoms.copy())


@dataclass(frozen=True, slots=True)
class _StageContinuation:
    """What a later stage of one run (Stage 2 of ``--core-first``) inherits from
    the stage before it, so the run keeps one reference structure and one record."""

    e0: float  # the run's reference energy: the relaxed input structure (eV)
    calls: int  # energy evaluations the earlier stage already spent
    start_energy: float  # absolute energy (eV) of the start geometry handed over
    reference_bonds: set  # the run's connectivity reference (from the relaxed input)

    def admits(self, atoms: Atoms, energy: float) -> bool:
        """Whether a re-relaxed start may replace the handed-over one: the
        relaxation succeeded, kept the reference connectivity and did not raise
        the energy."""
        return (
            not is_failed(energy)
            and energy <= self.start_energy
            and not species_changed(atoms, self.reference_bonds)
        )


def _require_start_energy(energy: float) -> None:
    """Stop the run if its start structure could not be evaluated.

    Every energy of the run is relative to the start's. Measured from the failure
    sentinel, failed points would sit at zero and pass for real ones.
    """
    if is_failed(energy):
        raise RuntimeError(
            "The energy of the starting structure could not be computed, so the search has "
            "no reference. Check the geometry, --charge and --spin, or try another --seed."
        )


def _setup_initial_state(
    atoms: Atoms,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relax_calc: Calculator,
    relax: bool,
    out_dir: Path | None,
    opts: RunOptions | None = None,
    continuation: _StageContinuation | None = None,
    log_coords: Callable[[np.ndarray, Atoms], np.ndarray] | None = None,
) -> OptimizationState:
    """Perform initial relaxation, evaluate starting point, and set up logging.

    Args:
        atoms: Atoms object with the initial geometry
        dihedrals: List of dihedral angles to modify
        calc: Calculator for energy evaluation
        relax_calc: Calculator used for geometry relaxation
        relax: Whether to relax non-dihedral degrees of freedom
        out_dir: Output path for logging information
        opts: The run's settings (default ``RunOptions()``). With
            ``opts.use_gradients`` the start also records dE/dtheta, so it
            contributes a gradient observation like every other point.
        continuation: The earlier stage this run continues (Stage 2 of
            ``--core-first``). Every E-E0 is then measured from its ``e0`` rather
            than from ``atoms``, ``relaxed.xyz`` keeps the earlier stage's start,
            and the start relaxation is kept only if ``continuation.admits`` it.
            The structure log is appended to rather than started afresh.
        log_coords: Maps a searched point ``(coords, atoms)`` to the coordinates
            written to the structure log. Stage 1 of ``--core-first`` searches a
            subset of the dihedrals but logs all of them, so its rows line up with
            Stage 2's; ``None`` logs the searched coordinates.

    Returns:
        OptimizationState with initial values
    """
    opts = opts if opts is not None else RunOptions()
    use_gradients = opts.use_gradients
    if relax:
        logger.info("Initial relaxation")
        relaxed_energy, init_atoms = relax_structure(
            atoms, calc, relax_calc, DEFAULT_RELAXATION_STEPS
        )
        if continuation is None:
            if out_dir is not None:
                save_structure(out_dir, init_atoms, "relaxed.xyz")
        elif not continuation.admits(init_atoms, relaxed_energy):
            # A failed, connectivity-changing or uphill relaxation must not replace
            # the earlier stage's incumbent (and may have poisoned the calculator).
            logger.info("Continuation relaxation rejected; keeping the incumbent as is.")
            reset_calculators(calc, relax_calc)
            init_atoms = atoms
    else:
        init_atoms = atoms

    # Evaluate initial point (with dE/dtheta when gradients are enabled, so the
    # start contributes a gradient observation like every other point). When
    # relax=True we already relaxed init_atoms above, so evaluate directly at
    # its geometry without repeating a redundant 10-step relaxation.
    start_coords = dihedral_angles(init_atoms, dihedrals)
    logger.info(f"Initial dihedral angles: {start_coords}")
    if use_gradients:
        start_energy, start_atoms, start_gradient = evaluate_energy_with_gradient(
            start_coords, init_atoms, dihedrals, calc, relax_calc, relax=False
        )
    else:
        start_energy, start_atoms = evaluate_energy(
            start_coords, init_atoms, dihedrals, calc, relax_calc, relax=False
        )
        start_gradient = np.full(len(start_coords), np.nan, dtype=float)
    logger.info(f"Computed initial energy: {start_energy}")
    start_eval = start_energy
    if continuation is not None:
        start_energy = continuation.e0
    else:
        _require_start_energy(start_energy)

    # Set up logging if an output directory (or an explicit structure-log path,
    # used by the kernel benchmarks to collect every trial's trail) is provided.
    add_entry = None
    if out_dir is not None or opts.structure_log_path is not None:
        log_path, ens_path = initialize_structure_log(
            out_dir, opts.structure_log_path, append=continuation is not None
        )
        add_entry = create_structure_logger(log_path, ens_path, start_energy)
        if log_coords is not None:
            log_entry = add_entry

            def add_entry(coords, atoms: Atoms, energy: float) -> None:
                log_entry(log_coords(coords, atoms), atoms, energy)

        add_entry(start_coords, start_atoms, start_eval)

    device = _get_device()
    symmetry_orders = tuple(d.symmetry_order for d in dihedrals)
    state = OptimizationState(
        start_atoms=start_atoms,
        start_coords=start_coords,
        start_energy=start_energy,
        init_steps=0,
        initial_coords=torch.tensor(np.asarray([start_coords]), dtype=torch.float64, device=device),
        initial_energies=torch.tensor(
            [start_eval - start_energy], dtype=torch.float64, device=device
        ),
        # Start-point gradient (real dE/dtheta when use_gradients, else NaN),
        # index-aligned with the energy/coord tensors.
        initial_gradients=torch.tensor(
            np.asarray([start_gradient]), dtype=torch.float64, device=device
        ),
        opts=opts,
        device=device,
        add_entry=add_entry,
        symmetry_orders=symmetry_orders,
        surrogate=SurrogateSettings.from_run_options(
            opts,
            lengthscale_prior=opts.resolve_lengthscale_prior(len(dihedrals)),
            symmetry_orders=symmetry_orders,
        ),
    )
    # Keep observed_atoms aligned with the initial [0.0] observation.
    state.observed_atoms.append(start_atoms.copy())
    return state


def plan_initial_points(
    prior_module: DihedralPriorModule,
    n_dihedrals: int,
    start_coords: np.ndarray,
    init_steps: int,
    grid_budget: int,
    seed: int,
    max_points: int | None = None,
    symmetry_orders: tuple[int, ...] | list[int] | None = None,
) -> np.ndarray:
    """Plan initial dihedral guesses from the peaks of a dihedral prior.

    Builds either a systematic grid over the prior's peaks (when the full
    Cartesian product of per-axis modes fits within ``grid_budget``) or a
    weighted random sample from those peaks (when it does not, or when
    ``init_steps`` points are wanted from a large space). Dihedrals with a
    uniform prior carry their starting-geometry angle in the systematic grid
    (the start geometry comes from ETKDG or supplied conformers, so it is
    physically realistic) and are drawn uniformly at random when sampling.

    The systematic grid is ordered **best-first** by descending joint prior
    weight (the product of the per-axis mode weights), so the most probable mode
    combinations are evaluated first. This improves anytime behavior and means
    that truncating to ``max_points`` keeps the most probable conformers.

    Args:
        prior_module: Prior whose peaks seed the guesses (see ``peak_modes``).
        n_dihedrals: Number of dihedral dimensions.
        start_coords: Starting dihedral angles (degrees), used to fill
            uniform-prior dimensions in the systematic grid.
        init_steps: Number of guesses to draw when sampling.
        grid_budget: Maximum systematic grid size before falling back to
            sampling.
        seed: Random seed for the sampling fallback.
        max_points: Optional cap on the number of guesses returned. For the
            systematic grid this truncates to the ``max_points`` highest-weight
            mode combinations (leaving budget for later refinement); for sampling
            it caps the number of draws.
        symmetry_orders: Per-dihedral rotational symmetry orders; guesses are
            wrapped to each dihedral's period ``360 / m``.

    Returns:
        Array of shape ``(n_points, n_dihedrals)`` in degrees, each in
        ``[0, 360 / m)``.
    """
    axes, uniform_dims = prior_module.peak_modes()
    start_coords = np.asarray(start_coords, dtype=float)
    periods_deg = periods_deg_array(n_dihedrals, symmetry_orders)
    rng = np.random.default_rng(seed)

    grid_size = 1
    for _dims, candidates in axes:
        grid_size *= len(candidates)

    # Systematic grid over every peak combination (uniform dims keep their
    # start angle, so the only variation there comes from the optimizer).
    if axes and grid_size <= grid_budget:
        candidate_lists = [candidates for _dims, candidates in axes]
        # Evaluate the most probable mode combinations first: the joint weight is
        # the product of each axis's mode weight. Best-first ordering makes the
        # early-budget points the likely conformers and makes truncation principled.
        combos = sorted(
            itertools.product(*candidate_lists),
            key=lambda combo: float(np.prod([w for _v, w in combo])),
            reverse=True,
        )
        points = []
        seen = set()
        for combo in combos:
            pt = start_coords.copy()
            for (dims, _c), (values, _w) in zip(axes, combo):
                for dim, val in zip(dims, values):
                    pt[dim] = val
            pt = pt % periods_deg
            key = tuple(np.round(pt, 3))
            if key in seen:
                continue
            seen.add(key)
            points.append(pt)
            if max_points is not None and len(points) >= max_points:
                break
        return np.array(points)

    # Weighted sampling from the peaks. With no peaked axes at all this degrades
    # to uniform-random guesses, so "peaks" still yields a spread of points.
    axis_weights = [
        np.array([w for _v, w in candidates], dtype=float) for _dims, candidates in axes
    ]
    axis_weights = [w / w.sum() for w in axis_weights]

    target = init_steps if max_points is None else min(init_steps, max_points)
    points = []
    seen = set()
    max_attempts = max(20 * target, 100)
    for _ in range(max_attempts):
        if len(points) >= target:
            break
        pt = start_coords.copy()
        for d in uniform_dims:
            pt[d] = rng.uniform(0.0, float(periods_deg[d]))
        for (dims, candidates), weights in zip(axes, axis_weights):
            values, _w = candidates[rng.choice(len(candidates), p=weights)]
            for dim, val in zip(dims, values):
                pt[dim] = val
        pt = pt % periods_deg
        # Dedup on rounded coordinates: independent draws collide when peaks are
        # few, but distinct uniform-dim values keep otherwise-equal points apart.
        key = tuple(np.round(pt, 3))
        if key in seen:
            continue
        seen.add(key)
        points.append(pt)

    if not points:
        return np.empty((0, n_dihedrals))
    return np.array(points)


# Perturbation widths tried, in order, when resampling clashed initial guesses.
# Starts at the ordinary INITIAL_GUESS_STD so a molecule whose guesses are already
# feasible behaves exactly as before, then narrows. Narrowing is guaranteed to
# succeed eventually because the start geometry is itself feasible -- and it has to
# narrow, because on a crowded molecule the feasible fraction collapses with width:
# on one crowded d=12 molecule it is 4.8% at 90 degrees but 72% at 15, and on a
# bulkier one 0.2% at 90 versus 72% at 15. Resampling at a fixed 90 degrees
# therefore starves the initial design exactly where the search can least afford it.
_INIT_RESAMPLE_WIDTHS = (INITIAL_GUESS_STD, 60.0, 45.0, 30.0, 20.0, 15.0, 10.0)
# Oversampling factor per round: draw more than the shortfall so a round with a low
# acceptance rate can still fill the quota.
_INIT_RESAMPLE_OVERSAMPLE = 4


def _screen_initial_guesses(
    state: OptimizationState,
    guesses: list[np.ndarray],
    rng_seed: int,
    label: str,
) -> list[np.ndarray]:
    """Replace clashed initial guesses with feasible ones drawn near the start.

    Keeps the requested number of guesses: infeasible ones are resampled rather
    than dropped, so the initial design does not silently shrink. Resampling
    ANNEALS the perturbation width (see ``_INIT_RESAMPLE_WIDTHS``) instead of
    retrying at a fixed one -- a narrow feasible guess is worth far more than no
    guess, and infinitely more than a clashed one, which would be rejected anyway
    and can leave the calculator in a broken state.

    The trade is diversity: a guess drawn at 15 degrees explores less than one at
    90. That is the right trade only because the alternative on these molecules is
    not a wider guess, it is no guess at all.
    """
    feasible = state.clash_feasibility
    guess_array = np.asarray(guesses, dtype=float)
    keep = feasible(guess_array)
    n_wanted = len(guess_array)
    kept = list(guess_array[keep])

    rng = np.random.default_rng(rng_seed + 1)
    widths_used = []
    for width in _INIT_RESAMPLE_WIDTHS:
        if len(kept) >= n_wanted:
            break
        shortfall = n_wanted - len(kept)
        draw = (
            rng.normal(
                state.start_coords,
                width,
                size=(shortfall * _INIT_RESAMPLE_OVERSAMPLE, guess_array.shape[1]),
            )
            % 360.0
        )
        accepted = draw[feasible(draw)]
        if len(accepted):
            kept.extend(accepted[:shortfall])
            widths_used.append(width)

    n_rejected = n_wanted - int(keep.sum())
    kept = kept[:n_wanted]
    if n_rejected:
        detail = (
            f" (resampled at {'/'.join(f'{w:g}' for w in widths_used)} deg)" if widths_used else ""
        )
        logger.info(
            f"Clash constraint: {n_rejected} of {n_wanted} initial guesses "
            f"({label}) were sterically infeasible; {len(kept) - int(keep.sum())} "
            f"resampled{detail}, {len(kept)} usable."
        )
    if len(kept) < n_wanted:
        # Only screened points are returned: a rejected guess is never sent to the
        # calculator (it could poison the SCF restart). With none left, the search
        # simply continues from the start observation already in the state.
        logger.warning(
            f"Clash constraint: only {len(kept)} of {n_wanted} initial guesses "
            f"({label}) are feasible"
            + ("; continuing from the start structure alone." if not kept else ".")
        )
    return kept


def _evaluate_initial_guesses(
    state: OptimizationState,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relax_calc: Calculator,
    relax: bool,
    init_steps: int,
    seed: int,
    initial_conformers: list[Atoms] | None,
    initial_dihedrals: np.ndarray | None = None,
) -> None:
    """Evaluate initial guesses and update state in-place.

    Precedence: provided conformers, then planned guesses (ETKDG clusters or prior peaks,
    ``initial_dihedrals``), then random Gaussian guesses around the start.

    Args:
        state: Optimization state to update
        dihedrals: List of dihedral angles to modify
        calc: Calculator for energy evaluation
        relax_calc: Calculator used for geometry relaxation
        relax: Whether to relax non-dihedral degrees of freedom
        init_steps: Number of random guesses if no conformers/peaks provided
        seed: Random seed for random sampling
        initial_conformers: Optional list of conformer structures
        initial_dihedrals: Optional array of dihedral guesses (degrees),
            shape (n_points, n_dihedrals), e.g. from ``plan_initial_points``
    """
    # Build the list of guess angles (degrees) once, per the precedence above;
    # only the source and a log label differ, so a single evaluation loop follows.
    # Conformer angles are used as reported by get_angle; peak/random guesses are
    # wrapped to [0, 360) so standardization later sees a consistent range.
    periods_deg = dihedral_periods(dihedrals)
    if initial_conformers is not None:
        guesses = [dihedral_angles(conformer, dihedrals) for conformer in initial_conformers]
        label, plural = "provided conformer", "provided conformers"
    elif initial_dihedrals is not None:
        guesses = [np.asarray(g, dtype=float) % periods_deg for g in initial_dihedrals]
        # Planned by ETKDG clustering or from the prior peaks (see pipeline).
        label, plural = "planned initial guess", "planned initial guesses"
    else:
        rng = np.random.default_rng(seed)
        guess_std = np.minimum(INITIAL_GUESS_STD, periods_deg / 2.0)
        guesses = list(
            rng.normal(state.start_coords, guess_std, size=(init_steps, len(dihedrals)))
            % periods_deg
        )
        label, plural = "random initial guess", "random initial guesses"

    # Screen the initial guesses through the same feasibility region as the BO
    # candidates. This is not a nicety: the random init design is drawn blind, so
    # it is the most likely source of a badly clashed geometry, and evaluating one
    # can leave the calculator in a broken state that corrupts the whole run (see
    # reset_calculators). Conformer guesses are screened too: only their TORSIONS
    # transfer -- evaluate_point rebuilds every guess on state.start_atoms -- so a
    # vetted conformer can still clash once its angles land on the start geometry.
    # User-provided seeds are never replaced by random draws; a clashed one is
    # dropped.
    if state.clash_feasibility is not None and guesses:
        if initial_conformers is not None:
            keep = np.asarray(state.clash_feasibility(np.asarray(guesses)), dtype=bool)
            if not keep.all():
                logger.warning(
                    f"Clash constraint: dropped {int((~keep).sum())} of {len(guesses)} "
                    f"provided conformers whose torsions clash on the start structure."
                )
            guesses = [g for g, ok in zip(guesses, keep) if ok]
        else:
            guesses = _screen_initial_guesses(state, guesses, rng_seed=seed, label=label)

    state.init_steps = len(guesses)
    state.reserve(len(guesses))  # size the buffers once for this phase's appends
    logger.info(f"Evaluating {state.init_steps} initial guesses ({plural})")
    for i, guess in enumerate(guesses):
        energy, cur_atoms, gradient = evaluate_point(
            state, guess, dihedrals, calc, relax_calc, relax
        )
        rel_energy = energy - state.start_energy
        logger.info(
            f"Evaluated {label} {i + 1: >3}/{state.init_steps}. Energy-E0: {rel_energy:12.6f}"
        )
        state.record(guess, energy, cur_atoms, gradient)


def _grad_gp_refit_decision(
    step: int,
    use_gradients: bool,
    dense_until: int,
    grad_gp_hypers: dict | None,
) -> tuple[dict | None, bool]:
    """Decide the gradient-GP fit mode for one BO step.

    Returns ``(frozen_hypers, capture_hypers)`` for :func:`select_next_point`:
    - ``frozen_hypers`` is None on a cold fit (optimize fresh hyperparameters) or
      the stored hyperparameters on a condition-only update (reuse them, no Adam).
    - ``capture_hypers`` asks for the fitted hyperparameters back, only when a cold
      fit runs under the freeze schedule (so a later step can freeze on them).

    Steps past the dense phase (``step >= dense_until > 0``) condition on the frozen
    hyperparameters once a cold fit has stored them; every other step cold-fits.
    See the schedule notes in ``_run_optimization_loop`` and ``fit_gradient_gp``.
    """
    schedule_active = use_gradients and dense_until > 0
    frozen = schedule_active and grad_gp_hypers is not None and step >= dense_until
    return (grad_gp_hypers if frozen else None), (schedule_active and not frozen)


def _log_improvement_geometry(
    state: OptimizationState,
    atoms: Atoms,
    kind: str,
    n_calls: int | None = None,
    e_e0_eV: float | None = None,
) -> None:
    """Append one geometry frame to the benchmark geometry trail (no-op if off).

    ``kind`` is ``init_best`` (best after the initial guesses), ``improvement``
    (a new best-so-far during the BO loop), or ``final`` (the unconstrained-relaxed
    best). ``n_calls`` aligns the frame with the certificate CSV (n_calls there is
    the cumulative evaluation count); it defaults to the current observation count.
    Energies are relative eV (the e_e0 convention).
    """
    if state.opts.geom_log_path is None:
        return
    if n_calls is None:
        n_calls = state.n_calls
    if e_e0_eV is None:
        e_e0_eV = state.best_energy
    comment = f"n_calls={n_calls} e_e0_eV={e_e0_eV:.6f} kind={kind}"
    append_xyz_frame(state.opts.geom_log_path, atoms, comment)


def _run_optimization_loop(
    state: OptimizationState,
    n_steps: int,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relax_calc: Calculator,
    relax: bool,
    out_dir: Path | None,
    seed: int = 0,
) -> None:
    """Run the Bayesian optimization loop, updating state in-place.

    Args:
        state: Optimization state to update
        n_steps: Number of optimization steps to perform
        dihedrals: List of dihedral angles to modify
        calc: Calculator for energy evaluation
        relax_calc: Calculator used for geometry relaxation
        relax: Whether to relax non-dihedral degrees of freedom
        out_dir: Output path for saving best structure
    """
    # Gradient-GP hyperparameter refit schedule. A full fit runs ~200 Choleskys and
    # its cost grows steeply with the observation count, so fitting every step
    # dominates the run late on. Instead: full (cold) fits for the first
    # `dense_until` BO steps -- hyperparameters move most early and the matrices are
    # still small -- then FREEZE them and only re-condition, which folds each new
    # point in under the frozen hyperparameters for one Cholesky instead of ~200
    # (a cold fit vs. a condition-only update, selected per step below via
    # `gp_frozen_hypers`). Every fit is cold: warm-starting from the previous
    # hyperparameters drifts them and degrades the search. The opt-out
    # `dense_until=0` refits every step -- the slow full-gradient reference. See
    # fit_gradient_gp.
    dense_until = max(0, state.opts.grad_refit_dense_until)

    # current_best.xyz is the best structure so far. Seed it with the incumbent after
    # the initial guesses: the loop below rewrites it only when a BO step improves,
    # so a run whose best stays the start or an initial guess would otherwise end
    # without the file (or keep a stale one from an earlier run in a reused out_dir).
    if out_dir is not None:
        save_structure(out_dir, state.incumbent_atoms, "current_best.xyz")

    # Geometry trail (benchmark): snapshot the best after the initial guesses, so a
    # global minimum already found in the init phase is captured before any BO step.
    best_idx = state.best_index
    _log_improvement_geometry(
        state,
        state.observed_atoms[best_idx],
        "init_best",
        n_calls=state.call_offset + best_idx + 1,
        e_e0_eV=state.observed_energies[best_idx].item(),
    )

    # The loop appends exactly one observation per step, so size the buffers once.
    state.reserve(n_steps)

    loop_start = time.perf_counter()
    for step in range(n_steps):
        # Per-step gradient-GP cost: a cold full fit vs. a condition-only update that
        # reuses the frozen hyperparameters and runs no Adam (see the schedule notes
        # above and _grad_gp_refit_decision).
        frozen_hypers, capture_hypers = _grad_gp_refit_decision(
            step, state.use_gradients, dense_until, state.grad_gp_hypers
        )

        # Collective moves: with some probability (past a warmup) this step is replaced
        # by a committed move + UNCONSTRAINED relax that combines selection and
        # evaluation, so it short-circuits the standard step. Two flavors, tried in
        # order; at most one is committed per step (a rejected category move still lets
        # the low-mode move roll):
        #   category move -- tie same-SMARTS-category dihedrals (a chemistry-defined
        #                    embedding, available from step 0); takes precedence.
        #   low-mode move -- kick along a data-derived PCA soft mode.
        collective_result = None
        used_gc = False
        t_select = t_eval = t_collective = 0.0
        certificate: dict = {}  # posterior fields, filled when a GP selected the point
        for move, move_state, warmup in (
            (category_move, state.category, state.opts.category_warmup),
            (low_mode_move, state.lowmode, state.opts.lowmode_warmup),
        ):
            if (
                collective_result is None
                and move_state.prob > 0  # the move's rng is set whenever prob > 0
                and len(state.observed_energies) >= warmup
                and move_state.rng.random() < move_state.prob
            ):
                _t0 = time.perf_counter()
                collective_result = move(state, dihedrals, calc, relax_calc, move_state.rng)
                t_collective += time.perf_counter() - _t0
                if collective_result is not None:
                    move_state.count += 1

        if collective_result is not None:
            next_coords, cur_atoms, energy = collective_result
            gradient = None
            # Collective (low-mode / category) step: no GP fit or acquisition ran, so
            # there is no posterior to certify (mu_min/alpha_max/lb stay blank). The
            # whole cost is the committed kick + UNCONSTRAINED relax (GFN2), which has
            # its own t_collective bucket.
        else:
            # ---- standard BO step (or scheduled graph-subtree crossover) ----
            next_coords = None
            _t0 = time.perf_counter()
            if (
                state.crossover.every > 0
                and step >= state.opts.gc_warmup
                and step % state.crossover.every == 0
            ):
                next_coords = propose_gc_crossover(state, dihedrals)
                if next_coords is not None:
                    # No GP fit ran on a GC step, so there are no posterior fields.
                    used_gc = True
                    state.crossover.count += 1
            if next_coords is None:
                # Time the two cost centers separately: GP fit/condition + acquisition
                # optimization (t_select) vs the xTB energy evaluation + relaxation (t_eval).
                result = select_next_point(
                    state.observed_coords,
                    state.observed_energies,
                    state.surrogate,
                    prior_module=state.prior_module,
                    prior_exponent=state.prior_exponent,
                    observed_gradients=state.observed_gradients,
                    use_gradients=state.use_gradients,
                    gp_frozen_hypers=frozen_hypers,
                    return_hypers=capture_hypers,
                    return_certificate=state.cert_log is not None,
                    feasible=state.clash_feasibility,
                    feasible_seed_offset=feasible_pool_seed(seed, step),
                )
                next_coords = result.candidate_deg
                if result.gp_hypers is not None:  # a cold fit: carry it forward to freeze
                    state.grad_gp_hypers = result.gp_hypers
                if result.certificate is not None:
                    certificate = result.certificate
            t_select = time.perf_counter() - _t0

            _t0 = time.perf_counter()
            energy, cur_atoms, gradient = evaluate_point(
                state, next_coords, dihedrals, calc, relax_calc, relax
            )
            t_eval = time.perf_counter() - _t0
        rel_energy = energy - state.start_energy
        logger.info(
            f"Evaluated energy in step {step + 1: >3}/{n_steps}. Energy-E0: {rel_energy:12.6f}"
        )

        if rel_energy < state.best_energy:
            state.best_step = step
            if used_gc:
                state.crossover.best_count += 1
            if out_dir is not None:
                save_structure(out_dir, cur_atoms, "current_best.xyz")
            # Geometry trail: this BO point is a new best-so-far. n_calls matches the
            # certificate row about to be logged (post-append observation count).
            _log_improvement_geometry(
                state,
                cur_atoms,
                "improvement",
                n_calls=state.n_calls + 1,
                e_e0_eV=rel_energy,
            )

        state.record(next_coords, energy, cur_atoms, gradient)

        # Per-step stopping-rule certificate row. The posterior fields come from
        # selection (GP fit on data through step-1, predicting this step); pair it
        # with this step's realized outcome. n_calls counts cumulative energy
        # evaluations (start + initial guesses + BO steps so far) -- the real cost
        # axis -- which equals the post-append observation count. t_select is the GP +
        # acquisition (or GC proposal), t_eval the energy + relaxation, and t_collective
        # any collective attempt, including one that failed and fell through to a
        # standard step, so the three reconcile with wall_s.
        if state.cert_log is not None:
            state.cert_log(
                step,
                rel_energy,
                state.best_energy,
                state.n_calls,
                time.perf_counter() - loop_start,
                {
                    **certificate,
                    "t_select": t_select,
                    "t_eval": t_eval,
                    "t_collective": t_collective,
                },
            )

        # Decay prior exponent
        if state.prior_module is not None:
            state.prior_exponent *= state.opts.prior_exponent_decay

    for line in (
        state.lowmode.summary(n_steps),
        state.category.summary(n_steps),
        state.crossover.summary(n_steps),
    ):
        if line:
            logger.info(line)


def _write_run_result(
    out_dir: Path | None,
    state: OptimizationState | None,
    *,
    n_dihedrals: int,
    e_e0_final: float,
    ensemble: list | None,
    t_start: float,
    start_energy: float | None = None,
    core_first_meta: dict | None = None,
) -> None:
    """Write ``out_dir/result.json``: the run's outcome in machine-readable form.

    Benchmark harnesses read this instead of scraping ``runtime.log``. Energies are
    in eV; ``e_e0_*`` are relative to the relaxed start structure. ``state`` is None
    on the zero-rotor path, which has no search to report and passes its
    ``start_energy`` explicitly; otherwise it comes from ``state``.

    With ``--core-first``, ``start_energy_eV``/``e_e0_*`` stay relative to the
    relaxed input and ``n_calls`` counts both stages, while ``init_steps`` and the
    step milestones are Stage 2's BO steps (``core_first`` describes Stage 1).
    """
    if out_dir is None:
        return
    searched = state is not None
    if searched:
        start_energy = state.start_energy
    clash = state.clash_feasibility if searched else None

    # The zero-rotor path ran no search: report empty tallies.
    lowmode, category, crossover, stats = (
        (state.lowmode, state.category, state.crossover, state.guard_stats)
        if searched
        else (LowModeState(), CategoryState(), CrossoverState(), GuardStats())
    )
    milestones = (
        _search_milestones(state)
        if searched
        else {"best_step": None, "low_step": None, "good_step": None}
    )
    e_e0_constrained = state.e_e0_constrained if searched else None
    result = {
        "schema": RUN_RESULT_SCHEMA,
        "n_dihedrals": n_dihedrals,
        "start_energy_eV": float(start_energy),
        "final_energy_eV": float(start_energy + e_e0_final),
        "e_e0_final_eV": float(e_e0_final),
        "e_e0_constrained_eV": None if e_e0_constrained is None else float(e_e0_constrained),
        "ensemble_size": len(ensemble) if ensemble is not None else None,
        "n_calls": state.n_calls if searched else 1,
        "init_steps": state.init_steps if searched else 0,
        **milestones,
        "moves": {
            "lowmode": lowmode.count,
            "category": category.count,
            "graph_crossover": crossover.count,
        },
        "rejections": {
            "bond_formed": stats.bond_forms,
            "bond_broken": stats.bond_breaks,
            "collective_clash": stats.collective_clash_rejects,
            "clash_screened": clash.n_screened if clash is not None else 0,
            "clash_rejected": clash.n_rejected if clash is not None else 0,
        },
        "wall_s": time.perf_counter() - t_start,
    }
    tight = current_tight_log()
    if tight is not None:
        # Tight relaxations (final, polish, grafts, ensemble) are otherwise folded
        # into wall_s; reported separately to benchmark the tight optimizer.
        result["tight_relax"] = asdict(tight)
        # Quick relaxations included, so reported on its own.
        result["relax_errors"] = result["tight_relax"].pop("errors")
        if tight.errors:
            logger.warning(
                f"{tight.errors} relaxation(s) raised and were scored on a partly "
                f"relaxed geometry (tracebacks at DEBUG level)."
            )
        logger.info(
            f"Tight relaxations ({tight.optimizer}): {tight.count} in {tight.seconds:.2f} s"
            + (f", {tight.fallbacks} fell back to L-BFGS" if tight.fallbacks else "")
        )
    if searched and state.rerank is not None:
        result["rerank"] = state.rerank
    if core_first_meta is not None:
        result["core_first"] = core_first_meta
    write_run_result(out_dir, result)


def _search_milestones(state: OptimizationState) -> dict[str, int | None]:
    """BO-step milestones of the search, as reported in the run log and result.json.

    ``best_step`` is the 1-based BO step of the last best-so-far improvement, or
    None if no BO step improved on the initial observations.
    ``low_step`` / ``good_step`` are when the search first came within 10 / 1
    kcal/mol of the best observed energy, counted in BO steps (negative or zero
    when an initial guess already got there); None if never.
    """
    energies = state.observed_energies
    delta = (energies - energies.min()).abs()
    near = torch.nonzero(delta < KCAL_TO_EV * 10.0, as_tuple=False)
    good = torch.nonzero(delta < KCAL_TO_EV, as_tuple=False)
    return {
        "best_step": state.best_step + 1 if state.best_step is not None else None,
        "low_step": near[0].item() - state.init_steps if near.numel() else None,
        "good_step": good[0].item() - state.init_steps if good.numel() else None,
    }


def _release_rejection_reason(
    atoms: Atoms,
    energy: float,
    constrained_atoms: Atoms,
    constrained_energy: float,
    state: OptimizationState,
) -> str | None:
    """Why the released (unconstrained) final geometry must be rejected, or None.

    In order: the calculator failed (SCF non-convergence -> sentinel energy); the
    energy regressed above the constrained/observed geometry; the release FORMED or
    BROKE a bond relative to the constrained geometry (a different species --
    proton transfer, ring closure, H2 collapse -- which xTB can place hundreds of
    kcal below the true conformers, so it would be recorded as a bogus global
    minimum; unconditional, since a formed-bond species is never a valid conformer
    answer); or, under --retain-bonds, it broke a bond of the START structure.
    """
    if is_failed(energy):
        return (
            "Final unconstrained relaxation failed (calculator error, e.g. SCF "
            "non-convergence); reverting to the constrained/observed best."
        )
    if energy > constrained_energy + 1e-6:
        return (
            f"Final unconstrained relaxation regressed in energy "
            f"({energy - constrained_energy:+.4f} eV vs constrained/observed best); "
            f"reverting to the lower-energy geometry."
        )
    if is_failed(constrained_energy):
        return None  # no trusted constrained geometry to compare bonds against
    if geometry_bond_set(atoms) != geometry_bond_set(constrained_atoms):
        return (
            "Final unconstrained relaxation changed connectivity (formed/broke a "
            "bond) vs the constrained geometry; reverting to the constrained best."
        )
    if (
        state.opts.retain_bonds
        and state.required_bonds is not None
        and bonds_broken(atoms, state.required_bonds)
    ):
        return (
            "Final unconstrained relaxation broke a bond; "
            "reverting to the constrained best (--retain-bonds)."
        )
    return None


def _perform_final_relaxation(
    state: OptimizationState,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relax_calc: Calculator,
) -> tuple[Atoms, float]:
    """Perform final relaxation steps and return the best atoms and its e_e0.

    Performs two relaxations: first with dihedral constraints, then without.

    Args:
        state: Optimization state with best structure
        dihedrals: List of dihedral angles to modify
        calc: Calculator for energy evaluation
        relax_calc: Calculator used for geometry relaxation

    Returns:
        (Final optimized Atoms structure, its energy relative to state.start_energy)
    """
    best_idx = state.best_index
    best_coords = state.observed_coords[best_idx].cpu().numpy()

    milestones = _search_milestones(state)
    # The log keeps its historical "step 1" when no BO step improved (log parsers
    # read this line); result.json reports None for that case.
    logger.info(f"Best energy found on step {milestones['best_step'] or 1}")
    if milestones["low_step"] is not None:
        logger.info(f"Found low energy on step {milestones['low_step']}")
    if milestones["good_step"] is not None:
        logger.info(f"Found first good energy on step {milestones['good_step']}")

    # Seed from the actual best observation (aligned with best_idx/best_coords),
    # which may come from the initial point, a seeded conformer, a random guess,
    # or the BO loop -- best_step only tracks BO-loop wins, so don't key off it here.
    observed_atoms = state.observed_atoms[best_idx].copy()
    # observed_energies stores E-E0 (relative); convert to absolute energy so
    # comparisons and E/E-E0 bookkeeping stay consistent.
    observed_energy = state.observed_energies[best_idx].item() + state.start_energy
    observed_bonds = geometry_bond_set(observed_atoms)

    constrained_energy, constrained_atoms = evaluate_energy(
        best_coords, observed_atoms, dihedrals, calc, relax_calc, steps=None
    )
    # Guard the constrained tight relaxation against calculator failures,
    # connectivity changes, or energy regressions (e.g. the optimizer
    # stepping onto a higher-energy surface while still returning a finite energy
    # below RELAX_FAILURE_ENERGY_EV). Reverting BEFORE releasing constraints lets
    # the unconstrained relaxation start from the clean best observed geometry.
    if is_failed(constrained_energy):
        revert_reason = (
            "Final constrained relaxation failed (calculator error, e.g. SCF "
            "non-convergence); seeding unconstrained relaxation from best observed."
        )
    elif constrained_energy > observed_energy + 1e-6:
        revert_reason = (
            f"Final constrained relaxation regressed in energy "
            f"({constrained_energy - observed_energy:+.4f} eV vs best observed); "
            f"reverting to best observed geometry."
        )
    elif geometry_bond_set(constrained_atoms) != observed_bonds:
        revert_reason = (
            "Final constrained relaxation changed connectivity vs best observed; "
            "reverting to best observed geometry."
        )
    else:
        revert_reason = None
    if revert_reason is not None:
        logger.warning(revert_reason)
        constrained_atoms = observed_atoms.copy()
        constrained_energy = observed_energy
        # The rejected geometry may have left a broken SCF solution as the restart
        # guess; don't let it seed the unconstrained relaxation of the reverted one.
        reset_calculators(calc, relax_calc)

    # (E-E0 is logged once at the end, after any failed-relax fallback, so the value
    # the sweep log-parser reads is always the trustworthy final energy.)
    if state.add_entry is not None:
        state.add_entry(best_coords, constrained_atoms, constrained_energy)

    # Relaxation without dihedral constraints
    best_atoms = constrained_atoms.copy()
    best_atoms.set_constraint()
    # Relax directly: evaluate_energy would pin the dihedrals again.
    best_energy, best_atoms = relax_structure(best_atoms, calc, relax_calc, None)

    released_problem = _release_rejection_reason(
        best_atoms, best_energy, constrained_atoms, constrained_energy, state
    )
    if released_problem is not None:
        logger.warning(released_problem)
        best_atoms, best_energy = constrained_atoms, constrained_energy
        # A rejected release may have left a broken SCF solution as the calculators'
        # restart guess; reset before ring grafts / rotamer polish relax anything else.
        # (An accepted release keeps the restart, and its speedup.)
        reset_calculators(calc, relax_calc)

    # Log the FINAL energies here -- after any failed-relax fallback above -- so the
    # values the sweep log-parser scrapes are always trustworthy and never the sentinel
    # failure energy. If the constrained final relax itself failed, report the reverted
    # best in its place rather than the sentinel.
    report_constrained = best_energy if is_failed(constrained_energy) else constrained_energy
    state.e_e0_constrained = report_constrained - state.start_energy
    logger.info(
        f"Performed final relaxation with dihedral constraints. "
        f"E: {report_constrained}. E-E0: {state.e_e0_constrained}"
    )
    logger.info(
        f"Performed final relaxation without dihedral constraints. "
        f"E: {best_energy}. E-E0: {best_energy - state.start_energy}"
    )

    state.log_structure(best_atoms, best_energy, dihedrals)
    return best_atoms, best_energy - state.start_energy


def select_rerank_indices(
    energies: np.ndarray,
    coords: np.ndarray,
    periods: np.ndarray,
    window_eV: float,
    max_keep: int,
) -> tuple[list[int], int]:
    """Observation indices to re-rank: torsion-distinct points within ``window_eV``
    of the lowest energy, lowest first, at most ``max_keep``.

    ``energies``/``coords`` cover the VALID observations only. Distinctness is the
    core-first harvest's test (periodic torsion RMS >= DEFAULT_CORE_SEED_SEP_DEG).
    Returns ``(indices, n_distinct)``: ``indices[0]`` is the lowest-energy point (the
    incumbent) and ``n_distinct`` counts the distinct points in the window before the
    cap, so benchmarks can see how often the cap binds.
    """
    if len(energies) == 0:
        return [], 0
    order = np.argsort(energies, kind="stable")
    order = order[energies[order] <= energies[order[0]] + window_eV]
    keep = distinct_torsions(coords[order], DEFAULT_CORE_SEED_SEP_DEG, periods)
    return [int(order[k]) for k in keep[:max_keep]], len(keep)


def _rerank_distinct_minima(
    best_atoms: Atoms,
    best_e_e0: float,
    state: OptimizationState,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relax_calc: Calculator,
) -> tuple[Atoms, float]:
    """Tight-relax the other low-energy distinct search points and keep the lowest.

    The search ranks points after a quick relaxation with their dihedrals pinned.
    Stiff structures lose almost nothing to that, but soft compact folds (strand
    packing, stacking) can be left 1-2 kcal/mol too high, so the incumbent the final
    relaxation releases is not always the lowest tight minimum the search visited.
    This releases the next ones too: the torsion-distinct observations within
    ``opts.rerank_window_kcal`` of the recorded best, at most
    ``opts.resolve_rerank_max(d)`` of them counting the incumbent (already relaxed
    by ``_perform_final_relaxation``). Each is tight-relaxed unconstrained and kept
    only if it lowers the energy by ROTAMER_POLISH_MIN_GAIN_KCAL and keeps the
    incumbent's connectivity (a formed or broken bond is a different species, which
    xTB can place far below the real conformers). Every rejection resets the
    calculators so a broken SCF solution can't seed the next relaxation.

    Records ``state.rerank`` for result.json, including each candidate's recorded
    and tight energy, so the cap can be calibrated from where winners rank.

    Returns:
        (best Atoms, its energy relative to state.start_energy)
    """
    opts = state.opts
    window_kcal = opts.rerank_window_kcal
    if window_kcal <= 0 or not dihedrals:
        return best_atoms, best_e_e0
    t0 = time.perf_counter()
    cap = opts.resolve_rerank_max(len(dihedrals))
    valid = state.valid_indices().detach().cpu().numpy()
    picked, n_distinct = select_rerank_indices(
        state.observed_energies.detach().cpu().numpy()[valid],
        state.observed_coords.detach().cpu().numpy()[valid],
        dihedral_periods(dihedrals),
        window_kcal * KCAL_TO_EV,
        cap,
    )
    if not picked:
        return best_atoms, best_e_e0
    obs = [int(valid[i]) for i in picked]

    ref_bonds = geometry_bond_set(best_atoms)
    best_energy = state.start_energy + best_e_e0
    initial = best_energy
    min_gain = ROTAMER_POLISH_MIN_GAIN_KCAL * KCAL_TO_EV
    winner_rank, n_rejected = 1, 0
    # Rank 1 is the incumbent, whose tight minimum _perform_final_relaxation found.
    candidates = [
        {
            "rank": 1,
            "recorded_e_e0_eV": float(state.observed_energies[obs[0]].item()),
            "tight_e_e0_eV": float(best_e_e0),
        }
    ]
    for rank, idx in enumerate(obs[1:], start=2):
        entry = {
            "rank": rank,
            "recorded_e_e0_eV": float(state.observed_energies[idx].item()),
            "tight_e_e0_eV": None,
        }
        candidates.append(entry)
        relaxed = relax_released(
            state.observed_atoms[idx],
            calc,
            relax_calc,
            f"Final re-rank: candidate {rank}",
            ref_bonds=ref_bonds,
        )
        if relaxed is None:
            n_rejected += 1
            continue
        energy, rel = relaxed
        entry["tight_e_e0_eV"] = float(energy - state.start_energy)
        if energy < best_energy - min_gain:
            best_energy, best_atoms, winner_rank = float(energy), rel, rank

    best_e_e0 = best_energy - state.start_energy
    gain_kcal = (initial - best_energy) / KCAL_TO_EV
    if winner_rank != 1:
        state.log_structure(best_atoms, best_energy, dihedrals)
    state.rerank = {
        "window_kcal": float(window_kcal),
        "cap": int(cap),
        "n_distinct_in_window": int(n_distinct),
        "n_relaxed": len(obs) - 1,
        "n_rejected": n_rejected,
        "winner_rank": winner_rank,
        "gain_kcal": float(gain_kcal),
        "seconds": time.perf_counter() - t0,
        "candidates": candidates,
    }
    logger.info(
        f"Final re-rank: {len(obs) - 1} distinct candidate(s) relaxed "
        f"({n_distinct} within {window_kcal:g} kcal/mol, cap {cap}), {n_rejected} "
        f"rejected; winner rank {winner_rank}, gain {gain_kcal:.2f} kcal/mol. "
        f"E: {best_energy}. E-E0: {best_e_e0}"
    )
    return best_atoms, best_e_e0


def _rotamer_polish(
    best_atoms: Atoms,
    best_e_e0: float,
    state: OptimizationState,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relax_calc: Calculator,
    max_passes: int = 2,
) -> tuple[Atoms, float]:
    """Greedy one-rotor-at-a-time rotamer polish of the final structure.

    The BO search ranks points by CONSTRAINED energy, and the final relaxation only
    releases the single best one. When releasing the constraints reorders two
    rotamers of one polar group (CHO, OH, CH2OH, amide), every seed can end in the
    same wrong rotamer 0.5-2 kcal/mol above the global minimum. For each rotor this
    tries +120/+180/+240 degrees (skipping offsets that are symmetry-equivalent to
    the current angle), tight-relaxes unconstrained, and keeps the first lower
    structure. Passes repeat (up to ``max_passes``) only while something improved.

    Candidates that change connectivity in ANY way (formed or broken bond vs the
    incoming structure) are discarded: a rotor flip can swing a reactive group
    into contact, e.g. a nitrile cyclizing onto an aromatic ring, which xTB places
    several kcal/mol below the real conformers. Every rejected candidate resets the
    calculators so its (possibly broken) SCF solution can't seed the next flip.

    Cost: at most ``max_passes * 3 * d`` tight relaxations (fewer for symmetric
    rotors), negligible next to the BO budget.

    Returns:
        (best Atoms, its energy relative to state.start_energy)
    """
    if not dihedrals or max_passes < 1:
        return best_atoms, best_e_e0

    ref_bonds = geometry_bond_set(best_atoms)
    best_energy = state.start_energy + best_e_e0
    initial = best_energy
    min_gain = ROTAMER_POLISH_MIN_GAIN_KCAL * KCAL_TO_EV
    n_tried = n_rejected = n_accepted = 0
    moves = rotamer_flip_moves(dihedrals)

    for _ in range(max_passes):
        improved = False
        done_rotor = -1
        for k, offset in moves:
            if k == done_rotor:
                continue  # already improved this rotor; move on from the new structure
            trial = rotamer_flip_start(best_atoms, dihedrals, k, offset)
            if trial is None:
                continue
            n_tried += 1
            relaxed = relax_released(
                trial,
                calc,
                relax_calc,
                f"Rotamer polish: rotor {k} {offset:+.0f} deg",
                ref_bonds=ref_bonds,
            )
            if relaxed is None:
                n_rejected += 1
                continue
            energy, rel = relaxed
            if energy < best_energy - min_gain:
                logger.info(
                    f"Rotamer polish: rotor {k} {offset:+.0f} deg lowered the energy "
                    f"by {(best_energy - energy) / KCAL_TO_EV:.2f} kcal/mol."
                )
                best_energy, best_atoms = float(energy), rel
                n_accepted += 1
                improved = True
                done_rotor = k
                state.log_structure(best_atoms, best_energy, dihedrals)
        if not improved:
            break

    best_e_e0 = best_energy - state.start_energy
    logger.info(
        f"Rotamer polish: {n_tried} candidate(s), {n_rejected} rejected, "
        f"{n_accepted} accepted; total gain "
        f"{(initial - best_energy) / KCAL_TO_EV:.2f} kcal/mol. "
        f"E: {best_energy}. E-E0: {best_e_e0}"
    )
    return best_atoms, best_e_e0


# --core-first: wrapped-RMS torsion separation (deg) for deduplicating planned
# initial guesses once sliced onto the core subset, and the seed offset that gives
# Stage 2 its own deterministic Sobol/move stream (cf. the +99991-style offsets).
_CORE_INIT_SEP_DEG = 10.0
_CORE_STAGE2_SEED_OFFSET = 100003


def _harvest_distinct_atoms(
    state: OptimizationState, dihedrals: list[DihedralInfo], max_k: int
) -> list[Atoms]:
    """Select up to ``max_k`` low-energy geometries from ``state`` that are distinct
    in its searched ``dihedrals``, lowest energy first (so index 0 is always the
    valid incumbent).

    Distinctness is measured on the observed torsions, not on Cartesian RMSD: in
    Stage 1 those are the constrained core torsions, so geometries differing only
    in their free peripheral rotors (a swung hexyl or phenyl) are one fold.
    """
    valid = state.valid_indices().detach().cpu().numpy()
    if valid.size == 0:  # every evaluation failed: the start is all there is
        return [state.start_atoms.copy()]
    energies = state.observed_energies.detach().cpu().numpy()
    order = valid[np.argsort(energies[valid])]
    coords = state.observed_coords.detach().cpu().numpy()[order]
    keep = distinct_torsions(
        coords, DEFAULT_CORE_SEED_SEP_DEG, dihedral_periods(dihedrals), max_keep=max_k
    )
    return [state.observed_atoms[order[k]].copy() for k in keep]


@dataclass(slots=True)
class _CoreFirstPlan:
    """Stage 1 of ``--core-first``'s output: Stage 2's inputs plus run metadata."""

    atoms: Atoms  # Stage 2 start: the Stage 1 incumbent
    initial_conformers: list[Atoms] | None  # the other distinct Stage 1 folds
    init_steps: int
    n_steps: int
    seeds: list[Atoms]  # every harvested fold (incumbent first)
    continuation: _StageContinuation
    meta: dict


def _run_core_stage1(
    atoms: Atoms,
    dihedrals: list[DihedralInfo],
    n_steps: int,
    calc: Calculator,
    relax_calc: Calculator,
    init_steps: int,
    out_dir: Path | None,
    *,
    relax: bool,
    seed: int,
    initial_conformers: list[Atoms] | None,
    initial_dihedrals: np.ndarray | None,
    prior_module: DihedralPriorModule | None,
    category_assignments: dict | None,
    mol: Chem.Mol | None,
    opts: RunOptions,
) -> _CoreFirstPlan | None:
    """Stage 1 of ``--core-first``: optimize internal ('core') dihedrals only,
    leaving peripheral rotors unconstrained during relaxation, then plan Stage 2's
    full-dihedral search seeded from the top distinct low-energy folds.

    Returns ``None`` (clean fallback to standard single-stage BO) when ``mol``
    is unavailable, no non-trivial core/peripheral split exists, or the budget
    is too small for two stages.
    """
    if mol is None:
        logger.info("Core-first requested without an RDKit mol; falling back to standard BO.")
        return None

    core_idx, ext_idx = partition_core_dihedrals(
        mol, dihedrals, min_heavy_split=opts.core_min_heavy
    )
    if not core_idx or not ext_idx:
        logger.info(
            f"Core-first: no core/external split at min_heavy_split={opts.core_min_heavy} "
            f"({len(core_idx)} core, {len(ext_idx)} external); falling back to standard BO."
        )
        return None

    core_dihedrals = [dihedrals[i] for i in core_idx]
    core_periods = dihedral_periods(core_dihedrals)

    # Slice and deduplicate any planned initial dihedrals onto the core subset so
    # Stage 1 does not waste evaluations on conformers differing only in side chains.
    s1_initial_dihedrals = None
    init_count = len(initial_conformers) if initial_conformers is not None else init_steps
    if initial_conformers is None and initial_dihedrals is not None and len(initial_dihedrals) > 0:
        sliced = np.asarray(initial_dihedrals, dtype=float)[:, core_idx] % core_periods
        s1_initial_dihedrals = sliced[distinct_torsions(sliced, _CORE_INIT_SEP_DEG, core_periods)]
        init_count = len(s1_initial_dihedrals)

    s1_steps = opts.resolve_core_stage1_steps(n_steps, len(core_dihedrals), init_count)
    if s1_steps <= 0:
        return None

    core_cats = remap_dims(category_assignments, core_idx)
    core_prior = prior_module.subset(core_idx) if prior_module is not None else None
    # Stage 1 never recurses into core_first.
    # The category move needs category assignments among the core dihedrals; without
    # any, an explicit --category-prob would make Stage 1 fail, so it is off there.
    s1_opts = replace(
        opts,
        core_first=False,
        category_prob=opts.category_prob if core_cats else 0.0,
    )

    logger.info(
        f"Core-first Stage 1: optimizing {len(core_dihedrals)}/{len(dihedrals)} internal "
        f"dihedral(s) ({len(ext_idx)} peripheral rotor(s) unconstrained during relaxation) "
        f"for {s1_steps} BO step(s) (min_heavy_split={opts.core_min_heavy})."
    )

    def full_coords(coords: np.ndarray, atoms: Atoms) -> np.ndarray:
        """Every dihedral, for the structure log: the searched core angles as set,
        the peripheral ones (free during relaxation) as measured on ``atoms``."""
        full = dihedral_angles(atoms, dihedrals)
        full[core_idx] = coords
        return full

    # Stage 1 owns the run's start: it writes relaxed.xyz and opens the structure
    # log, certificate and geometry trail, which Stage 2 then appends to.
    s1_state = _initialize_run_state(
        atoms,
        core_dihedrals,
        calc,
        relax_calc,
        out_dir,
        relax=relax,
        seed=seed,
        prior_module=core_prior,
        category_assignments=core_cats,
        mol=mol,
        opts=s1_opts,
        log_coords=full_coords,
    )
    _evaluate_initial_guesses(
        s1_state,
        core_dihedrals,
        calc,
        relax_calc,
        relax,
        init_steps,
        seed,
        initial_conformers,
        s1_initial_dihedrals,
    )
    _run_optimization_loop(
        s1_state, s1_steps, core_dihedrals, calc, relax_calc, relax, None, seed=seed
    )
    _log_guard_summary(s1_state)

    seeds = _harvest_distinct_atoms(s1_state, core_dihedrals, max_k=opts.core_seeds)
    s1_best_abs = s1_state.start_energy + s1_state.best_energy
    s1_calls = len(s1_state.observed_energies)
    logger.info(
        f"Core-first Stage 1 done ({s1_calls} eval(s), best E={s1_best_abs:.6f} eV, "
        f"E-E0={s1_state.best_energy:.6f} eV); harvested {len(seeds)} distinct seed(s) "
        f"for Stage 2 full-{len(dihedrals)}D expansion."
    )
    meta = {
        "n_core": len(core_dihedrals),
        "n_external": len(ext_idx),
        "min_heavy_split": opts.core_min_heavy,
        "stage1_steps": s1_steps,
        "stage1_calls": s1_calls,
        "stage1_seeds": len(seeds),
        "stage1_start_energy_eV": float(s1_state.start_energy),
        "stage1_best_energy_eV": float(s1_best_abs),
    }

    # Stage 2 budget: the extra folds are evaluated as initial conformers and paid
    # for out of the remaining BO steps; with no extra fold, a few random guesses.
    # At most rem_steps - 1 extra folds, so Stage 2's one BO step stays in budget.
    rem_steps = n_steps - s1_steps  # >= 1: resolve_core_stage1_steps leaves one
    extra_seeds = seeds[1:rem_steps]
    if extra_seeds:
        s2_init = len(extra_seeds)
    else:
        s2_init = min(3, max(1, rem_steps // 4)) if rem_steps >= 2 else 0
    return _CoreFirstPlan(
        atoms=seeds[0],
        initial_conformers=extra_seeds or None,
        init_steps=s2_init,
        n_steps=rem_steps - s2_init,
        seeds=seeds,
        continuation=_StageContinuation(
            e0=s1_state.start_energy,
            calls=s1_calls,
            start_energy=s1_best_abs,
            reference_bonds=geometry_bond_set(s1_state.start_atoms),
        ),
        meta=meta,
    )


def _scoped_tight_relaxation(func):
    """Run ``func`` with its ``opts.tight_optimizer`` selected for every tight
    relaxation it triggers (see assess.tight_relaxation), without threading the
    option through each caller of relax_structure."""
    signature = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        opts = signature.bind(*args, **kwargs).arguments.get("opts") or RunOptions()
        with tight_relaxation(opts.tight_optimizer):
            return func(*args, **kwargs)

    return wrapper


@_scoped_tight_relaxation
def run_optimization(
    atoms: Atoms,
    dihedrals: list[DihedralInfo],
    n_steps: int,
    calc: Calculator,
    relax_calc: Calculator,
    init_steps: int,
    out_dir: Path | None,
    relax: bool = True,
    seed: int = 0,
    initial_conformers: list[Atoms] | None = None,
    initial_dihedrals: np.ndarray | None = None,
    prior_module: DihedralPriorModule | None = None,
    category_assignments: dict | None = None,
    return_ensemble: bool = False,
    ensemble_seed_geometries: list[Atoms] | None = None,
    opts: RunOptions | None = None,
    *,
    mol: Chem.Mol | None = None,
) -> Atoms | tuple[Atoms, list[tuple[Atoms, float, float]]]:
    """Optimize the structure of a molecule by iteratively changing the dihedral angles.

    Args:
        atoms: Atoms object with the initial geometry
        dihedrals: List of dihedral angles to modify
        n_steps: Number of optimization steps to perform
        init_steps: Number of initial guesses to evaluate (ignored if initial_conformers provided)
        calc: Calculator to pick the energy
        relax_calc: Calculator used for geometry relaxation
        out_dir: Output path for logging information
        relax: Whether to relax non-dihedral degrees of freedom each step
        seed: Random seed to use for initial sampling
        initial_conformers: Optional list of conformer structures whose torsions are
                           used as the initial guesses (overriding initial_dihedrals)
        initial_dihedrals: Optional array of dihedral guesses (degrees) to use as
                           initial points (e.g. from plan_initial_points). Used
                           when no conformers are provided; falls back to random.
        prior_module: Optional PiBO dihedral prior guiding acquisition. Independent
                           of the category-tied collective move (see
                           ``category_assignments``).
        category_assignments: Optional ``{dihedral_index: torlib category id}`` map
                           (from :func:`bouquet.torsion_types.assign_categories`) that ties
                           chemically-equivalent rotors for the category-tied
                           collective move. Decoupled from ``prior_module`` so category
                           moves work with PiBO steering off. When ``None``, falls back
                           to ``prior_module``'s univariate assignments (legacy callers).
        return_ensemble: If True, also select and tightly optimize a Boltzmann
            ensemble of low-energy conformers and return it alongside the best
            structure.
        ensemble_seed_geometries: Full structures (e.g. every scored ETKDG embedding)
            whose ring puckers may enter the ensemble; used with ``return_ensemble``.
        mol: RDKit molecule matching ``atoms``; enables the clash constraint, graph
            crossover and ring grafting (each is skipped without it).
        opts: Search/surrogate/benchmark tuning knobs (see :class:`RunOptions`).
            ``None`` uses the defaults. The gradient-enhanced surrogate
            (``opts.use_gradients``) needs ``calc`` and ``relax_calc`` to be the
            same surface when ``relax=True`` (the envelope theorem makes the
            projected torsion gradient equal ``dE/dtheta`` only at a constrained
            minimum of the *energy* calculator); pass matching calculators then.

    Returns:
        If ``return_ensemble`` is False, the optimized lowest-energy geometry as
        an Atoms object. If True, a tuple ``(best_atoms, ensemble)`` where
        ``ensemble`` is a list of ``(atoms, relative_energy_eV, weight)`` sorted
        by energy ascending (``best_atoms`` is the lowest-energy ensemble member,
        or the single-best relaxation if the ensemble is empty).
    """
    opts = opts if opts is not None else RunOptions()
    t_start = time.perf_counter()

    # With no rotors the BO machinery has nothing to search (SobolEngine needs
    # dim >= 1 and the GP has no features).
    if not dihedrals:
        return _run_zero_dihedral_optimization(
            atoms,
            calc,
            relax_calc,
            out_dir,
            relax=relax,
            return_ensemble=return_ensemble,
            ensemble_seed_geometries=ensemble_seed_geometries,
            opts=opts,
            t_start=t_start,
        )

    # Category moves tie dihedrals by torlib SMARTS category (category_assignments),
    # independent of the fitted priors; callers that pass only a prior_module still work
    # via its assignments.
    if category_assignments is None and prior_module is not None:
        category_assignments = getattr(prior_module, "univariate_assignments", None)

    # Optional two-stage core-first expanding search: optimize internal/core
    # dihedrals first (peripheral rotors unconstrained during relaxation), then
    # expand to all dihedrals seeded from the top distinct Stage 1 folds.
    core_first_meta: dict | None = None
    run_seed = seed
    continuation: _StageContinuation | None = None
    if opts.core_first:
        plan = _run_core_stage1(
            atoms,
            dihedrals,
            n_steps,
            calc,
            relax_calc,
            init_steps,
            out_dir,
            relax=relax,
            seed=seed,
            initial_conformers=initial_conformers,
            initial_dihedrals=initial_dihedrals,
            prior_module=prior_module,
            category_assignments=category_assignments,
            mol=mol,
            opts=opts,
        )
        if plan is not None:
            atoms, initial_conformers = plan.atoms, plan.initial_conformers
            init_steps, n_steps = plan.init_steps, plan.n_steps
            initial_dihedrals = None
            core_first_meta = plan.meta
            continuation = plan.continuation
            if return_ensemble:
                ensemble_seed_geometries = [*(ensemble_seed_geometries or []), *plan.seeds]
            run_seed = seed + _CORE_STAGE2_SEED_OFFSET
            logger.info(
                f"Core-first Stage 2: expanding to all {len(dihedrals)} dihedrals "
                f"({init_steps} seed eval(s) + {n_steps} BO step(s))."
            )

    state = _initialize_run_state(
        atoms,
        dihedrals,
        calc,
        relax_calc,
        out_dir,
        relax=relax,
        seed=run_seed,
        prior_module=prior_module,
        category_assignments=category_assignments,
        mol=mol,
        opts=opts,
        continuation=continuation,
    )
    _evaluate_initial_guesses(
        state,
        dihedrals,
        calc,
        relax_calc,
        relax,
        init_steps,
        run_seed,
        initial_conformers,
        initial_dihedrals,
    )
    _run_optimization_loop(
        state, n_steps, dihedrals, calc, relax_calc, relax, out_dir, seed=run_seed
    )
    _log_guard_summary(state)

    best_atoms, best_e_e0, ensemble = _finish_search(
        state,
        dihedrals,
        calc,
        relax_calc,
        relax=relax,
        seed=run_seed,
        mol=mol,
        return_ensemble=return_ensemble,
        ensemble_seed_geometries=ensemble_seed_geometries,
    )
    _log_improvement_geometry(state, best_atoms, "final", e_e0_eV=best_e_e0)
    _write_run_result(
        out_dir,
        state,
        n_dihedrals=len(dihedrals),
        e_e0_final=best_e_e0,
        ensemble=ensemble,
        t_start=t_start,
        core_first_meta=core_first_meta,
    )
    return (best_atoms, ensemble) if return_ensemble else best_atoms


def _run_zero_dihedral_optimization(
    atoms: Atoms,
    calc: Calculator,
    relax_calc: Calculator,
    out_dir: Path | None,
    *,
    relax: bool,
    return_ensemble: bool,
    ensemble_seed_geometries: list[Atoms] | None,
    opts: RunOptions,
    t_start: float,
) -> Atoms | tuple[Atoms, list[tuple[Atoms, float, float]]]:
    """The no-rotor run: relax once, write the outputs a normal run would, and
    return (with the ring-pucker seeds as the only ensemble source)."""
    logger.info("No rotatable dihedrals detected; relaxing once and returning.")
    if relax:
        energy, best_atoms = relax_structure(atoms, calc, relax_calc, None)
    else:
        best_atoms = atoms.copy()
        best_atoms.calc = calc
        energy = single_point(best_atoms, calc)
    logger.info(f"Energy (no rotatable dihedrals): {energy}")
    _require_start_energy(energy)
    start_energy = energy
    # Ring-pucker seeds are the ONLY conformational diversity a zero-rotor
    # molecule has: the BO loop turns rotors and there are none, so the seed
    # full geometries (distinct ring puckers from ETKDG / --conformer-file) are
    # the sole source of an ensemble. Tight-optimize/dedup/weight them just as
    # the normal path does; with no seeds we keep the singleton behavior below.
    ensemble = None
    if return_ensemble and ensemble_seed_geometries:
        ensemble = tight_optimize_and_weight(
            [best_atoms] + list(ensemble_seed_geometries),
            calc,
            relax_calc,
            start_energy=energy,
        )
        if ensemble:
            # ensemble[0] is the lowest-energy pucker; adopt it as the best.
            best_atoms, best_e_e0, _weight = ensemble[0]
            energy = energy + best_e_e0  # absolute energy of the new best
    # Produce the same artifacts a normal run would. There is a single
    # (zero-dihedral) structure, so it is both the start and the best: mirror
    # _setup_initial_state's relaxed.xyz + structure log and the final
    # current_best.xyz / geometry-trail frame that _perform_final_relaxation's
    # caller emits.
    coords = np.zeros(0, dtype=float)
    if out_dir is not None or opts.structure_log_path is not None:
        log_path, ens_path = initialize_structure_log(out_dir, opts.structure_log_path)
        # ediff is relative to the relaxed start, so an adopted pucker shows
        # its gain (energy may have moved to the ensemble minimum above).
        add_entry = create_structure_logger(log_path, ens_path, start_energy)
        add_entry(coords, best_atoms, energy)
    if out_dir is not None:
        if relax:
            save_structure(out_dir, best_atoms, "relaxed.xyz")
        save_structure(out_dir, best_atoms, "current_best.xyz")
    # Benchmark geometry trail (no-op unless --geometry-log is set): one 'final'
    # frame, matching _log_improvement_geometry(state, best_atoms, "final").
    if opts.geom_log_path is not None:
        append_xyz_frame(
            start_xyz_trail(opts.geom_log_path),
            best_atoms,
            f"n_calls=1 e_e0_eV={energy - start_energy:.6f} kind=final",
        )
    if return_ensemble:
        # Singleton fallback when no seeds were supplied (or all seeds failed).
        ensemble = ensemble if ensemble else [(best_atoms, 0.0, 1.0)]
    _write_run_result(
        out_dir,
        None,
        n_dihedrals=0,
        start_energy=start_energy,
        e_e0_final=energy - start_energy,
        ensemble=ensemble if return_ensemble else None,
        t_start=t_start,
    )
    if return_ensemble:
        return best_atoms, ensemble
    return best_atoms


def _initialize_run_state(
    atoms: Atoms,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relax_calc: Calculator,
    out_dir: Path | None,
    *,
    relax: bool,
    seed: int,
    prior_module: DihedralPriorModule | None,
    category_assignments: dict | None,
    mol: Chem.Mol | None,
    opts: RunOptions,
    continuation: _StageContinuation | None = None,
    log_coords: Callable[[np.ndarray, Atoms], np.ndarray] | None = None,
) -> OptimizationState:
    """Resolve the run's automatic settings, seed the RNGs, evaluate the start
    structure and attach everything the search loop reads to a new state.

    ``continuation`` continues an earlier stage of the same run (Stage 2 of
    ``--core-first``): its reference energy and connectivity, the evaluations it
    spent, and its certificate/geometry-trail/structure-log files, which are
    appended to. ``log_coords`` is passed to :func:`_setup_initial_state`."""
    n_dihedrals = len(dihedrals)
    # Resolve the "auto"/None search knobs now that the dihedral count is known
    # (the detailed high-d rules live on the RunOptions.resolve_* methods). The
    # category move also needs the SMARTS-category partition, built once here and
    # reused for both its auto-enable decision and the move itself.
    lowmode_prob = opts.resolve_lowmode_prob(n_dihedrals, relax=relax)
    category_groups = (
        build_category_groups(category_assignments, n_dihedrals)
        if category_assignments is not None
        else None
    )
    category_prob = opts.resolve_category_prob(n_dihedrals, category_groups, relax=relax)

    # A low-mode move is a kick followed by a constrained + UNCONSTRAINED relaxation
    # (see low_mode_move); it is meaningless without relaxation and would silently
    # relax structures in a run that asked not to. Reject the combination up front.
    if lowmode_prob > 0 and not relax:
        raise ValueError(
            "lowmode_prob > 0 requires relax=True: low-mode moves are kick + relax steps"
        )

    # A category-tied move broadcasts a per-category value then relaxes (see
    # category_move); like the low-mode move it is meaningless without relaxation, and
    # it needs SMARTS category assignments to know which dihedrals to tie.
    if category_prob > 0:
        if not relax:
            raise ValueError(
                "category_prob > 0 requires relax=True: category moves are broadcast + relax steps"
            )
        if not category_assignments:
            raise ValueError(
                "category_prob > 0 requires category_assignments: the torlib SMARTS "
                "categories define which dihedrals are tied. Build them with "
                "bouquet.torsion_types.assign_categories (or pass a prior_module)."
            )

    # Seed every RNG the run touches from `seed`, so a run is reproducible and the
    # seed actually controls the search. The acquisition optimizer (optimize_acqf)
    # draws its restart points from torch's global RNG at every BO step; without
    # this that dominant stochasticity is uncontrolled (and config.seed would only
    # affect the numpy-drawn initial guesses). Seeding torch also enables
    # common-random-number paired comparisons across arms at a fixed seed.
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Relax and evaluate the start, then attach the values resolved from opts. Each
    # collective move's RNG is a fixed offset from the run seed: reproducible, and
    # independent of the torch/numpy streams, so arms stay paired at a fixed seed.
    state = _setup_initial_state(
        atoms, dihedrals, calc, relax_calc, relax, out_dir, opts, continuation, log_coords
    )
    if continuation is not None:
        state.call_offset = continuation.calls
    state.lowmode.prob = lowmode_prob
    if lowmode_prob > 0:
        state.lowmode.rng = np.random.default_rng(seed + 99991)
    state.category.prob = category_prob
    if category_prob > 0:
        state.category.groups = category_groups
        state.category.rng = np.random.default_rng(seed + 88883)
        logger.info(
            f"Category-tied move enabled: {len(dihedrals)} dihedrals partitioned into "
            f"{len(category_groups)} categor(y/ies)."
        )

    # Species guard: adopt the (relaxed) start structure's covalent bond set as the
    # reference every later evaluation is compared against. The start is computed
    # inside _setup_initial_state above and defines the molecule's connectivity; a
    # continued stage keeps the run's original reference instead of re-deriving it.
    # The bond-formation half runs by default; --retain-bonds adds the breaking half.
    if opts.species_guard or opts.retain_bonds:
        state.required_bonds = (
            continuation.reference_bonds
            if continuation is not None
            else geometry_bond_set(state.start_atoms)
        )

    # Steric-clash feasibility region for the acquisition optimizer. Needs the
    # RDKit mol for exact topological distances and polar-H perception; callers
    # that don't supply one simply search the unconstrained box.
    if opts.clash_constraint and mol is not None:
        state.clash_feasibility = build_feasibility(
            state.start_atoms,
            mol,
            dihedrals,
            threshold=opts.clash_threshold,
            exclude_hbonds=opts.clash_exclude_hbonds,
        )
        if state.clash_feasibility is not None:
            logger.info(
                f"Clash constraint active: acquisition restricted to geometries "
                f"with no non-bonded contact below {opts.clash_threshold:.2f} x "
                f"sum(vdW) ({state.clash_feasibility.detector.n_pairs} pairs "
                f"screened, H-bond pairs "
                f"{'excluded' if opts.clash_exclude_hbonds else 'included'})."
            )
    elif opts.clash_constraint:
        logger.info(
            "Clash constraint requested but no RDKit mol was supplied to "
            "run_optimization; searching the unconstrained torsion box."
        )

    # Graph-aware genetic subtree crossover: auto-enables at d >= GC_D_THRESHOLD
    # when mol is available (or forced via opts.gc_every > 0; 0 disables).
    gc_every = opts.resolve_gc_every(n_dihedrals, has_mol=mol is not None)
    if gc_every > 0:
        gc_cuts = build_graph_cuts(mol, dihedrals)
        if gc_cuts:
            state.crossover.every = gc_every
            state.crossover.cuts = gc_cuts
            state.crossover.mol = mol
            state.crossover.rng = np.random.default_rng(seed + 77773)
            logger.info(
                f"Graph-subtree crossover enabled: every {gc_every} BO step(s) "
                f"(warmup {opts.gc_warmup}, {len(gc_cuts)} graph cut(s))."
            )

    # Optional per-step stopping-rule certificate log (calibration benchmark).
    # A continued stage appends to the earlier stage's file, so the record covers
    # the whole run (rows are ordered by the run-wide n_calls).
    if opts.cert_log_path is not None:
        state.cert_log = create_certificate_logger(
            opts.cert_log_path, opts.cert_betas, append=continuation is not None
        )

    # Optional geometry trail (benchmark): start a fresh file (or continue the
    # earlier stage's); frames are appended at each best-so-far improvement (and the
    # final relaxed best) for the offline RMSD-identity / distinct-conformer analysis.
    if opts.geom_log_path is not None and continuation is None:
        start_xyz_trail(opts.geom_log_path)

    # Add prior settings to state
    state.prior_module = prior_module
    state.prior_exponent = opts.initial_prior_exponent
    return state


def _log_guard_summary(state: OptimizationState) -> None:
    """Log how many evaluations each guard rejected during the search."""
    lines = state.guard_stats.summary()
    if state.clash_feasibility is not None:
        lines.append(state.clash_feasibility.summary())
    for line in filter(None, lines):
        logger.info(line)


def _finish_single_best(
    state: OptimizationState,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relax_calc: Calculator,
    *,
    mol: Chem.Mol | None,
    ring_grafts: list[Atoms],
) -> tuple[Atoms, float]:
    """Single-best finish: final relaxation, re-rank of distinct minima, optional
    alternate-ring grafts, rotamer polish. Returns ``(best_atoms, best_e_e0)``.

    The polish is a greedy descent from one structure, so the lower start does not
    always give the lower end. When the re-rank replaces the incumbent, both are
    polished and the lower result is kept: the answer is then never worse than it
    would have been without the re-rank.
    """
    incumbent, e_incumbent = _perform_final_relaxation(state, dihedrals, calc, relax_calc)
    winner, e_winner = _rerank_distinct_minima(
        incumbent, e_incumbent, state, dihedrals, calc, relax_calc
    )
    reranked = winner is not incumbent
    fallback = "incumbent"
    # A graft's own minimum does not depend on what it is compared with, so grafts are
    # relaxed once, against the incumbent, and then compared with the winner too.
    if ring_grafts:
        grafted, e_incumbent = evaluate_ring_grafts(
            ring_grafts, incumbent, e_incumbent, state, mol, dihedrals, calc, relax_calc
        )
        if grafted is not incumbent:
            incumbent, fallback = grafted, "graft"

    starts = [(fallback, incumbent, e_incumbent)]
    # A graft at or below the winner supersedes both, leaving one structure to polish.
    if reranked and e_winner < e_incumbent:
        starts.insert(0, ("winner", winner, e_winner))

    ends = []
    for label, atoms, e_e0 in starts:
        if state.opts.rotamer_polish:
            atoms, e_e0 = _rotamer_polish(atoms, e_e0, state, dihedrals, calc, relax_calc)
        ends.append((label, atoms, e_e0))
    kept, best_atoms, best_e_e0 = min(ends, key=lambda end: end[2])  # ties: the winner

    if reranked:
        polished = {label: float(e_e0) for label, _, e_e0 in ends}
        state.rerank["polished_e_e0_eV"] = polished
        state.rerank["kept"] = kept
        # Last energy record of the finish: log parsers take the last one as the
        # final energy, and the structure polished last is not always the one kept.
        summary = ", ".join(f"{k} {e / KCAL_TO_EV:.2f}" for k, e in polished.items())
        logger.info(
            f"Final re-rank: finished from {len(ends)} structure(s) ({summary} kcal/mol "
            f"vs start); kept the {kept}. "
            f"E: {state.start_energy + best_e_e0}. E-E0: {best_e_e0}"
        )
    return best_atoms, best_e_e0


def _finish_search(
    state: OptimizationState,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relax_calc: Calculator,
    *,
    relax: bool,
    seed: int,
    mol: Chem.Mol | None,
    return_ensemble: bool,
    ensemble_seed_geometries: list[Atoms] | None,
) -> tuple[Atoms, float, list[tuple[Atoms, float, float]] | None]:
    """Turn the search into the run's answer: ring grafts, then either the ensemble
    (exploration, harvest, rotamer expansion) or the single best structure (final
    relaxation, grafts, rotamer polish). Returns ``(best_atoms, best_e_e0,
    ensemble)``; ``ensemble`` is None on the single-best path."""
    opts = state.opts
    # Post-BO ring-exocyclic grafting: on flexible-ring molecules with alternate
    # ring puckers in `mol`'s conformer pool, graft BO's top exocyclic folds onto
    # alternate rings so single-scaffold BO isn't trapped on a suboptimal ring
    # pucker. (build_ring_graft_candidates returns [] when there is nothing to graft.)
    ring_grafts: list[Atoms] = []
    if opts.ring_grafts > 0 and relax:
        ring_grafts = build_ring_graft_candidates(
            state,
            mol,
            dihedrals,
            max_grafts=opts.ring_grafts,
        )

    if return_ensemble:
        # Active level-set exploration (on by default; opts.ensemble_steps == 0
        # keeps the historical passive-harvest behavior). Enriches `state` with
        # newly discovered basins before the harvest reads it.
        if opts.ensemble_steps != 0:
            perform_ensemble_exploration(state, dihedrals, calc, relax_calc, relax, opts, seed=seed)
        # Select and tightly optimize the low-energy ensemble. The best member
        # is the lowest-energy conformer; fall back to single-best relaxation if
        # the ensemble comes back empty (e.g. all evaluations failed).
        ensemble = perform_ensemble_relaxation(
            state,
            dihedrals,
            calc,
            relax_calc,
            extra_candidates=ensemble_seed_geometries,
            graft_candidates=ring_grafts or None,
            # Same guard as evaluate_ring_grafts on the single-best path.
            graft_validator=(make_graft_validator(mol, state.start_atoms) if ring_grafts else None),
        )
        # Rotamer polish, ensemble flavour: rotor-flip minima of the lowest members
        # join the ensemble (and can replace its minimum).
        if ensemble and opts.rotamer_polish:
            ensemble = expand_ensemble_with_rotamers(ensemble, state, dihedrals, calc, relax_calc)
        if ensemble:
            best_atoms, best_e_e0, _weight = ensemble[0]
        else:
            best_atoms, best_e_e0 = _perform_final_relaxation(state, dihedrals, calc, relax_calc)
    else:
        ensemble = None
        best_atoms, best_e_e0 = _finish_single_best(
            state, dihedrals, calc, relax_calc, mol=mol, ring_grafts=ring_grafts
        )
    return best_atoms, best_e_e0, ensemble
