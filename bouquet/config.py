"""Constants and default configuration values for Bouquet"""

import secrets
from dataclasses import dataclass, field
from pathlib import Path

# Method names are registry-driven in calculator.py; MethodType is just the str
# alias used for the energy/optimizer config field hints. The selectable set is
# CalculatorFactory.available_methods() (the installed subset).
from bouquet.calculator import MethodType

__all__ = ["Configuration", "MethodType", "RunOptions"]

# Worst permitted non-bonded contact as a fraction of the summed vdW radii. Kept
# here (not in bouquet.clash, whose module docstring documents the calibration) so
# importing config/cli for --help does not pull in numpy.
DEFAULT_CLASH_RATIO = 0.55


# Raw energy (eV) returned by assess.evaluate_energy when an energy evaluation
# or relaxation fails; callers treat any energy at or above this as a failure.
RELAX_FAILURE_ENERGY_EV = 1000.0

# Optimization defaults
DEFAULT_NUM_STEPS = 32
DEFAULT_INIT_STEPS = 5
MAX_AUTO_INIT_STEPS = 12
DEFAULT_RELAXATION_STEPS = 10
DEFAULT_FMAX = 5e-2
TIGHT_FMAX = 1e-3
TIGHT_MAX_STEPS = 500
# Optimizer for the tight relaxations (final relaxation, rotamer polish, ring grafts,
# ensemble tight-opt): "tric" is bouquet's internal-coordinate minimizer (bouquet/tric.py),
# about 12x faster than "lbfgs" (ASE L-BFGS with FixInternals pins) on GFN2 final
# relaxations, with ~13x fewer force calls.
TIGHT_OPTIMIZERS = ("tric", "lbfgs")
DEFAULT_TIGHT_OPTIMIZER = "tric"

# Supported GP covariance arms (declared here so CLI parsing stays lightweight
# without importing torch/gpytorch/botorch).
KERNEL_ARMS = ("product", "ard", "hierarchical")
# Prior std on per-dimension log-lengthscale deviations delta_j in the
# "hierarchical" (partially-pooled ARD) kernel: l_j = l_0 * exp(delta_j),
# delta_j ~ Normal(0, sigma^2). At sigma=0.75, +/-2 sigma spans a ~20x range of
# lengthscales while keeping sparse/early fits pooled near the shared baseline.
DEFAULT_HIERARCHICAL_LENGTHSCALE_STD = 0.75

# Auto-scaling of the --auto evaluation budget with dihedral count d. Calibrated as
# n*_95 -- the budget at which 95% of BO-reachable (acyclic/aromatic) molecules reach
# their CREST global minimum -- on the merged stop-rule and auto-steps benchmarks, fit over the
# well-sampled d2-7 range and extrapolated with a floor and a cap:
#
#     auto_total_budget(d) = min(AUTO_STEPS_CAP, max(AUTO_STEPS_FLOOR,
#                         round(AUTO_STEPS_COEF * d**AUTO_STEPS_POWER)))
#
# d=1 carries a fixed init/search overhead (the floor) a through-origin power law can't
# capture; the cap reflects the high-d regime where collective/low-mode moves and
# flexible-ring sampling take over from torsion-space BO. Ring-conformer blind spots are
# excluded from the fit -- they are a sampling problem, not a budget one.
AUTO_STEPS_FLOOR = 7  # d<=1 budget (fixed overhead)
AUTO_STEPS_COEF = 1.95  # n* ~ coef * d**power
AUTO_STEPS_POWER = 3.0
AUTO_STEPS_CAP = 2000  # high-d ceiling (binds ~d>=10)


def auto_total_budget(num_dihedrals: int) -> int:
    """The --auto total evaluation budget (initial guesses + BO steps) for a molecule
    with ``num_dihedrals`` rotatable dihedrals: the calibrated n*_95 power law with a
    d=1 floor and a high-d cap."""
    d = max(0, num_dihedrals)
    return int(
        min(AUTO_STEPS_CAP, max(AUTO_STEPS_FLOOR, round(AUTO_STEPS_COEF * d**AUTO_STEPS_POWER)))
    )


# Default confidence-multiplier grid for the stopping-rule certificate lower bound
# (mu - beta*sigma). Logged per step (one lb_b<beta> column each) so the offline
# replay can pick/calibrate beta without re-running. See surrogate._compute_certificate.
DEFAULT_CERTIFICATE_BETAS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)

# Version of the out_dir/result.json run summary (solver._write_run_result). Bump
# when a field is renamed or removed so readers can tell old files apart.
RUN_RESULT_SCHEMA = 1


def format_certificate_betas(betas: tuple) -> str:
    """Serialize a certificate beta grid to the comma-separated CLI form."""
    return ",".join(f"{b:g}" for b in betas)


def parse_certificate_betas(s: str) -> tuple:
    """Parse the comma-separated CLI form of a certificate beta grid."""
    return tuple(float(b) for b in s.split(",") if b.strip())


# Under --auto, reserve at least this many BO refinement steps when seeding many
# initial points (e.g. a systematic peak grid): the seeded points are capped to
# total - this, so a large grid can't consume the whole budget and leave zero
# refinement. Targets small molecules where grid size >= the auto total.
DEFAULT_MIN_AUTO_BO_STEPS = 10

# Dihedral count at/above which "auto" defaults switch on the high-d machinery
# (dimensionality-scaled lengthscale prior + low-mode search). Below it those default
# off. See solver.run_optimization.
# Set from the crossover benchmark (scripts/threshold_bench.py, d=6-20): the
# gated combo (dim_scaled prior + low-mode) significantly HURTS at d<=11 (the prior over-
# smooths the GP -> trapping), then WINS from d=12 up with the gain growing monotonically
# with d (paired median gain +0.027 @ 12-14 -> +0.094 @ >=18; Spearman rho +0.39, p<1e-4).
# Low-mode also slashes step-1 trapping (26.8%/43.2% -> 6.2%). 12 is exactly the crossover.
HIGH_D_DIHEDRAL_THRESHOLD = 12

# Category-tied move auto-enable thresholds. Unlike low-mode, the category
# move helps only when there is a repeat the tie can exploit, so it is gated on BOTH the
# dihedral count AND max_spec (the largest tied fitted-library category = repeat units).
# From the high-d low-mode benchmark (scripts/cat_stratified.py on a 103-molecule set): cat
# gain by max_spec is ~0 at <=4 (0.009 eV, coin-flip win) and rises with it; the d>=20
# bins gain ~0.6 eV while the 14-20 bin is ~0.09 (near the 0.11 eV seed noise floor). The
# CONTROL (d>=20 & max_spec<=4, large-but-irregular) has median gain -0.11: cat mildly
# HURTS with no repeat to exploit. So max_spec>4 is the necessary gate; d>14 is inclusive
# (bump toward 20 for wins clearly above noise). The categories come from the torsion
# library's SMARTS, not from the fitted priors.
CAT_D_THRESHOLD = 14  # auto-enable only when n_dihedrals > this
CAT_MAXSPEC_THRESHOLD = 4  # ...AND the largest tied category > this (real repeat)

# Graph-aware genetic subtree crossover defaults. Auto-enables at
# d >= GC_D_THRESHOLD when an RDKit mol is available (validated on d=6..9:
# 20/22/6 FINAL p=0.017, 13/17/2 acyclic p=0.0020, -7% wall time). A broader
# d=3..12 sweep can tune GC_D_THRESHOLD; --gc-every N overrides at any d>=2.
GC_D_THRESHOLD = 6
DEFAULT_GC_EVERY = 5
DEFAULT_GC_WARMUP = 5

# Two-stage core-first expanding search (--core-first; opt-in prototype for
# large/branched molecules and oligomers). Stage 1 runs BO only on "core"
# (internal/backbone) rotors whose smaller heavy-atom side has at least
# DEFAULT_CORE_MIN_HEAVY atoms -- excluding typical pendant groups (phenyl = 6,
# hexyl = 6, tBu = 4, OMe = 2, OH/NH2 = 1, Ser -CH2OH = 2) while leaving them
# UNCONSTRAINED during relaxation so side chains adapt to the fold. Stage 2
# expands to all dihedrals, seeded from up to DEFAULT_CORE_SEEDS distinct
# low-energy Stage 1 folds: distinct means a symmetry-wrapped RMS core-torsion
# separation >= DEFAULT_CORE_SEED_SEP_DEG (one 120-degree rotamer flip clears it
# for up to ~36 core rotors), so side-chain motion alone never counts as a new
# fold. Stage 1's BO step budget is bounded by both
# DEFAULT_CORE_FRACTION of the total BO steps and auto_total_budget(d_core) so
# a small core never starves Stage 2.
DEFAULT_CORE_FIRST = False
DEFAULT_CORE_MIN_HEAVY = 7
DEFAULT_CORE_FRACTION = 0.5
DEFAULT_CORE_SEEDS = 4
DEFAULT_CORE_SEED_SEP_DEG = 20.0

# Post-BO ring-exocyclic grafting: on flexible-ring molecules,
# graft BO's top distinct exocyclic torsion states onto alternate ring puckers
# already stored in mol's unified ETKDG pool, clash-screen + MMFF-quench, and
# tightly relax the top N grafts (with stereo + connectivity guards). Benchmarked
# on 26 hard flexible-ring CREST-win molecules: 18/8/0 GFN2 (-0.97 kcal/mol,
# p=1.9e-6; matched budget 18/6/2, -0.94 kcal/mol, p=1.3e-4). 0 disables.
DEFAULT_RING_GRAFTS = 6

# Post-relaxation rotamer polish: after the final relaxation, try +120/+180/+240 deg on
# one rotor at a time and keep any lower tight minimum (connectivity-guarded). Fixes the
# constrained-vs-unconstrained rotamer ranking flip on polar groups, where every seed
# ends in the same wrong rotamer (in the stop-rule benchmark, an aldehyde CHO and an
# alcohol OH rotor ended 0.61 and 0.90 kcal/mol above the CREST minimum on all 5 seeds).
DEFAULT_ROTAMER_POLISH = True
ROTAMER_POLISH_OFFSETS_DEG = (120.0, 180.0, 240.0)  # discrete alternates tried per rotor
ROTAMER_POLISH_MIN_GAIN_KCAL = 0.05  # smallest accepted drop (don't churn on noise)
# Ensemble mode: rotor-flip variants are generated from this many lowest-energy
# members; every valid distinct minimum they reach joins the ensemble.
ROTAMER_POLISH_ENSEMBLE_MEMBERS = 5

# Final re-rank: the search scores each point after a quick relaxation with its
# dihedrals pinned, which can leave soft compact folds 1-2 kcal/mol too high (an n-C18
# hairpin was recorded 0.28 kcal/mol ABOVE all-trans but tight-relaxes to 1.39 below).
# Before rotamer polish, tight-relax (unconstrained) the torsion-distinct observations
# within this window of the recorded best and keep the lowest. 0 disables it.
DEFAULT_RERANK_WINDOW_KCAL = 2.0
# Cap on re-ranked candidates (incumbent included) when rerank_max is None (auto):
# max(RERANK_MIN_CAP, d). The window alone keeps the list short at low d; the cap only
# binds on long chains, where the window can hold hundreds of distinct points.
RERANK_MIN_CAP = 10

# Energy clipping for Bayesian optimization
ENERGY_CLIP_OFFSET = 2.0

# Acquisition function optimization. acq24 (24 restarts / 24 raw samples) is the
# validated default: a paired sweep vs the old 64/64 showed no quality change at
# ~2x speed, while smaller (acq8) regressed. num_restarts is the real speed lever
# (each is an L-BFGS multi-start); raw_samples is matched to it for fidelity to the
# measured config. See scripts/acq_sweep.py (analyze + paired).
ACQ_NUM_RESTARTS = 24
# NOTE: raw_samples is IGNORED whenever the clash constraint is active, because
# surrogate.optimize_acqf_clash_free supplies batch_initial_conditions (drawn from the
# clash-free Sobol pool) and botorch then skips raw-sample initialization entirely. It
# still applies on the unconstrained fallback path. Measured at d=12: cutting restarts
# 24 -> 8 buys only 1.6x on acquisition time (10.3 -> 6.4 s/step) and nothing in quality,
# so the restart count is NOT the high-d cost lever -- GRADIENT_MATRIX_CAP is.
ACQ_RAW_SAMPLES = 24
# Acquisition optimizer for the gradient-enhanced GP (--acq-engine). "botorch" is
# optimize_acqf on the model's autograd posterior; the fast-* arms use the closed-form
# posterior cache in bouquet.fast_gp with BoTorch's batched L-BFGS-B: float64 in the
# [0, 1] box, float32 search re-scored in float64, or float32 on the unbounded torus.
# Value-only GPs and PiBO-wrapped steps always use "botorch".
ACQ_ENGINES = ("botorch", "fast-f64-box", "fast-f32-box", "fast-f32-torus")
DEFAULT_ACQ_ENGINE = "botorch"

# Gradient-GP size cap. The gradient-enhanced GP conditions on an augmented covariance
# of size N = n + W*d (values for every point, gradients for W of them). A FIXED W does
# not bound that: N still grows linearly in d, so W=250 is 0.9 GB at d=8 but 7.7 GB at
# d=16. Capping N directly does, and it is the knob that matters, because measured
# per-step acquisition cost is ~linear in N (and flat in the restart count).
#
#     W = clamp((N_max - n) / d,  W_min,  n)      [W >= n means "keep every gradient"]
#
# N_max = 4000 sits just inside both validated points: d=8/W=250/N=4138 (windowing cost
# nothing per step and won end-to-end by finishing, p=0.014) and d=12, where quality was
# FLAT from W=500 down to W=50 with a ~0.5 kcal/mol detection floor. It gives W=233 at
# d=8 and W=167 at d=12, keeps everything for d<=4, and holds memory ~flat in d.
#
# W_min is a floor for the regime where the cap cannot be honoured at all: once
# n >= N_max the budget goes negative, which happens whenever the step budget exceeds
# N_max (the stop-rule benchmark ran 5215 calls at d=12). There a window of 50 was
# indistinguishable from 500, so a
# floor of 50 is not a compromise there -- but it IS extrapolation above d=12.
GRADIENT_MATRIX_CAP = 4000
GRADIENT_WINDOW_MIN = 50
# Which points keep their gradients when the window binds (see
# surrogate._restrict_gradient_mask).
GRADIENT_KEEP_MODES = ("recent", "best", "both")
# Value-only-GP lengthscale prior: "auto" resolves to "dim_scaled" at high d (see
# RunOptions.resolve_lengthscale_prior), "none" is a free fit.
LENGTHSCALE_PRIORS = ("auto", "none", "dim_scaled")
# Low-mode kick-direction source (see solver_moves.low_mode_move).
LOWMODE_KICK_DIRS = ("pca", "enm")

# Initial guess sampling
INITIAL_GUESS_STD = 90
# How initial guesses are generated: "etkdg" (dimension-scaled ETKDGv3 + MMFF94
# pool clustered in symmetry-reduced torsion space, default), "random" (Gaussian
# around the start), or "peaks" (systematic grid / weighted sampling from the
# dihedral prior peaks).
DEFAULT_INIT_METHOD = "etkdg"
INIT_METHODS = ("etkdg", "random", "peaks")
# How --max-conformers picks ring-seed conformers (see bouquet.rings.select).
RING_SEED_SELECT_RULES = (
    "energy",
    "coverage",
    "novelty",
    "diversity",
    "population",
    "geometry",
    "hybrid",
)
# Primary and fallback greedy leader clustering thresholds (degrees, wrapped
# periodic torsion RMSD) for --init-method etkdg.
DEFAULT_ETKDG_CLUSTER_DEG = 35.0
DEFAULT_ETKDG_FALLBACK_CLUSTER_DEG = 20.0
# Maximum systematic peak-grid size for --init-method peaks before falling back
# to weighted sampling (e.g. 3 modes x 3 dihedrals = 27 fits; x4 = 81 does not).
DEFAULT_INIT_GRID_BUDGET = 64


def auto_init_steps(num_dihedrals: int) -> int:
    """Dimension-scaled initial guess count for BO seeding.

    Returns ``min(MAX_AUTO_INIT_STEPS, max(DEFAULT_INIT_STEPS, d + 2))``
    (5 for ``d <= 3``, 6..11 for ``d = 4..9``, capped at 12 for ``d >= 10``).
    Benchmarked against fixed 5 and ``2*d`` at matched total budget on ``d = 6..9``
    (``d + 2`` beat both fixed 5 and over-seeding ``2*d``).
    """
    return min(MAX_AUTO_INIT_STEPS, max(DEFAULT_INIT_STEPS, int(num_dihedrals) + 2))


def etkdg_seed_pool_size(num_dihedrals: int) -> int:
    """Dimension-scaled ETKDG conformer pool size for ``--init-method etkdg``.

    Scales linearly with active dihedral count ``d`` (clamped to ``[12, 128]``)
    so small molecules (``d = 1..2``) avoid wasteful over-embedding while
    medium/high-``d`` molecules get dense rotamer coverage.
    """
    return min(128, max(12, 12 * max(1, int(num_dihedrals))))


# Upper bound on the number of ETKDG embeddings generated and scored (with the
# energy calculator) when picking the initial 3D structure from SMILES. The
# actual count scales with ring flexibility (see structure.num_initial_embeddings);
# this caps the cost on highly flexible polycyclic systems. 1 disables the
# multi-embedding search and restores the single-conformer behavior.
DEFAULT_INIT_CONFORMER_CAP = 16
# Minimum cheap RDKit ETKDGv3 + MMFF94 conformer pool size for molecules with
# flexible rings before RMSD-deduplicating down to <= DEFAULT_INIT_CONFORMER_CAP
# distinct low-MMFF structures for energy-calculator scoring. Benchmarked on 36
# hard flexible-ring benchmark molecules: 64 -> dedup beats 16 by -0.76 kcal/mol
# GFN2 (17/13/6, p=0.017) with zero extra QM evaluations, and the same pool is
# reused directly by --init-method etkdg without re-embedding.
DEFAULT_RING_EMBED_POOL = 64
DEFAULT_RING_DEDUP_RMSD = 0.20

# Prior (PiBO) defaults. The exponent weights the prior against logEI in the
# additive PiBO objective. priors.DihedralPriorModule.forward *averages* the
# per-dihedral log-prior, so its magnitude is O(1) in dihedral count and the exponent
# means the same thing across molecule sizes. The prior sweep selected exponent 0.5
# with a per-step decay of 0.5: strong early guidance that fades quickly so the
# data-driven acquisition takes over within a few steps.
DEFAULT_PRIOR_EXPONENT = 0.5
DEFAULT_PRIOR_DECAY = 0.5
# Below this exponent the PiBO wrapper is dropped from the acquisition entirely. With
# the default 0.5 * 0.5**step decay the exponent passes 1e-4 at step ~13, after which
# exponent * log_prior moves logEI by < ~2e-3 nats -- numerically nothing -- while the
# prior's von Mises mixture (+ its backward) was still evaluated on every L-BFGS call,
# ~40% of t_acq in a d=12 profile. 0 keeps the wrapper for any positive exponent.
# The prior MODULE is unaffected: category warmup and peak init still use it.
DEFAULT_PRIOR_EXPONENT_FLOOR = 1e-4
# Cap on von Mises concentration when fitted priors are used for search
# (kappa = 50 is a ~8 deg basin); the library default too (bouquet.priors).
DEFAULT_PRIOR_MAX_CONCENTRATION = 50.0
# Uniform background weight mixed into each univariate prior, for the CLI and the
# library alike. 0.0 disables it.
DEFAULT_PRIOR_BACKGROUND_WEIGHT = 0.05

KCAL_TO_EV = 1.0 / 23.0605

# --- Ensemble selection ---
# Reporting window W (also used at selection); sized for ZPE / level-of-theory
# reordering of the final ensemble.
ENSEMBLE_WINDOW_KCAL = 6.0
# Minimum probability that a candidate's true energy lands inside the window.
ENSEMBLE_P_THRESHOLD = 0.01
# Numerical floor on the posterior sigma used for the inclusion test.
ENSEMBLE_SIGMA_FLOOR_KCAL = 0.1
# Geometric deduplication (CREST-like): RMSD in Angstrom, paired with an
# energy gate so only structures that are BOTH close are merged.
ENSEMBLE_RMSD_THRESHOLD = 0.125
ENSEMBLE_ENERGY_TOL_KCAL = 0.1
# Temperature (K) for Boltzmann populations.
ENSEMBLE_TEMPERATURE = 298.15
# Relative energies above this (eV) indicate a failed evaluation and are dropped
# before fitting the selection GP and before tight optimization.
FAILURE_ENERGY_EV = 100.0
# Boltzmann constant in eV/K.
KB_EV_PER_K = 8.617333262e-5

# --- Ensemble level-set exploration ---
# Active exploration budget after the main search: -1 = auto (scale by dihedral
# count), 0 = passive harvest only (historical --ensemble behavior), >0 = fixed
# hard cap on exploration steps.
DEFAULT_ENSEMBLE_STEPS = -1
# Discovery window: the level-set acquisition pushes toward conformers within
# this energy of the running best. Wider than ENSEMBLE_WINDOW_KCAL so basins
# just outside the (narrower) reporting window are still found and can relax in.
ENSEMBLE_EXPLORE_KCAL = 10.0
# Torsion-space diversity strength for the level-set acquisition (0 = off).
# Multiplicative local penalization: the acquisition near a known basin is scaled
# by (1 - diversity), so 0.5 halves it there and 1.0 fully suppresses re-sampling
# it, while regions far from every basin are left untouched (see
# LevelSetAcquisition). Values in (0, 1]; the basin width is ENSEMBLE_BASIN_DEG.
DEFAULT_ENSEMBLE_DIVERSITY = 0.5
# Two conformers count as the same basin when their wrapped RMS angular distance
# is below this (degrees); the coarse in-search analog of the final RMSD dedup.
ENSEMBLE_BASIN_DEG = 40.0
# Adaptive stop: require this many consecutive steps with no newly discovered
# basin AND a collapsed posterior before ending exploration early.
ENSEMBLE_SATURATION_ITERS = 5
# Adaptive stop: max posterior sigma (kcal/mol) over a Sobol pool below which the
# surface is considered well-characterized.
ENSEMBLE_SIGMA_STOP_KCAL = 1.0
# Exploration mode:
#   "levelset" -- P_in * sigma over the whole window; best low-energy recall but
#                 under-covers the high-energy shell.
#   "hybrid"   -- level-set for the first half of the budget (lock in the
#                 low-energy manifold), then a boundary sweep for the second half
#                 -- the boundary acquisition (-|mu - target| + kappa*sigma) with
#                 the target energy annealed upward -- to fill the high-energy
#                 shell: captures both instead of trading one for the other.
# (A pure-boundary mode was benchmarked and dropped -- it under-covered the
# low-energy manifold; the boundary sweep is only useful as hybrid's second half.)
DEFAULT_ENSEMBLE_EXPLORE_MODE = "levelset"
ENSEMBLE_EXPLORE_MODES = ("levelset", "hybrid")
# Hybrid boundary sweep: uncertainty-bonus weight and the target-offset sweep (kcal/mol,
# relative to the running best) marched from LO to HI. HI intentionally OVERSHOOTS
# the report window (ENSEMBLE_WINDOW_KCAL): each proposal is constrained-relaxed
# then tight-optimized, which lowers its energy, so to *populate* a 4-6 kcal
# minimum the acquisition must *target* ~6-10 kcal and let relaxation drop it into
# the shell. Capping HI at the window instead starves the high-energy shell
# (empirically worse recall there -- see the cysteine benchmark).
ENSEMBLE_BOUNDARY_KAPPA = 2.0
ENSEMBLE_BOUNDARY_LO_KCAL = 1.5
ENSEMBLE_BOUNDARY_HI_KCAL = ENSEMBLE_EXPLORE_KCAL  # 10.0 (overshoots report window)

# Default methods
DEFAULT_ENERGY_METHOD = "gfn2"
DEFAULT_OPTIMIZER_METHOD = "gfnff"

# multithreading (e.g., Psi4)
NUM_THREADS = 4


def check_choice(name: str, value, choices) -> None:
    """Raise ``ValueError`` unless ``value`` is one of ``choices``."""
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}.")


def _check_min(name: str, value, lo, note: str = "", allow_none: bool = False) -> None:
    """Raise ``ValueError`` unless ``value >= lo``. ``None`` passes only with
    ``allow_none`` (fields where it means "auto"); ``note`` names the special values,
    e.g. ``"0 = off"``."""
    if value is None and allow_none:
        return
    if value is None or value < lo:
        suffix = f" ({note})" if note else ""
        raise ValueError(f"{name} must be >= {lo}{suffix}, got {value!r}.")


def _check_prob(name: str, value) -> None:
    """Raise ``ValueError`` unless ``value`` is None (auto) or in [0, 1]."""
    if value is not None and not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1] or None (auto), got {value!r}.")


def _coerce_paths(obj, *names: str) -> None:
    """Convert the named attributes from ``str`` to ``Path`` in place (library
    callers may pass strings; ``None`` is left alone)."""
    for name in names:
        if isinstance(getattr(obj, name), str):
            setattr(obj, name, Path(getattr(obj, name)))


@dataclass(slots=True)
class RunOptions:
    """Tuning knobs for :func:`bouquet.solver.run_optimization`.

    The search, surrogate and benchmark settings, declared once:
    :class:`Configuration` embeds one as ``run``, the CLI flags that set them share
    the field names, and the solver reads them as ``opts``. Every field has a
    default, so ``RunOptions()`` is the default run.
    """

    # Prior (PiBO) weighting: the acquisition is multiplied by prior**exponent, the
    # exponent decays by prior_exponent_decay per BO step (--prior-exponent,
    # --prior-decay; 0 disables the prior), and the PiBO wrapper is dropped once it
    # falls below prior_exponent_floor (--prior-exponent-floor; 0 = never drop).
    initial_prior_exponent: float = DEFAULT_PRIOR_EXPONENT
    prior_exponent_decay: float = DEFAULT_PRIOR_DECAY
    prior_exponent_floor: float = DEFAULT_PRIOR_EXPONENT_FLOOR

    # Gradient-enhanced surrogate + its cost controls
    use_gradients: bool = False
    # Gradient-GP refit schedule (--grad-refit-dense-until): full hyperparameter fits
    # for the first N BO steps, then the hyperparameters are frozen and later steps
    # only re-condition (one Cholesky instead of ~200 optimizer iterations). Refitting
    # dominates the gradient-GP cost; 20 was quality-neutral against refitting every
    # step at 5-11 dihedrals. 0 refits every step.
    grad_refit_dense_until: int = 20
    # High-leverage gradient subset. gradient_window > 0 pins W explicitly and ignores
    # the cap; gradient_window == 0 derives W from gradient_matrix_cap, but never below
    # gradient_window_min (see the GRADIENT_MATRIX_CAP comment). Set
    # gradient_matrix_cap = 0 to keep every gradient. gradient_keep picks which points
    # keep theirs: the most recent, the lowest-energy, or both.
    gradient_window: int = 0
    gradient_matrix_cap: int = GRADIENT_MATRIX_CAP
    gradient_window_min: int = GRADIENT_WINDOW_MIN
    gradient_keep: str = "both"

    # Acquisition-optimizer effort (optimize_acqf; --acq-num-restarts,
    # --acq-raw-samples). 24/24 matched the quality of 64/64 at about half the cost.
    acq_num_restarts: int = ACQ_NUM_RESTARTS
    acq_raw_samples: int = ACQ_RAW_SAMPLES

    # GP covariance arm (--kernel; see surrogate.make_covar_module). "product" is the shipped
    # kernel (one shared lengthscale); "ard" gives each torsion its own; "hierarchical"
    # pools per-torsion deviations around a shared baseline via a Normal prior in log space.
    kernel_arm: str = "product"

    # Value-only-GP periodic-lengthscale prior (--lengthscale-prior): "none" is a free
    # fit; "dim_scaled" is the dimensionality-scaled LogNormal prior of Hvarfner et al.
    # (ICML 2024), which biases toward smoother fits as d grows; "auto" picks
    # dim_scaled once d reaches HIGH_D_DIHEDRAL_THRESHOLD.
    lengthscale_prior: str = "auto"

    # Low-mode / basin-hopping move (--lowmode-*). With probability lowmode_prob an
    # eligible BO step (after lowmode_warmup evaluations) is replaced by a kick of
    # lowmode_kick_deg RMS per dihedral along one of the lowmode_modes softest modes,
    # then an UNCONSTRAINED relaxation, so the geometry can slide along a curved fold
    # valley a dihedral-pinned step cannot cross. Kick directions come from a
    # position PCA of the low-energy set ("pca") or elastic-network modes ("enm").
    # lowmode_prob None = auto (0.5 at d >= HIGH_D_DIHEDRAL_THRESHOLD, else off).
    lowmode_prob: float | None = None
    lowmode_warmup: int = 100
    lowmode_kick_deg: float = 60.0
    lowmode_modes: int = 4
    lowmode_kick_dir: str = "pca"

    # Category-tied collective move (--category-*). With probability category_prob an
    # eligible step (after category_warmup evaluations) sets every dihedral sharing a
    # torsion-library SMARTS category to one shared value, chosen by a periodic GP +
    # LogEI over the per-category values once category_min_moves prior-seeded points
    # exist, then relaxes UNCONSTRAINED. Categories come from the SMARTS library, not
    # the fitted priors. category_prob None = auto (see resolve_category_prob).
    category_prob: float | None = None
    category_warmup: int = 20
    category_min_moves: int = 6

    # Graph-aware genetic subtree crossover (None = auto -> DEFAULT_GC_EVERY at
    # d >= GC_D_THRESHOLD when an RDKit mol is available; 0 = off; >0 = every N BO steps)
    gc_every: int | None = None
    gc_warmup: int = DEFAULT_GC_WARMUP

    # Two-stage core-first expanding search (--core-first). Stage 1 optimizes
    # only internal/core dihedrals (smaller heavy-atom side >= core_min_heavy),
    # leaving peripheral rotors unconstrained during relaxation; Stage 2 expands
    # to all dihedrals seeded with up to core_seeds distinct Stage 1 conformers.
    core_first: bool = DEFAULT_CORE_FIRST
    core_min_heavy: int = DEFAULT_CORE_MIN_HEAVY
    core_fraction: float = DEFAULT_CORE_FRACTION
    core_seeds: int = DEFAULT_CORE_SEEDS

    # Post-BO alternate-ring x best-exocyclic grafting on flexible-ring molecules
    # (0 = off; >0 = max distinct MMFF-screened grafts to relax after BO).
    ring_grafts: int = DEFAULT_RING_GRAFTS

    # One-rotor-at-a-time rotamer polish of the final structure.
    rotamer_polish: bool = DEFAULT_ROTAMER_POLISH

    # Benchmark-only logging. cert_log_path (--certificate-log) writes a per-BO-step
    # stopping-rule certificate CSV with one lower bound mu - beta*sigma per value in
    # cert_betas (--certificate-betas, comma-separated). geom_log_path
    # (--geometry-log) appends the geometry at each best-so-far improvement to a
    # multi-frame XYZ.
    cert_log_path: Path | None = None
    cert_betas: tuple[float, ...] = DEFAULT_CERTIFICATE_BETAS
    geom_log_path: Path | None = None
    # Per-evaluation (coords, energy) trail; overrides out_dir/structures.csv so a
    # benchmark can collect every trial's trail into one directory.
    structure_log_path: Path | None = None

    # Reject evaluations whose relaxation BROKE a bond (dissociation). Off by
    # default: dissociation is sometimes legitimate on these surfaces (zwitterion
    # proton transfer), so it is the user's call.
    retain_bonds: bool = False

    # Reject evaluations whose relaxation FORMED a bond -- a collapsed geometry
    # driven through itself. On by default; unlike retain_bonds this has no
    # measured false positives (0 of 872 legitimate benchmark final geometries)
    # and the failure it prevents is an absorbing state that wastes a whole run.
    species_guard: bool = True

    # Steric-clash feasibility region for the acquisition optimizer: restrict the
    # search to geometries whose worst non-bonded contact stays above
    # clash_threshold x the summed vdW radii. See bouquet.clash for the
    # calibration behind the default and why H-bond pairs must be excluded.
    clash_constraint: bool = True
    clash_threshold: float = DEFAULT_CLASH_RATIO
    clash_exclude_hbonds: bool = True

    # Ensemble active level-set exploration (only used when Configuration.ensemble
    # is set). ensemble_steps: -1 = auto, 0 = passive harvest only, >0 = hard cap.
    # ensemble_diversity: torsion-space diversity penalty strength (0 = off).
    # ensemble_explore_mode: "levelset" (P_in * sigma; best low-energy recall) or
    # "hybrid" (level set, then an annealed boundary sweep of the higher shell).
    ensemble_steps: int = DEFAULT_ENSEMBLE_STEPS
    ensemble_diversity: float = DEFAULT_ENSEMBLE_DIVERSITY
    ensemble_explore_mode: str = DEFAULT_ENSEMBLE_EXPLORE_MODE

    # Optimizer for every tight relaxation (--tight-optimizer): "tric" (bouquet.tric,
    # internal coordinates; takes FixInternals pins as native constraints) or "lbfgs"
    # (ASE L-BFGS, FixInternals pins). Declared last so the fields before it keep
    # their positional slots.
    tight_optimizer: str = DEFAULT_TIGHT_OPTIMIZER
    # Gradient-GP acquisition optimizer (--acq-engine; see ACQ_ENGINES). Appended
    # after the existing fields to keep their positional slots.
    acq_engine: str = DEFAULT_ACQ_ENGINE

    # Final re-rank (single-best finish): tight-relax the torsion-distinct observations
    # within rerank_window_kcal of the recorded best (0 = off), at most rerank_max of
    # them (None = auto, max(RERANK_MIN_CAP, d)), and keep the lowest.
    # Appended after the existing fields to keep their positional slots.
    rerank_window_kcal: float = DEFAULT_RERANK_WINDOW_KCAL
    rerank_max: int | None = None

    def __post_init__(self):
        _coerce_paths(self, "cert_log_path", "geom_log_path", "structure_log_path")
        self.cert_betas = tuple(self.cert_betas)
        # Validated here so a bad value fails at configuration time rather than deep
        # in the search (e.g. a negative gradient window would silently keep every
        # gradient, and an unknown kick direction would silently fall back to PCA).
        check_choice("gradient_keep", self.gradient_keep, GRADIENT_KEEP_MODES)
        check_choice("lowmode_kick_dir", self.lowmode_kick_dir, LOWMODE_KICK_DIRS)
        check_choice("ensemble_explore_mode", self.ensemble_explore_mode, ENSEMBLE_EXPLORE_MODES)
        check_choice("kernel_arm", self.kernel_arm, KERNEL_ARMS)
        check_choice("lengthscale_prior", self.lengthscale_prior, LENGTHSCALE_PRIORS)
        check_choice("tight_optimizer", self.tight_optimizer, TIGHT_OPTIMIZERS)
        check_choice("acq_engine", self.acq_engine, ACQ_ENGINES)
        _check_min(
            "gradient_window", self.gradient_window, 0, note="0 = derive from gradient_matrix_cap"
        )
        _check_min("gradient_matrix_cap", self.gradient_matrix_cap, 0, note="0 = uncapped")
        _check_min("gradient_window_min", self.gradient_window_min, 1)
        _check_min("acq_num_restarts", self.acq_num_restarts, 1)
        # Without a clash region BoTorch draws the restarts from the raw samples, so
        # it needs at least as many samples as restarts.
        _check_min(
            "acq_raw_samples", self.acq_raw_samples, self.acq_num_restarts, note="acq_num_restarts"
        )
        _check_min(
            "ensemble_steps", self.ensemble_steps, -1, note="-1 = auto, 0 = passive harvest only"
        )
        _check_min("ensemble_diversity", self.ensemble_diversity, 0, note="0 = off")
        _check_min("prior_exponent_floor", self.prior_exponent_floor, 0)
        _check_prob("lowmode_prob", self.lowmode_prob)
        _check_prob("category_prob", self.category_prob)
        _check_min("gc_every", self.gc_every, 0, note="0 = off, None = auto", allow_none=True)
        _check_min("gc_warmup", self.gc_warmup, 0)
        _check_min("core_min_heavy", self.core_min_heavy, 1)
        if not 0.0 < self.core_fraction < 1.0:
            raise ValueError(
                f"core_fraction must be strictly between 0 and 1, got {self.core_fraction!r}."
            )
        _check_min("core_seeds", self.core_seeds, 1)
        _check_min("ring_grafts", self.ring_grafts, 0, note="0 = off")
        _check_min("rerank_window_kcal", self.rerank_window_kcal, 0.0, note="0 = off")
        _check_min("rerank_max", self.rerank_max, 1, note="None = auto", allow_none=True)
        _check_min("lowmode_modes", self.lowmode_modes, 1)
        _check_min("lowmode_warmup", self.lowmode_warmup, 0)
        _check_min("category_warmup", self.category_warmup, 0)
        _check_min("category_min_moves", self.category_min_moves, 1)
        _check_min(
            "grad_refit_dense_until", self.grad_refit_dense_until, 0, note="0 = refit every step"
        )
        _check_min("initial_prior_exponent", self.initial_prior_exponent, 0, note="0 = no prior")
        _check_min("prior_exponent_decay", self.prior_exponent_decay, 0)
        if self.ensemble_diversity > 1:
            raise ValueError(f"ensemble_diversity must be <= 1, got {self.ensemble_diversity!r}.")
        if self.lowmode_kick_deg <= 0:
            raise ValueError(f"lowmode_kick_deg must be positive, got {self.lowmode_kick_deg!r}.")
        if self.clash_threshold <= 0:
            raise ValueError(f"clash_threshold must be positive, got {self.clash_threshold!r}.")

    # ---- auto-default resolution (the "auto"/None sentinels -> concrete values) ----
    # Kept next to the fields and thresholds they read; run_optimization calls these
    # once it knows the dihedral count (and, for categories, the SMARTS partition).

    def resolve_lengthscale_prior(self, n_dihedrals: int) -> str:
        """Resolve the ``"auto"`` value-GP lengthscale prior to a concrete choice.

        ``"auto"`` turns on the dimensionality-scaled prior once the dihedral count
        crosses the high-d threshold (it helps there, and is off at low d); an
        explicit ``"none"`` / ``"dim_scaled"`` passes through unchanged.
        """
        if self.lengthscale_prior != "auto":
            return self.lengthscale_prior
        return "dim_scaled" if n_dihedrals >= HIGH_D_DIHEDRAL_THRESHOLD else "none"

    def resolve_lowmode_prob(self, n_dihedrals: int, relax: bool = True) -> float:
        """Resolve the ``None`` (auto) low-mode move probability by dihedral count.

        Auto enables the low-mode move at high d when relaxation is active (and
        leaves it off when ``relax=False`` so ``--no-relax`` runs don't crash);
        an explicit float passes through unchanged.
        """
        if self.lowmode_prob is not None:
            return self.lowmode_prob
        if not relax:
            return 0.0
        return 0.5 if n_dihedrals >= HIGH_D_DIHEDRAL_THRESHOLD else 0.0

    def resolve_category_prob(
        self,
        n_dihedrals: int,
        category_groups: list | None = None,
        relax: bool = True,
    ) -> float:
        """Resolve the ``None`` (auto) category-tied move probability.

        Auto enables the move only when relaxation is active AND the molecule is
        both high-d AND has a real repeat to exploit -- the largest tied SMARTS
        category (``max_spec``) exceeds ``CAT_MAXSPEC_THRESHOLD``. On large-but-
        irregular molecules (high d, low max_spec) the tie mildly hurts, so raw
        dihedral count is not enough. An explicit float passes through unchanged.
        """
        if self.category_prob is not None:
            return self.category_prob
        if not relax:
            return 0.0
        max_spec = max((len(g) for g in category_groups), default=0) if category_groups else 0
        return 0.5 if (n_dihedrals > CAT_D_THRESHOLD and max_spec > CAT_MAXSPEC_THRESHOLD) else 0.0

    def resolve_gc_every(self, n_dihedrals: int, has_mol: bool = True) -> int:
        """Resolve ``gc_every`` (``None`` = auto) to a concrete step cadence.

        Auto enables MMFF-screened graph-subtree crossover every
        ``DEFAULT_GC_EVERY`` BO steps once ``n_dihedrals >= GC_D_THRESHOLD`` and
        an RDKit ``mol`` is available; ``0`` disables it; an explicit positive
        integer forces it at any ``n_dihedrals >= 2`` (still requires ``mol``).
        """
        if not has_mol or n_dihedrals < 2:
            return 0
        if self.gc_every is not None:
            return self.gc_every
        return DEFAULT_GC_EVERY if n_dihedrals >= GC_D_THRESHOLD else 0

    def resolve_rerank_max(self, n_dihedrals: int) -> int:
        """Resolve ``rerank_max`` (``None`` = auto) to a candidate cap, incumbent
        included: auto is ``max(RERANK_MIN_CAP, n_dihedrals)``."""
        if self.rerank_max is not None:
            return self.rerank_max
        return max(RERANK_MIN_CAP, n_dihedrals)

    def resolve_core_stage1_steps(self, n_steps: int, n_core: int, init_count: int = 0) -> int:
        """BO step budget for Stage 1 of ``--core-first``.

        Bounded by both ``core_fraction * n_steps`` and the calibrated
        ``auto_total_budget(n_core)`` (minus initial guesses), so a small core
        (e.g. 3 backbone rotors on a 14-rotor alkylated oligomer) converges
        without over-spending Stage 1 budget. Leaves at least one BO step for
        Stage 2; returns 0 when ``n_steps < 2`` or ``n_core < 1`` (skip Stage 1).
        """
        if n_steps < 2 or n_core < 1:
            return 0
        frac_cap = max(1, round(n_steps * self.core_fraction))
        # Same budget-minus-init rule as Configuration.compute_auto_steps.
        core_cap = max(1, auto_total_budget(n_core) - init_count)
        return min(frac_cap, core_cap, n_steps - 1)


@dataclass(slots=True)
class Configuration:
    """Configuration for a Bouquet optimization run."""

    # Input specification (one of these must be provided)
    smiles: str | None = None
    input_file: Path | None = None
    conformer_file: Path | None = None
    # Each conformer taken from conformer_file is one initial-design evaluation; this caps
    # how many are taken (0 = all). A ring-seed .json is cut with max_conformer_rule; other
    # formats, having no ranking to select on, are truncated.
    max_conformers: int = 0
    max_conformer_rule: str = "energy"

    # Output name
    name: str | None = None

    # Calculation methods
    energy_method: MethodType = DEFAULT_ENERGY_METHOD
    optimizer_method: MethodType = DEFAULT_OPTIMIZER_METHOD

    # Optimization parameters
    num_steps: int = DEFAULT_NUM_STEPS
    init_steps: int | None = None
    init_method: str = DEFAULT_INIT_METHOD
    init_grid_budget: int = DEFAULT_INIT_GRID_BUDGET
    init_conformer_cap: int = DEFAULT_INIT_CONFORMER_CAP
    auto_steps: bool = False
    relax: bool = True
    drop_h_c3: bool = True
    seed: int = field(default_factory=lambda: secrets.randbelow(2**31))

    # Search / surrogate / benchmark tuning knobs handed to run_optimization.
    # These live on a single nested RunOptions so their defaults are declared in
    # exactly one place (RunOptions); the CLI builds one from argparse and the
    # solver reads it back as ``opts``. See RunOptions for per-field docs.
    run: RunOptions = field(default_factory=RunOptions)

    # Prior settings. priors_file / concentration / background build the PiBO
    # prior_module in the CLI; the exponent/decay that weight it at search time
    # live on ``run`` (initial_prior_exponent / prior_exponent_decay).
    priors_file: Path | None = None
    # Correlated (2D) priors, matched by SMARTS + topology and applied to a pair
    # of dihedrals jointly. Independent of priors_file: either may be given
    # alone, and a dihedral claimed by a bivariate pair is skipped by the 1D
    # factors so the pair is not counted twice.
    bivariate_priors_file: Path | None = None
    prior_max_concentration: float = DEFAULT_PRIOR_MAX_CONCENTRATION
    prior_background_weight: float = DEFAULT_PRIOR_BACKGROUND_WEIGHT

    # Ensemble selection
    ensemble: bool = False

    # Output
    out_dir: Path | None = None

    # Psi4 thread count (for DFT methods)
    num_threads: int = NUM_THREADS
    # Total charge and spin multiplicity (2S+1); None means "from the molecule":
    # its formal charge, and the lowest spin consistent with its electron count.
    # pipeline.prepare resolves them before any calculator is built.
    charge: int | None = None
    multiplicity: int | None = None

    # Implicit solvent model. gfn2/gfnff pass this straight through as xtb's
    # native GBSA/ALPB "solvent" keyword; psi4 methods use it to turn on DDX
    # continuum solvation (see calculator._psi4_calculator). None = gas phase.
    # Which methods accept it is the registry's supports_solvent flag.
    solvent: str | None = None

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.smiles is None and self.input_file is None:
            raise ValueError("Must specify either smiles or input_file")
        check_choice("init_method", self.init_method, INIT_METHODS)
        check_choice("max_conformer_rule", self.max_conformer_rule, RING_SEED_SELECT_RULES)
        _check_min("num_steps", self.num_steps, 0)
        _check_min("multiplicity", self.multiplicity, 1, note="None = auto", allow_none=True)
        _check_min("init_steps", self.init_steps, 0, note="None = auto", allow_none=True)
        _check_min("init_grid_budget", self.init_grid_budget, 1)
        _check_min("init_conformer_cap", self.init_conformer_cap, 1)
        _check_min("max_conformers", self.max_conformers, 0, note="0 = all")
        _check_min("num_threads", self.num_threads, 1)
        if not 0.0 <= self.prior_background_weight < 1.0:
            raise ValueError(
                f"prior_background_weight must be in [0, 1), got {self.prior_background_weight!r}."
            )
        _coerce_paths(
            self, "input_file", "conformer_file", "out_dir", "priors_file", "bivariate_priors_file"
        )

        # Gradient labels are only consistent with the energy objective when the
        # geometry is a constrained minimum of the *energy* calculator. With
        # relaxation the geometry is minimized on the optimizer surface, so the
        # projected torsion gradient equals dE*/dtheta only if the two calculators
        # are the same surface. Refuse the mismatched combination rather than feed
        # the GP biased gradient labels (a rigid scan is always consistent).
        if self.run.use_gradients and self.relax and self.energy_method != self.optimizer_method:
            raise ValueError(
                "--use-gradients with --relax requires --energy and --optimizer to be "
                f"the same method (got energy={self.energy_method!r}, "
                f"optimizer={self.optimizer_method!r}). The torsion gradient is only "
                "dE*/dtheta at a constrained minimum of the energy calculator, but the "
                "geometry is relaxed on the optimizer surface. Use "
                f"--optimizer {self.energy_method}, or drop --use-gradients / --relax."
            )

        from bouquet.calculator import CalculatorFactory, check_capabilities

        # Refuse what a method cannot represent as early as possible: the parts that
        # need no molecule (solvent, an explicit charge/multiplicity) are checked
        # here; elements and the molecule-derived charge/spin when it is built.
        for method in dict.fromkeys((self.energy_method, self.optimizer_method)):
            check_capabilities(
                method,
                charge=self.charge or 0,
                multiplicity=self.multiplicity or 1,
                solvent=self.solvent,
            )

        energy_spec = CalculatorFactory.spec(self.energy_method)
        if self.run.use_gradients and energy_spec and not energy_spec.conservative_forces:
            raise ValueError(
                f"--use-gradients requires a method whose forces are exact energy "
                f"derivatives; {self.energy_method!r} predicts forces separately "
                "(non-conservative), so its projected torsion gradients would not "
                "match its energies. Drop --use-gradients or use another --energy."
            )
        # The gradient labels are the energy calculator's forces, with or without
        # relaxation, so they too need validated solvation gradients.
        if (
            self.solvent is not None
            and self.run.use_gradients
            and energy_spec
            and not energy_spec.supports_solvent_forces
        ):
            raise ValueError(
                "--solvent with --use-gradients is not supported for "
                f"--energy {self.energy_method!r}: the gradient labels are its forces, "
                "and its solvation gradients are not validated. Drop --solvent, drop "
                "--use-gradients, or use another --energy (e.g. gfn2/gfnff)."
            )

        # Relaxation needs forces from the optimizer calculator at every step.
        optimizer_spec = CalculatorFactory.spec(self.optimizer_method)
        if (
            self.solvent is not None
            and self.relax
            and optimizer_spec
            and not optimizer_spec.supports_solvent_forces
        ):
            raise ValueError(
                "--solvent with --relax is not supported for "
                f"--optimizer {self.optimizer_method!r}: relaxation needs forces from "
                "the optimizer calculator, and its solvation gradients are not "
                "validated. Drop --solvent, drop --relax, or use another --optimizer "
                "(e.g. gfn2/gfnff, which support --solvent directly)."
            )

        # Derive a run name from the input if one wasn't provided: prefer the
        # SMILES string, otherwise fall back to the input file's stem.
        if self.name is None:
            self.name = self.smiles if self.smiles is not None else self.input_file.stem

    def resolve_init_steps(self, num_dihedrals: int) -> int:
        """Resolve the initial guess count: explicit ``init_steps`` if set, else
        :func:`auto_init_steps` scaled from the active dihedral count."""
        if self.init_steps is not None:
            return self.init_steps
        return auto_init_steps(num_dihedrals)

    def compute_auto_steps(self, num_dihedrals: int, num_initial: int) -> int:
        """Compute the number of optimization steps based on dihedral count.

        Args:
            num_dihedrals: Number of dihedral angles detected
            num_initial: Number of initial conformers/guesses

        Returns:
            Number of optimization steps to perform
        """
        if not self.auto_steps:
            return self.num_steps

        return max(0, auto_total_budget(num_dihedrals) - num_initial)
