"""The ``bouquet`` command line: parse the flags into a :class:`~bouquet.config.Configuration`,
set up the output directory and logging, and hand off to :func:`bouquet.pipeline.run`."""

from __future__ import annotations

import secrets
from argparse import SUPPRESS, ArgumentParser, BooleanOptionalAction
from dataclasses import fields
from pathlib import Path

from bouquet.calculator import CalculatorFactory
from bouquet.config import (
    ACQ_ENGINES,
    DEFAULT_CLASH_RATIO,
    DEFAULT_ENERGY_METHOD,
    DEFAULT_GC_EVERY,
    DEFAULT_INIT_CONFORMER_CAP,
    DEFAULT_INIT_GRID_BUDGET,
    DEFAULT_INIT_METHOD,
    DEFAULT_INIT_STEPS,
    DEFAULT_NUM_STEPS,
    DEFAULT_OPTIMIZER_METHOD,
    DEFAULT_PRIOR_BACKGROUND_WEIGHT,
    DEFAULT_PRIOR_MAX_CONCENTRATION,
    DEFAULT_RING_GRAFTS,
    ENSEMBLE_EXPLORE_MODES,
    GC_D_THRESHOLD,
    GRADIENT_KEEP_MODES,
    GRADIENT_MATRIX_CAP,
    INIT_METHODS,
    KERNEL_ARMS,
    LENGTHSCALE_PRIORS,
    LOWMODE_KICK_DIRS,
    MAX_AUTO_INIT_STEPS,
    RING_SEED_SELECT_RULES,
    TIGHT_OPTIMIZERS,
    Configuration,
    RunOptions,
    parse_certificate_betas,
)

# RunOptions field defaults, keyed by field name (= the dest of the flag that sets it).
_RUN_DEFAULTS = {f.name: f.default for f in fields(RunOptions)}


def _resolve_priors_arg(value: str | None) -> Path | None:
    """Resolve the ``--priors`` argument to a JSON path (or ``None`` = priors off).

    ``None`` (flag omitted) leaves PiBO steering off. The bare-flag sentinel selects
    the bundled fitted priors; anything else is treated as a user-supplied path.
    """
    if value is None:
        return None
    if value == "__bundled__":
        from bouquet.torsion_types import default_priors_path

        return default_priors_path()
    return Path(value)


def _optional_path(value: str) -> Path | None:
    """A path argument where an empty string means "not given" (not the current
    directory, which ``Path("")`` would be); ``"."`` stays a real path."""
    return Path(value) if value else None


def build_parser() -> ArgumentParser:
    """Build the bouquet CLI argument parser (kept free of heavy imports)."""
    available_methods = CalculatorFactory.available_methods()

    parser = ArgumentParser(description="Optimize molecular conformers using Bayesian optimization")
    groups = {
        "input": parser.add_argument_group("Input"),
        "budget": parser.add_argument_group("Budget"),
        "energy": parser.add_argument_group("Energy and geometry"),
        "priors": parser.add_argument_group("Priors"),
        "ensemble": parser.add_argument_group("Ensemble"),
        "guards": parser.add_argument_group("Constraints and guards"),
        "advanced": parser.add_argument_group("Advanced"),
    }
    parser.add_argument(
        "--list-methods",
        action="store_true",
        help="List installed energy/optimizer methods and exit",
    )
    groups["input"].add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (default: cryptographically random)",
    )
    groups["input"].add_argument("--smiles", type=str, help="SMILES string of molecule to optimize")
    groups["input"].add_argument(
        "--file", type=_optional_path, help="File containing the structure to optimize"
    )
    groups["input"].add_argument(
        "--name", type=str, help="Output name (defaults to SMILES or input file name)"
    )
    groups["input"].add_argument(
        "--out-dir",
        type=_optional_path,
        default=None,
        help="Explicit output directory (default: solutions/<name>-<seed>-<method>-<hash>)",
    )
    groups["input"].add_argument(
        "--conformer-file",
        type=_optional_path,
        help="File containing multiple conformers to use as initial guesses "
        "(instead of the planned initial design). Overrides --init-steps.",
    )
    groups["input"].add_argument(
        "--max-conformers",
        type=int,
        default=0,
        help="Cap on conformers taken from --conformer-file (0 = all). A ring-seed "
        ".json is cut with --select-rule; other formats are truncated.",
    )
    groups["input"].add_argument(
        "--select-rule",
        dest="max_conformer_rule",
        choices=RING_SEED_SELECT_RULES,
        default="energy",
        help="How to choose which ring-seed conformers to keep under --max-conformers "
        "(ring-seed .json only). Default: energy.",
    )
    groups["budget"].add_argument(
        "--auto",
        action="store_true",
        help="Set the number of steps based on the number of dihedrals",
    )
    groups["budget"].add_argument(
        "--num-steps",
        type=int,
        default=DEFAULT_NUM_STEPS,
        help="Number of optimization steps to take",
    )
    groups["budget"].add_argument(
        "--init-steps",
        type=int,
        default=None,
        help="Number of initial guesses to make (default: auto-scaled "
        f"min({MAX_AUTO_INIT_STEPS}, max({DEFAULT_INIT_STEPS}, d + 2)) from the active dihedral count; "
        "pass an explicit integer to override; ignored if --conformer-file is provided)",
    )
    groups["budget"].add_argument(
        "--init-method",
        choices=list(INIT_METHODS),
        default=DEFAULT_INIT_METHOD,
        help="How to generate initial guesses (ignored if --conformer-file is "
        "provided): 'etkdg' (default; dimension-scaled ETKDGv3 + MMFF94 pool "
        "clustered in symmetry-reduced torsion space), 'random' (Gaussian draws "
        "around the start geometry), or 'peaks' (prior-peak grid / sampling).",
    )
    # Maximum systematic peak-grid size for --init-method peaks before falling back
    # to weighted sampling of --init-steps points.
    groups["budget"].add_argument(
        "--init-grid-budget",
        type=int,
        default=DEFAULT_INIT_GRID_BUDGET,
        help=SUPPRESS,
    )
    groups["budget"].add_argument(
        "--init-conformers",
        type=int,
        default=DEFAULT_INIT_CONFORMER_CAP,
        help="Maximum number of ETKDG embeddings to generate from SMILES and "
        "score with the energy method, keeping the lowest-energy one as the "
        "starting structure. The actual count scales with ring flexibility; 1 "
        "disables the search (single embedding). Ignored for file/conformer "
        "input.",
    )
    groups["energy"].add_argument(
        "--method",
        choices=available_methods,
        default=None,
        help="Shorthand that sets both --energy and --optimizer to the same "
        "method. An explicit --energy or --optimizer overrides it for that role.",
    )
    groups["energy"].add_argument(
        "--energy",
        choices=available_methods,
        default=None,
        help="Energy method (only methods whose dependencies are installed are "
        f"listed). Default: {DEFAULT_ENERGY_METHOD}, or --method if given.",
    )
    groups["energy"].add_argument(
        "--optimizer",
        choices=available_methods,
        default=None,
        help="Optimizer method (only methods whose dependencies are installed "
        f"are listed). Default: {DEFAULT_OPTIMIZER_METHOD}, or --method if given.",
    )
    groups["energy"].add_argument(
        "--charge",
        type=int,
        default=None,
        help="Total molecular charge. Default: the SMILES/structure's formal charge.",
    )
    groups["energy"].add_argument(
        "--spin",
        "--multiplicity",
        dest="spin",
        type=int,
        default=None,
        help="Spin multiplicity (2S+1). Default: the lowest spin consistent with "
        "the electron count (singlet for an even number of electrons, doublet for "
        "odd). Used by all calculators: psi4 via its constructor, xtb via "
        "uhf=multiplicity-1 on the atoms.",
    )
    groups["energy"].add_argument(
        "--relax",
        action=BooleanOptionalAction,
        default=True,
        help="Relax non-dihedral degrees of freedom before computing energy "
        "(default: on; pass --no-relax for rigid torsion scans)",
    )
    groups["energy"].add_argument(
        "--drop-h-rotors",
        dest="drop_h_c3",
        action=BooleanOptionalAction,
        default=True,
        help="Exclude trivial terminal H-only C3 rotors (-CH3, -NH3+, -SiH3) "
        "from the BO dihedral search when --relax is active so local relaxation "
        "places them instead of spending BO dimensions on methyl hydrogens "
        "(default: on; pass --no-drop-h-rotors to include all rotatable bonds).",
    )
    groups["energy"].add_argument(
        "--solvent",
        type=str,
        default=None,
        help="Implicit solvent model (e.g. 'water'). Default: gas phase (no "
        "solvent). Supported by gfn2 and gfnff (via xtb's native GBSA/ALPB "
        "solvent keyword) and psi4 methods (via DDX continuum solvation); not "
        "supported by: "
        + ", ".join(m for m in available_methods if not CalculatorFactory.spec(m).supports_solvent)
        + ".",
    )

    # Flags below set RunOptions fields: each `dest` is the field name and its default
    # is the field's default, so both are declared once (on RunOptions). Hidden
    # (benchmark / tuning) flags are documented on the RunOptions field instead.
    # run_options_from_args forwards exactly the dests registered here.
    parser.run_option_dests = []

    def run_option(
        *flags: str, dest: str, group: str = "advanced", hidden: bool = False, **kwargs
    ) -> None:
        kwargs.setdefault("default", _RUN_DEFAULTS[dest])
        if hidden:
            kwargs["help"] = SUPPRESS
        groups[group].add_argument(*flags, dest=dest, **kwargs)
        parser.run_option_dests.append(dest)

    run_option(
        "--use-gradients",
        dest="use_gradients",
        action="store_true",
        help="Use the gradient-enhanced GP surrogate: project the calculator's "
        "forces onto each torsion (dE/dtheta) and feed them to the acquisition "
        "GP, so each energy evaluation also contributes a gradient observation.",
    )
    run_option(
        "--grad-refit-dense-until",
        dest="grad_refit_dense_until",
        type=int,
        hidden=True,
    )
    run_option(
        "--lengthscale-prior",
        dest="lengthscale_prior",
        choices=LENGTHSCALE_PRIORS,
        hidden=True,
    )
    run_option("--lowmode-prob", dest="lowmode_prob", type=float, hidden=True)
    run_option("--lowmode-warmup", dest="lowmode_warmup", type=int, hidden=True)
    run_option("--lowmode-kick-deg", dest="lowmode_kick_deg", type=float, hidden=True)
    run_option(
        "--lowmode-kick-dir",
        dest="lowmode_kick_dir",
        choices=LOWMODE_KICK_DIRS,
        hidden=True,
    )
    run_option("--category-prob", dest="category_prob", type=float, hidden=True)
    run_option("--category-warmup", dest="category_warmup", type=int, hidden=True)
    run_option("--category-min-moves", dest="category_min_moves", type=int, hidden=True)
    groups["priors"].add_argument(
        "--priors",
        type=str,
        nargs="?",
        const="__bundled__",
        default=None,
        help="Enable PiBO priors. Bare --priors uses the bundled fitted priors "
        "(gfn2_priors.json); pass a path for a custom JSON. Omit to leave priors off.",
    )
    groups["priors"].add_argument(
        "--bivariate-priors",
        type=_optional_path,
        default=None,
        help="Path to a JSON file of correlated (2D) dihedral priors. Each entry "
        "carries a SMARTS pattern, a topology, and a bivariate von Mises mixture; "
        "matched dihedral pairs are steered jointly instead of independently. "
        "May be given with or without --priors.",
    )
    run_option(
        "--prior-exponent", group="priors", dest="initial_prior_exponent", type=float, hidden=True
    )
    run_option(
        "--prior-decay", group="priors", dest="prior_exponent_decay", type=float, hidden=True
    )
    run_option(
        "--prior-exponent-floor",
        group="priors",
        dest="prior_exponent_floor",
        type=float,
        hidden=True,
    )
    # Cap on the fitted von Mises concentration (kappa) used as a search prior: raw
    # histogram fits can be near-delta (kappa ~1e4), and capping keeps the prior smooth
    # enough for the acquisition optimizer to follow (<= 0 disables the cap).
    groups["priors"].add_argument(
        "--prior-max-concentration",
        type=float,
        default=DEFAULT_PRIOR_MAX_CONCENTRATION,
        help=SUPPRESS,
    )
    # Weight w in [0, 1) of a uniform background mixed into each univariate prior,
    # (1 - w) * vonMises + w * uniform: bounds how strongly one mode can dominate the
    # acquisition and gives a smooth floor (0 disables it).
    groups["priors"].add_argument(
        "--prior-background-weight",
        type=float,
        default=DEFAULT_PRIOR_BACKGROUND_WEIGHT,
        help=SUPPRESS,
    )
    groups["ensemble"].add_argument(
        "--ensemble",
        action="store_true",
        help="Select a Boltzmann ensemble of low-energy conformers, tightly "
        "optimize them all, and write ensemble_final.xyz + ensemble.csv",
    )
    run_option(
        "--ensemble-steps",
        group="ensemble",
        dest="ensemble_steps",
        type=int,
        help="With --ensemble: budget of active level-set exploration steps run "
        "after the main search to discover additional basins. -1 = auto "
        "(scale with rotor count), 0 = passive harvest only, >0 = fixed cap.",
    )
    run_option(
        "--ensemble-diversity",
        group="ensemble",
        dest="ensemble_diversity",
        type=float,
        hidden=True,
    )
    run_option(
        "--ensemble-explore-mode",
        group="ensemble",
        dest="ensemble_explore_mode",
        choices=ENSEMBLE_EXPLORE_MODES,
        hidden=True,
    )
    run_option("--certificate-log", dest="cert_log_path", type=_optional_path, hidden=True)
    run_option(
        "--certificate-betas",
        dest="cert_betas",
        type=parse_certificate_betas,
        hidden=True,
    )
    run_option("--geometry-log", dest="geom_log_path", type=_optional_path, hidden=True)
    run_option("--structure-log", dest="structure_log_path", type=_optional_path, hidden=True)
    run_option("--acq-num-restarts", dest="acq_num_restarts", type=int, hidden=True)
    run_option("--acq-raw-samples", dest="acq_raw_samples", type=int, hidden=True)
    run_option("--acq-engine", dest="acq_engine", choices=ACQ_ENGINES, hidden=True)
    run_option(
        "--gradient-window",
        dest="gradient_window",
        type=int,
        help="Gradient GP: keep gradients for only this many high-leverage points. "
        "0 (default) derives the window from --gradient-matrix-cap instead; a "
        "positive value pins it and ignores the cap. Shrinks the augmented GP to "
        "n + window*d -- a high-d speedup that keeps gradients in the active region.",
    )
    run_option(
        "--gradient-matrix-cap",
        dest="gradient_matrix_cap",
        type=int,
        help="Gradient GP: cap the augmented covariance at N = n + window*d points, "
        f"deriving the window as (cap - n)/d (default {GRADIENT_MATRIX_CAP}, "
        "0 = uncapped). Capping N rather than the point count bounds the cost, "
        "since per-step acquisition time grows with N.",
    )
    run_option(
        "--gradient-window-min",
        dest="gradient_window_min",
        type=int,
        hidden=True,
    )
    run_option(
        "--gradient-keep",
        dest="gradient_keep",
        choices=GRADIENT_KEEP_MODES,
        hidden=True,
    )
    run_option(
        "--tight-optimizer",
        dest="tight_optimizer",
        choices=TIGHT_OPTIMIZERS,
        help="Optimizer for the tight relaxations (final structure, rotamer polish, "
        "ring grafts, ensemble members): 'tric' (default), bouquet's "
        "internal-coordinate minimizer, or 'lbfgs', ASE's Cartesian L-BFGS.",
    )
    run_option(
        "--kernel",
        dest="kernel_arm",
        choices=KERNEL_ARMS,
        help="GP covariance. 'product' (default) shares one lengthscale across all "
        "torsions; 'ard' gives each torsion its own; 'hierarchical' shrinks "
        "per-torsion log-lengthscales toward a shared baseline.",
    )
    run_option(
        "--gc-every",
        dest="gc_every",
        type=int,
        help="Run MMFF-screened graph-subtree crossover every N BO steps to "
        "recombine distinct low-energy basins (default: auto = every "
        f"{DEFAULT_GC_EVERY} steps for d >= {GC_D_THRESHOLD}, off below; set 0 to "
        "disable or a positive integer to force at any d >= 2).",
    )
    run_option(
        "--core-first",
        dest="core_first",
        action="store_true",
        help="Two-stage expanding search for large/branched molecules and oligomers: "
        "Stage 1 optimizes only internal ('core') dihedrals while leaving peripheral "
        "rotors unconstrained during relaxation, then Stage 2 expands to all dihedrals "
        "seeded from the top distinct Stage 1 folds. Falls back to standard BO if "
        "no core/peripheral split exists.",
    )
    run_option("--core-min-heavy", dest="core_min_heavy", type=int, hidden=True)
    run_option("--core-fraction", dest="core_fraction", type=float, hidden=True)
    run_option("--core-seeds", dest="core_seeds", type=int, hidden=True)
    run_option(
        "--ring-grafts",
        dest="ring_grafts",
        type=int,
        help="Post-BO alternate-ring x best-exocyclic grafts to relax on "
        f"flexible-ring molecules (default: {DEFAULT_RING_GRAFTS}; 0 disables). "
        "Reuses alternate ring puckers already embedded in the initial ETKDG pool.",
    )
    run_option(
        "--retain-bonds",
        group="guards",
        dest="retain_bonds",
        action="store_true",
        help="Also reject any evaluated geometry that BROKE a bond relative to the "
        "initial structure (the optimizer can dissociate strained or unusual species "
        "into a spurious lower minimum). Such points get a failure energy so they're "
        "never selected; a final relaxation that breaks bonds reverts to the "
        "constrained best. Bond *formation* is already rejected by default -- see "
        "--no-species-guard.",
    )
    run_option(
        "--no-rotamer-polish",
        dest="rotamer_polish",
        action="store_false",
        help="Disable the post-relaxation rotamer polish, which tries +120/+180/+240 "
        "degrees on one rotor at a time and keeps any lower minimum. With --ensemble "
        "it flips the lowest members and adds every distinct minimum it reaches to "
        "the ensemble.",
    )
    run_option(
        "--rerank-window",
        dest="rerank_window_kcal",
        type=float,
        help="Final re-rank window in kcal/mol: before rotamer polish, tight-relax "
        "(unconstrained) the torsion-distinct search points within this window of the "
        "best and keep the lowest, since the search's quick pinned relaxation can rank "
        "soft folds too high. At most max(10, d) points. 0 disables it.",
    )
    run_option("--rerank-max", dest="rerank_max", type=int, hidden=True)
    run_option(
        "--no-species-guard",
        group="guards",
        dest="species_guard",
        action="store_false",
        help="Disable the default rejection of geometries whose relaxation formed a "
        "new bond. Such a collapse reports a spuriously huge negative energy, becomes "
        "the incumbent, and traps the search there for the rest of the budget.",
    )
    run_option(
        "--no-clash-constraint",
        group="guards",
        dest="clash_constraint",
        action="store_false",
        help="Search the full torsion box instead of restricting the acquisition "
        "optimizer to sterically feasible geometries.",
    )
    run_option(
        "--clash-threshold",
        group="guards",
        dest="clash_threshold",
        type=float,
        metavar="RATIO",
        help="Worst permitted non-bonded contact, as a fraction of the summed van der "
        "Waals radii, for the acquisition feasibility region. Applied to the rigid "
        "geometry before relaxation, so it must be looser than a relaxed conformer "
        f"would show (default {DEFAULT_CLASH_RATIO}; 0.8 is far too tight and "
        "discards most of the good conformers).",
    )
    run_option(
        "--clash-include-hbonds",
        group="guards",
        dest="clash_exclude_hbonds",
        action="store_false",
        help="Include polar-H...(N,O,F,S) pairs in the clash test. Off by default "
        "because a real intramolecular H-bond sits near 0.5x the summed vdW radii, so "
        "screening those pairs rejects exactly the folded conformers worth finding.",
    )
    return parser


def run_options_from_args(parser: ArgumentParser, args) -> RunOptions:
    """The :class:`RunOptions` set by the flags ``build_parser`` registered for it
    (fields without a flag keep their defaults)."""
    return RunOptions(**{dest: getattr(args, dest) for dest in parser.run_option_dests})


def config_from_args(parser: ArgumentParser, args) -> Configuration:
    """The run :class:`Configuration` for parsed ``args``; raises ``ValueError`` for
    invalid settings.

    Fills in ``args.seed`` (cryptographically random) and the methods when they are
    omitted, so ``args`` (saved as run_params.json) records what actually ran.
    ``--method`` sets both roles; an explicit ``--energy`` / ``--optimizer`` wins.
    """
    if args.seed is None:
        args.seed = secrets.randbelow(2**31)
    if args.energy is None:
        args.energy = args.method if args.method is not None else DEFAULT_ENERGY_METHOD
    if args.optimizer is None:
        args.optimizer = args.method if args.method is not None else DEFAULT_OPTIMIZER_METHOD
    return Configuration(
        smiles=args.smiles,
        input_file=args.file,
        name=args.name,
        out_dir=args.out_dir,
        conformer_file=args.conformer_file,
        max_conformers=args.max_conformers,
        max_conformer_rule=args.max_conformer_rule,
        energy_method=args.energy,
        optimizer_method=args.optimizer,
        num_steps=args.num_steps,
        init_steps=args.init_steps,
        init_method=args.init_method,
        init_grid_budget=args.init_grid_budget,
        init_conformer_cap=args.init_conformers,
        auto_steps=args.auto,
        relax=args.relax,
        drop_h_c3=args.drop_h_c3,
        solvent=args.solvent,
        seed=args.seed,
        charge=args.charge,
        multiplicity=args.spin,
        priors_file=_resolve_priors_arg(args.priors),
        bivariate_priors_file=args.bivariate_priors,
        prior_max_concentration=args.prior_max_concentration,
        prior_background_weight=args.prior_background_weight,
        ensemble=args.ensemble,
        run=run_options_from_args(parser, args),
    )


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_methods:
        for name, desc in sorted(CalculatorFactory.describe_methods().items()):
            print(f"{name:10s} {desc}")
        return

    try:
        config = config_from_args(parser, args)
    except ValueError as exc:
        parser.error(str(exc))

    # Defer the heavy scientific stack until the arguments are valid.
    from bouquet import pipeline
    from bouquet.io import create_output_directory, save_run_parameters, setup_logging
    from bouquet.surrogate import botorch_fast_path_blockers

    # Make an output directory (respecting explicit --out-dir if provided)
    if config.out_dir is not None:
        config.out_dir.mkdir(parents=True, exist_ok=True)
    else:
        config.out_dir = create_output_directory(
            config.name, config.seed, config.energy_method, args.__dict__
        )
    save_run_parameters(config.out_dir, args.__dict__)

    logger = setup_logging(config.out_dir)
    logger.info(f"Started optimizing the conformers for {config.name}")
    if blockers := botorch_fast_path_blockers():
        logger.warning(
            "BoTorch is NOT using its batched L-BFGS-B (%s); acquisition will be "
            "several times slower. Install the locked environment (scipy<1.18).",
            "; ".join(blockers),
        )

    pipeline.run(config)


if __name__ == "__main__":
    main()
