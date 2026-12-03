import secrets
from argparse import SUPPRESS, ArgumentParser, BooleanOptionalAction
from dataclasses import fields
from pathlib import Path

from bouquet.calculator import CalculatorFactory
from bouquet.config import (
    DEFAULT_CLASH_RATIO,
    DEFAULT_ENERGY_METHOD,
    DEFAULT_GC_EVERY,
    DEFAULT_INIT_CONFORMER_CAP,
    DEFAULT_INIT_GRID_BUDGET,
    DEFAULT_INIT_METHOD,
    DEFAULT_INIT_STEPS,
    DEFAULT_MIN_AUTO_BO_STEPS,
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
    Configuration,
    RunOptions,
    auto_total_budget,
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


def build_parser() -> ArgumentParser:
    """Build the bouquet CLI argument parser (kept free of heavy imports)."""
    available_methods = CalculatorFactory.available_methods()

    parser = ArgumentParser(description="Optimize molecular conformers using Bayesian optimization")
    parser.add_argument(
        "--list-methods",
        action="store_true",
        help="List installed energy/optimizer methods and exit",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (default: cryptographically random)",
    )
    parser.add_argument("--smiles", type=str, help="SMILES string of molecule to optimize")
    parser.add_argument("--file", type=Path, help="File containing the structure to optimize")
    parser.add_argument(
        "--name", type=str, help="Output name (defaults to SMILES or input file name)"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Explicit output directory (default: solutions/<name>-<seed>-<method>-<hash>)",
    )
    parser.add_argument(
        "--conformer-file",
        type=Path,
        help="File containing multiple conformers to use as initial guesses "
        "(instead of random sampling). Overrides --init-steps.",
    )
    parser.add_argument(
        "--max-conformers",
        type=int,
        default=0,
        help="Cap on conformers taken from --conformer-file (0 = all). A ring-seed "
        ".json is cut with --select-rule; other formats are truncated.",
    )
    parser.add_argument(
        "--select-rule",
        default="energy",
        help="How to choose which ring-seed conformers to keep under --max-conformers "
        "(ring-seed .json only): energy, coverage, novelty, diversity, population, "
        "geometry, hybrid. Default: energy.",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Set the number of steps based on the number of dihedrals",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=DEFAULT_NUM_STEPS,
        help="Number of optimization steps to take",
    )
    parser.add_argument(
        "--init-steps",
        type=int,
        default=None,
        help="Number of initial guesses to make (default: auto-scaled "
        f"min({MAX_AUTO_INIT_STEPS}, max({DEFAULT_INIT_STEPS}, d + 2)) from the active dihedral count; "
        "pass an explicit integer to override; ignored if --conformer-file is provided)",
    )
    parser.add_argument(
        "--init-method",
        choices=list(INIT_METHODS),
        default=DEFAULT_INIT_METHOD,
        help="How to generate initial guesses (ignored if --conformer-file is "
        "provided): 'etkdg' (default; dimension-scaled ETKDGv3 + MMFF94 pool "
        "clustered in symmetry-reduced torsion space), 'random' (Gaussian draws "
        "around the start geometry), or 'peaks' (prior-peak grid / sampling).",
    )
    # "Maximum systematic peak-grid size for --init-method peaks before "
    # "falling back to weighted sampling of --init-steps points."
    parser.add_argument(
        "--init-grid-budget",
        type=int,
        default=DEFAULT_INIT_GRID_BUDGET,
        help=SUPPRESS,
    )
    parser.add_argument(
        "--init-conformers",
        type=int,
        default=DEFAULT_INIT_CONFORMER_CAP,
        help="Maximum number of ETKDG embeddings to generate from SMILES and "
        "score with the energy method, keeping the lowest-energy one as the "
        "starting structure. The actual count scales with ring flexibility; 1 "
        "disables the search (single embedding). Ignored for file/conformer "
        "input.",
    )
    parser.add_argument(
        "--method",
        choices=available_methods,
        default=None,
        help="Shorthand that sets both --energy and --optimizer to the same "
        "method. An explicit --energy or --optimizer overrides it for that role.",
    )
    parser.add_argument(
        "--energy",
        choices=available_methods,
        default=None,
        help="Energy method (only methods whose dependencies are installed are "
        f"listed). Default: {DEFAULT_ENERGY_METHOD}, or --method if given.",
    )
    parser.add_argument(
        "--optimizer",
        choices=available_methods,
        default=None,
        help="Optimizer method (only methods whose dependencies are installed "
        f"are listed). Default: {DEFAULT_OPTIMIZER_METHOD}, or --method if given.",
    )
    parser.add_argument(
        "--charge",
        type=int,
        default=None,
        help="Total molecular charge. Default: the SMILES/structure's formal charge.",
    )
    parser.add_argument(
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
    parser.add_argument(
        "--relax",
        action=BooleanOptionalAction,
        default=True,
        help="Relax non-dihedral degrees of freedom before computing energy "
        "(default: on; pass --no-relax for rigid torsion scans)",
    )
    parser.add_argument(
        "--drop-h-rotors",
        dest="drop_h_c3",
        action=BooleanOptionalAction,
        default=True,
        help="Exclude trivial terminal H-only C3 rotors (-CH3, -NH3+, -SiH3) "
        "from the BO dihedral search when --relax is active so local relaxation "
        "places them instead of spending BO dimensions on methyl hydrogens "
        "(default: on; pass --no-drop-h-rotors to include all rotatable bonds).",
    )
    parser.add_argument(
        "--solvent",
        type=str,
        default=None,
        help="Implicit solvent model (e.g. 'water'). Default: gas phase (no "
        "solvent). Supported by gfn2 and gfnff (via xtb's native GBSA/ALPB "
        "solvent keyword) and psi4 methods (via DDX continuum solvation); not "
        "supported by gfn0 (no fitted GBSA parameters), ani, aimnet2, mmff, "
        "or uff.",
    )

    # Flags below set RunOptions fields: each `dest` is the field name and its default
    # is the field's default, so both are declared once (on RunOptions). Hidden
    # (benchmark / tuning) flags are documented on the RunOptions field instead.
    # run_options_from_args forwards exactly the dests registered here.
    parser.run_option_dests = []

    def run_option(*flags: str, dest: str, hidden: bool = False, **kwargs) -> None:
        kwargs.setdefault("default", _RUN_DEFAULTS[dest])
        if hidden:
            kwargs["help"] = SUPPRESS
        parser.add_argument(*flags, dest=dest, **kwargs)
        parser.run_option_dests.append(dest)

    run_option(
        "--use-gradients",
        dest="use_gradients",
        action="store_true",
        help="Use the gradient-enhanced GP surrogate: project the calculator's "
        "forces onto each torsion (dE/dtheta) and feed them to the acquisition "
        "GP, so each energy evaluation also contributes a gradient observation.",
    )
    run_option("--grad-refit-dense-until", dest="grad_refit_dense_until", type=int, hidden=True)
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
        "--lowmode-kick-dir", dest="lowmode_kick_dir", choices=LOWMODE_KICK_DIRS, hidden=True
    )
    run_option("--category-prob", dest="category_prob", type=float, hidden=True)
    run_option("--category-warmup", dest="category_warmup", type=int, hidden=True)
    run_option("--category-min-moves", dest="category_min_moves", type=int, hidden=True)
    parser.add_argument(
        "--priors",
        type=str,
        nargs="?",
        const="__bundled__",
        default=None,
        help="Enable PiBO priors. Bare --priors uses the bundled fitted priors "
        "(gfn2_priors.json); pass a path for a custom JSON. Omit to leave priors off.",
    )
    parser.add_argument(
        "--bivariate-priors",
        type=Path,
        default=None,
        help="Path to a JSON file of correlated (2D) dihedral priors. Each entry "
        "carries a SMARTS pattern, a topology, and a bivariate von Mises mixture; "
        "matched dihedral pairs are steered jointly instead of independently. "
        "May be given with or without --priors.",
    )
    run_option("--prior-exponent", dest="initial_prior_exponent", type=float, hidden=True)
    run_option("--prior-decay", dest="prior_exponent_decay", type=float, hidden=True)
    run_option("--prior-exponent-floor", dest="prior_exponent_floor", type=float, hidden=True)
    # Cap on the fitted von Mises concentration (kappa) used as a search prior: raw
    # histogram fits can be near-delta (kappa ~1e4), and capping keeps the prior smooth
    # enough for the acquisition optimizer to follow (<= 0 disables the cap).
    parser.add_argument(
        "--prior-max-concentration",
        type=float,
        default=DEFAULT_PRIOR_MAX_CONCENTRATION,
        help=SUPPRESS,
    )
    # Weight w in [0, 1) of a uniform background mixed into each univariate prior,
    # (1 - w) * vonMises + w * uniform: bounds how strongly one mode can dominate the
    # acquisition and gives a smooth floor (0 disables it).
    parser.add_argument(
        "--prior-background-weight",
        type=float,
        default=DEFAULT_PRIOR_BACKGROUND_WEIGHT,
        help=SUPPRESS,
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Select a Boltzmann ensemble of low-energy conformers, tightly "
        "optimize them all, and write ensemble_final.xyz + ensemble.csv",
    )
    run_option(
        "--ensemble-steps",
        dest="ensemble_steps",
        type=int,
        help="With --ensemble: budget of active level-set exploration steps run "
        "after the main search to discover additional basins. -1 = auto "
        "(scale with rotor count), 0 = passive harvest only, >0 = fixed cap.",
    )
    run_option("--ensemble-diversity", dest="ensemble_diversity", type=float, hidden=True)
    run_option(
        "--ensemble-explore-mode",
        dest="ensemble_explore_mode",
        choices=ENSEMBLE_EXPLORE_MODES,
        hidden=True,
    )
    run_option("--certificate-log", dest="cert_log_path", type=Path, hidden=True)
    run_option("--certificate-betas", dest="cert_betas", type=parse_certificate_betas, hidden=True)
    run_option("--geometry-log", dest="geom_log_path", type=Path, hidden=True)
    run_option("--structure-log", dest="structure_log_path", type=Path, hidden=True)
    run_option("--acq-num-restarts", dest="acq_num_restarts", type=int, hidden=True)
    run_option("--acq-raw-samples", dest="acq_raw_samples", type=int, hidden=True)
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
    run_option("--gradient-window-min", dest="gradient_window_min", type=int, hidden=True)
    run_option("--gradient-keep", dest="gradient_keep", choices=GRADIENT_KEEP_MODES, hidden=True)
    run_option(
        "--kernel",
        dest="kernel_arm",
        choices=KERNEL_ARMS,
        help="GP covariance. 'product' (default) is a product of per-torsion "
        "periodic kernels sharing one lengthscale; 'ard' gives each torsion its own.",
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
        "--ring-grafts",
        dest="ring_grafts",
        type=int,
        help="Post-BO alternate-ring x best-exocyclic grafts to relax on "
        f"flexible-ring molecules (default: {DEFAULT_RING_GRAFTS}; 0 disables). "
        "Reuses alternate ring puckers already embedded in the initial ETKDG pool.",
    )
    run_option(
        "--retain-bonds",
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
        "--no-species-guard",
        dest="species_guard",
        action="store_false",
        help="Disable the default rejection of geometries whose relaxation formed a "
        "new bond. Such a collapse reports a spuriously huge negative energy, becomes "
        "the incumbent, and traps the search there for the rest of the budget.",
    )
    run_option(
        "--no-clash-constraint",
        dest="clash_constraint",
        action="store_false",
        help="Search the full torsion box instead of restricting the acquisition "
        "optimizer to sterically feasible geometries.",
    )
    run_option(
        "--clash-threshold",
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


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_methods:
        for name, desc in sorted(CalculatorFactory.describe_methods().items()):
            print(f"{name:10s} {desc}")
        return

    if args.seed is None:
        args.seed = secrets.randbelow(2**31)

    # --method is shorthand for setting both roles at once. An explicit
    # --energy/--optimizer wins for its role; otherwise fall back to --method,
    # then to the per-role default.
    if args.energy is None:
        args.energy = args.method if args.method is not None else DEFAULT_ENERGY_METHOD
    if args.optimizer is None:
        args.optimizer = args.method if args.method is not None else DEFAULT_OPTIMIZER_METHOD

    # Multiplicity (2S+1) must be a positive integer; anything <= 0 yields an
    # invalid unpaired-electron count (uhf = multiplicity - 1) when stamped onto
    # the atoms in apply_charge_spin. Reject it before touching any structure.
    if args.spin is not None and args.spin < 1:
        parser.error(f"--spin/--multiplicity must be a positive integer, got {args.spin}")

    # Search / surrogate / benchmark knobs handed to run_optimization: every flag
    # whose dest names a RunOptions field (fields without a flag keep their default).
    # Validation lives in RunOptions.__post_init__ and Configuration.__post_init__.
    try:
        run_opts = run_options_from_args(parser, args)
        config = Configuration(
            smiles=args.smiles,
            input_file=args.file,
            name=args.name,
            out_dir=args.out_dir,
            conformer_file=args.conformer_file,
            max_conformers=args.max_conformers,
            max_conformer_rule=args.select_rule,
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
            priors_file=_resolve_priors_arg(args.priors),
            bivariate_priors_file=args.bivariate_priors,
            prior_max_concentration=args.prior_max_concentration,
            prior_background_weight=args.prior_background_weight,
            ensemble=args.ensemble,
            run=run_opts,
        )
    except ValueError as exc:
        parser.error(str(exc))

    # Defer heavy scientific-stack imports (numpy, rdkit, torch, botorch, ase)
    # until after argument parsing and validation succeed.
    from rdkit import Chem

    from bouquet.io import (
        create_output_directory,
        save_ensemble,
        save_run_parameters,
        save_structure,
        setup_logging,
    )
    from bouquet.solver import plan_initial_points, run_optimization
    from bouquet.structure import (
        align_conformers_to_mol,
        apply_charge_spin,
        default_multiplicity,
        get_conformers_from_file,
        get_initial_candidates,
        get_initial_structure_from_file,
        initial_pool_size,
        plan_etkdg_initial_points,
        select_initial_structure,
    )
    from bouquet.topology import detect_dihedrals, dihedral_angles

    # Make an output directory (respecting explicit --out-dir if provided)
    if config.out_dir is not None:
        out_dir = config.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = create_output_directory(
            config.name, config.seed, config.energy_method, args.__dict__
        )
        config.out_dir = out_dir

    save_run_parameters(out_dir, args.__dict__)

    # Set up the logging
    logger = setup_logging(out_dir)
    logger.info(f"Started optimizing the conformers for {config.name}")
    from bouquet.surrogate import botorch_fast_path_blockers

    if blockers := botorch_fast_path_blockers():
        logger.warning(
            "BoTorch is NOT using its batched L-BFGS-B (%s); acquisition will be "
            "several times slower. Install the locked environment (scipy<1.18).",
            "; ".join(blockers),
        )

    # Make the initial guess
    if config.input_file is None:
        # Embed a single unified ETKDGv3 + MMFF94 conformer pool so both
        # flexible-ring initial structure selection (deduped to <= candidate_cap
        # distinct low-MMFF structures before scoring with calc) and
        # --init-method etkdg BO cluster seeding share the exact same embeddings
        # without re-running RDKit twice. A conformer file supplies its own
        # starting points, so it needs neither.
        candidate_cap = 1 if config.conformer_file is not None else config.init_conformer_cap
        pool_size = (
            initial_pool_size(
                config.smiles,
                candidate_cap=candidate_cap,
                init_method=config.init_method,
                drop_h_c3=config.drop_h_c3 and config.relax,
            )
            if config.conformer_file is None
            else None
        )
        candidates, mol = get_initial_candidates(
            config.smiles,
            seed=config.seed,
            max_confs=candidate_cap,
            pool_size=pool_size,
        )
    else:
        # this will just read the geometry from the file (single candidate)
        init_atoms, mol = get_initial_structure_from_file(str(config.input_file))
        candidates = [init_atoms]
    logger.info(f"Determined initial structure with {len(candidates[0])} atoms")

    # Charge + spin. Charge defaults to the molecule's formal charge (--charge
    # overrides); multiplicity comes from --multiplicity. psi4 reads these from its
    # constructor (CalculatorFactory.from_config -> config.charge/multiplicity);
    # xtb reads them off the Atoms (sum of initial charges / magnetic moments), so
    # stamp them here too -- they propagate through atoms.copy() into every
    # evaluation. uhf = multiplicity - 1 (number of unpaired electrons). Stamp
    # every candidate so the calculator reads the right state when scoring them
    # (all candidates share composition, so the multiplicity is the same).
    config.charge = args.charge if args.charge is not None else Chem.GetFormalCharge(mol)
    config.multiplicity = (
        args.spin if args.spin is not None else default_multiplicity(candidates[0], config.charge)
    )
    for cand in candidates:
        apply_charge_spin(cand, config.charge, config.multiplicity)

    # Energy calculator, built early so we can score the initial-structure
    # candidates with the run's energy method (relax_calc is built later, just
    # before the BO loop, since scoring needs single-point energies only).
    calc = CalculatorFactory.from_config(config, for_optimizer=False, mol=mol)

    # Pick the lowest-energy ETKDG embedding as the starting structure.
    init_atoms, _ = select_initial_structure(candidates, calc)

    # Detect the dihedral angles (drop trivial H-only C3 tops when relaxing
    # unless opted out via --no-drop-h-rotors).
    dihedrals = detect_dihedrals(mol, drop_h_c3=config.drop_h_c3 and config.relax)
    logger.info(f"Detected {len(dihedrals)} active dihedral angles")

    # Load conformers if provided
    initial_conformers = None
    if config.conformer_file is not None:
        initial_conformers = get_conformers_from_file(
            str(config.conformer_file),
            max_conformers=config.max_conformers,
            select_rule=config.max_conformer_rule,
        )
        picked = (
            f" (capped at {config.max_conformers} by '{config.max_conformer_rule}')"
            if config.max_conformers
            else ""
        )
        logger.info(
            f"Loaded {len(initial_conformers)} conformers from {config.conformer_file}{picked}"
        )
        # Torsions index atoms in mol's order: verify each conformer corresponds
        # atom-for-atom (reordering it if needed; unmappable ones are rejected).
        initial_conformers = align_conformers_to_mol(initial_conformers, mol, init_atoms)
        # Stamp charge/spin on conformer atoms too, so xtb reads them per-eval.
        for conf in initial_conformers:
            apply_charge_spin(conf, config.charge, config.multiplicity)

    # Create prior module if priors file provided. This drives PiBO acquisition
    # steering and is only built when --priors is given.
    prior_module = None
    if dihedrals and (config.priors_file is not None or config.bivariate_priors_file is not None):
        from bouquet.priors import create_prior_module

        # Get dihedral atom tuples
        dihedral_tuples = [d.chain for d in dihedrals]
        # <=0 disables the cap (use the raw fitted concentrations).
        max_conc = config.prior_max_concentration if config.prior_max_concentration > 0 else None
        prior_module = create_prior_module(
            mol=mol,
            dihedrals=dihedral_tuples,
            univariate_file=config.priors_file,
            bivariate_file=config.bivariate_priors_file,
            max_concentration=max_conc,
            background_weight=config.prior_background_weight,
        )
        sources = [
            str(f) for f in (config.priors_file, config.bivariate_priors_file) if f is not None
        ]
        logger.info(f"Created prior module from {', '.join(sources)}")
        logger.info(prior_module.describe())

    # Assign torsion-library SMARTS categories to every dihedral. This ties chemically-
    # equivalent rotors for the category-tied collective move and is independent of the
    # fitted priors above -- so category moves are available even with PiBO steering off
    # (the auto-default fires on large molecules with real repeat structure).
    from bouquet.torsion_types import assign_categories

    category_assignments = assign_categories(mol, [d.chain for d in dihedrals])
    logger.info(
        f"Assigned torlib categories to {len(category_assignments)} of {len(dihedrals)} dihedrals"
    )

    # Plan initial guesses from ETKDG+MMFF94 distinct clusters (default) or
    # prior peaks (--init-method peaks). Conformers take precedence; --init-method
    # random leaves initial_dihedrals=None for Gaussian draws around the start.
    init_steps = config.resolve_init_steps(len(dihedrals))
    initial_dihedrals = None
    # Under --auto, cap the number of seeded points so the initial design can't
    # consume the whole budget and leave zero BO refinement (worst on small
    # molecules, where a peak grid can be >= the auto total).
    auto_init_cap = (
        max(1, auto_total_budget(len(dihedrals)) - DEFAULT_MIN_AUTO_BO_STEPS)
        if config.auto_steps
        else None
    )
    if dihedrals and config.init_method == "etkdg" and initial_conformers is None:
        from bouquet.clash import build_feasibility

        feasible = (
            build_feasibility(
                init_atoms,
                mol,
                dihedrals,
                threshold=config.run.clash_threshold,
                exclude_hbonds=config.run.clash_exclude_hbonds,
            )
            if config.run.clash_constraint
            else None
        )
        max_init = init_steps if auto_init_cap is None else min(init_steps, auto_init_cap)
        planned = plan_etkdg_initial_points(
            mol,
            init_atoms,
            dihedrals,
            max_points=max_init,
            seed=config.seed,
            feasible=feasible,
        )
        if len(planned) > 0:
            initial_dihedrals = planned
        else:
            # Carry the --auto cap into the random fallback (max_init == init_steps
            # outside --auto), so it is also the count the BO budget is reduced by.
            init_steps = max_init
            logger.info(
                "ETKDG cluster seeding found no distinct clash-free clusters; "
                "falling back to random initial guesses."
            )
    elif dihedrals and config.init_method == "peaks" and initial_conformers is None:
        from bouquet.priors import create_prior_module

        planning_module = prior_module
        if planning_module is None:
            planning_module = create_prior_module(mol=mol, dihedrals=[d.chain for d in dihedrals])
        start_coords = dihedral_angles(init_atoms, dihedrals)
        # The grid is best-first, so the --auto cap keeps the most probable mode
        # combinations.
        max_init = auto_init_cap
        initial_dihedrals = plan_initial_points(
            planning_module,
            len(dihedrals),
            start_coords,
            init_steps,
            config.init_grid_budget,
            config.seed,
            max_points=max_init,
            symmetry_orders=[d.symmetry_order for d in dihedrals],
        )
        logger.info(
            f"Planned {len(initial_dihedrals)} prior-peak initial guesses "
            f"(grid budget {config.init_grid_budget}"
            + (
                f", capped at {max_init} to keep >= {DEFAULT_MIN_AUTO_BO_STEPS} BO steps"
                if max_init is not None
                else ""
            )
            + ")"
        )

    # Compute the number of optimization steps (handles auto mode)
    if initial_conformers is not None:
        initial_count = len(initial_conformers)
    elif initial_dihedrals is not None:
        initial_count = len(initial_dihedrals)
    else:
        initial_count = init_steps
    num_steps = config.compute_auto_steps(len(dihedrals), initial_count)

    # Save the initial guess
    save_structure(out_dir, init_atoms, "initial.xyz")

    # Optimizer calculator for the BO relaxations (the energy calc was built
    # earlier to score the initial-structure candidates).
    relax_calc = CalculatorFactory.from_config(config, for_optimizer=True, mol=mol)

    # Full geometries whose RING PUCKERS should be able to enter the ensemble: the
    # BO loop turns rotatable bonds only, so every evaluated point inherits the start
    # structure's ring geometry -- ring conformations can only come from these
    # initial full structures. Feed the scored ETKDG embeddings (all of them, not
    # just the lowest-energy start we keep) plus any --conformer-file set into the
    # harvest's tight-opt (see _perform_ensemble_relaxation). Only used in --ensemble.
    ensemble_seed_geometries = list(candidates)
    if initial_conformers is not None:
        ensemble_seed_geometries += initial_conformers

    result = run_optimization(
        init_atoms,
        dihedrals,
        num_steps,
        calc,
        relax_calc,
        init_steps,
        out_dir,
        relax=config.relax,
        seed=config.seed,
        initial_conformers=initial_conformers,
        initial_dihedrals=initial_dihedrals,
        prior_module=prior_module,
        category_assignments=category_assignments,
        return_ensemble=config.ensemble,
        ensemble_seed_geometries=ensemble_seed_geometries,
        mol=mol,
        opts=config.run,
    )

    if config.ensemble:
        final_atoms, ensemble = result
        save_ensemble(out_dir, ensemble)
        logger.info(f"Wrote {len(ensemble)}-conformer ensemble to {out_dir}")
    else:
        final_atoms = result

    # Save the final structure
    save_structure(out_dir, final_atoms, "final.xyz")
    logger.info(f"Done. Files are stored in {str(out_dir)}")


if __name__ == "__main__":
    main()
