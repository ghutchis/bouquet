"""A complete bouquet run from a :class:`~bouquet.config.Configuration`.

:func:`prepare` builds everything the search needs (start structure, dihedrals,
calculators, priors, categories and the initial design); :func:`run` prepares,
runs the search and writes the outputs. The CLI is argument parsing, output-
directory setup and logging around :func:`run`; library callers can use either
step directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from bouquet.calculator import CalculatorFactory, check_capabilities
from bouquet.config import DEFAULT_MIN_AUTO_BO_STEPS, Configuration, auto_total_budget

if TYPE_CHECKING:
    import numpy as np
    from ase import Atoms
    from ase.calculators.calculator import Calculator
    from rdkit import Chem

    from bouquet.priors import DihedralPriorModule
    from bouquet.topology import DihedralInfo

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PreparedRun:
    """Everything :func:`bouquet.solver.run_optimization` needs for one run."""

    init_atoms: Atoms
    mol: Chem.Mol
    dihedrals: list[DihedralInfo]
    calc: Calculator
    relax_calc: Calculator
    init_steps: int
    num_steps: int
    initial_conformers: list[Atoms] | None
    initial_dihedrals: np.ndarray | None
    prior_module: DihedralPriorModule | None
    category_assignments: dict
    # Full geometries whose ring puckers may enter the ensemble (see prepare).
    ensemble_seed_geometries: list[Atoms]


@dataclass(slots=True)
class RunResult:
    """The outcome of :func:`run`."""

    final_atoms: Atoms
    # (atoms, relative energy eV, Boltzmann weight), lowest first; None without
    # Configuration.ensemble.
    ensemble: list[tuple[Atoms, float, float]] | None = None


def load_initial_conformers(
    path: Path, max_conformers: int = 0, select_rule: str = "energy"
) -> list[Atoms]:
    """Read ``--conformer-file`` conformers, as neutral structures.

    A ring-MTD seed file (``.json``) is cut to ``max_conformers`` with
    ``select_rule`` (see :func:`bouquet.rings.select.select_seeds`); the file keeps
    every ring state found, so any rule can be re-scored offline. Other formats have
    no ranking and are truncated (see
    :func:`bouquet.structure.get_conformers_from_file`).

    Ring-seed conformers do NOT carry their ring pucker into the search: the search
    applies each conformer's dihedral angles to the single start structure, so only
    torsions transfer; the geometries themselves reach the ensemble harvest under
    ``--ensemble``. To search FROM a ring state, make it the start structure
    (``--file``).
    """
    from bouquet.structure import get_conformers_from_file, stamp_neutral

    if Path(path).suffix.lower() != ".json":
        return get_conformers_from_file(str(path), max_conformers=max_conformers)
    from bouquet.rings.seeds import read_seeds

    seeds = read_seeds(str(path))
    conformers = seeds.select(max_conformers, select_rule) if max_conformers else seeds.conformers()
    if not conformers:
        raise ValueError(f"No conformers found in file: {path}")
    stamp_neutral(conformers)
    return conformers


def prepare(config: Configuration) -> PreparedRun:
    """Build the start structure, calculators, priors and initial design for a run.

    Resolves ``config.charge`` / ``config.multiplicity`` when they are None (the
    molecule's formal charge; the lowest spin consistent with its electron count).
    """
    from rdkit import Chem

    from bouquet.structure import (
        FILE_BOND_TABLE_FORMATS,
        align_conformers_to_mol,
        apply_charge_spin,
        default_multiplicity,
        get_initial_candidates,
        get_initial_structure_from_file,
        initial_pool_size,
        select_initial_structure,
    )
    from bouquet.topology import (
        BOND_FORMATION_TOL,
        detect_dihedrals,
        extra_perceived_bonds,
    )

    if config.input_file is None:
        # Embed one ETKDGv3 + MMFF94 pool shared by the start-structure choice
        # (deduplicated to <= candidate_cap distinct low-MMFF structures before
        # scoring with calc) and --init-method etkdg cluster seeding, so RDKit runs
        # once. A conformer file supplies its own starting points, so it needs
        # neither.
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
        # Only a bond table read from the file is independent of the coordinates;
        # where RDKit perceives bonds from them (.xyz, .pdb), an overlap is
        # already in the bond table and this comparison cannot see it.
        has_bond_table = config.input_file.suffix.lower() in FILE_BOND_TABLE_FORMATS
        extra = extra_perceived_bonds(init_atoms, mol) if has_bond_table else []
        if extra:
            n_severe = len(extra_perceived_bonds(init_atoms, mol, tol=BOND_FORMATION_TOL))
            syms = init_atoms.get_chemical_symbols()
            examples = ", ".join(f"{syms[i]}{i}-{syms[j]}{j} ({d:.2f} A)" for i, j, d in extra[:3])
            uses_gfnff = "gfnff" in (config.energy_method, config.optimizer_method)
            gfnff_note = (
                " GFN-FF builds its covalent topology from these coordinates and will "
                "lock overlapping atoms into spurious bonds;"
                if uses_gfnff
                else ""
            )
            logger.warning(
                f"Input structure {config.input_file} has {len(extra)} non-bonded contact(s) "
                f"within covalent bond-perception range ({n_severe} inside {BOND_FORMATION_TOL:.1f}x "
                f"sum(r_cov); shortest: {examples}).{gfnff_note} Pre-relaxing the input with a "
                "bond-table force field (e.g. RDKit MMFF94) is recommended before searching."
            )
    logger.info(f"Determined initial structure with {len(candidates[0])} atoms")

    # Charge + spin. psi4 reads them from its constructor (via config); xtb reads
    # them off the Atoms (sum of initial charges / magnetic moments), so stamp every
    # candidate too -- they propagate through atoms.copy() into every evaluation.
    if config.charge is None:
        config.charge = Chem.GetFormalCharge(mol)
    if config.multiplicity is None:
        config.multiplicity = default_multiplicity(candidates[0], config.charge)
    for cand in candidates:
        apply_charge_spin(cand, config.charge, config.multiplicity)

    # Refuse a method that cannot represent this molecule (elements, charge, spin,
    # solvent) now, for BOTH roles: the optimizer calculator is otherwise only
    # built after the initial-design work, so its refusal would come late.
    for method in dict.fromkeys((config.energy_method, config.optimizer_method)):
        check_capabilities(
            method,
            mol=mol,
            charge=config.charge,
            multiplicity=config.multiplicity,
            solvent=config.solvent,
        )

    # The energy calculator scores the start-structure candidates (single points
    # only); the optimizer calculator is built just before the search.
    calc = CalculatorFactory.from_config(config, for_optimizer=False, mol=mol)
    init_atoms, _ = select_initial_structure(candidates, calc)

    # Drop trivial H-only C3 tops when relaxing (unless --no-drop-h-rotors).
    dihedrals = detect_dihedrals(mol, drop_h_c3=config.drop_h_c3 and config.relax)
    logger.info(f"Detected {len(dihedrals)} active dihedral angles")

    initial_conformers = None
    if config.conformer_file is not None:
        initial_conformers = load_initial_conformers(
            config.conformer_file, config.max_conformers, config.max_conformer_rule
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
        for conf in initial_conformers:
            apply_charge_spin(conf, config.charge, config.multiplicity)

    prior_module = _build_prior_module(config, mol, dihedrals)

    # Torsion-library SMARTS categories tie chemically equivalent rotors for the
    # category-tied move. They are independent of the fitted priors, so the move is
    # available with PiBO steering off.
    from bouquet.torsion_types import assign_categories

    category_assignments = assign_categories(mol, [d.chain for d in dihedrals])
    logger.info(
        f"Assigned torlib categories to {len(category_assignments)} of {len(dihedrals)} dihedrals"
    )

    # Initial design: ETKDG + MMFF94 distinct clusters (default) or prior peaks;
    # conformers take precedence.
    init_steps = config.resolve_init_steps(len(dihedrals))
    initial_dihedrals = None
    if dihedrals and initial_conformers is None:
        initial_dihedrals, init_steps = _plan_initial_design(
            config, mol, init_atoms, dihedrals, prior_module, init_steps
        )

    if initial_conformers is not None:
        initial_count = len(initial_conformers)
    elif initial_dihedrals is not None:
        initial_count = len(initial_dihedrals)
    else:
        initial_count = init_steps
    num_steps = config.compute_auto_steps(len(dihedrals), initial_count)

    relax_calc = CalculatorFactory.from_config(config, for_optimizer=True, mol=mol)

    # The search turns rotatable bonds only, so every evaluated point inherits the
    # start structure's ring geometry: other ring puckers can only come from full
    # structures. Feed all the scored ETKDG embeddings (not just the chosen start)
    # plus any --conformer-file set to the --ensemble harvest.
    ensemble_seed_geometries = list(candidates)
    if initial_conformers is not None:
        ensemble_seed_geometries += initial_conformers

    return PreparedRun(
        init_atoms=init_atoms,
        mol=mol,
        dihedrals=dihedrals,
        calc=calc,
        relax_calc=relax_calc,
        init_steps=init_steps,
        num_steps=num_steps,
        initial_conformers=initial_conformers,
        initial_dihedrals=initial_dihedrals,
        prior_module=prior_module,
        category_assignments=category_assignments,
        ensemble_seed_geometries=ensemble_seed_geometries,
    )


def _plan_initial_design(
    config: Configuration,
    mol: Chem.Mol,
    init_atoms: Atoms,
    dihedrals: list[DihedralInfo],
    prior_module: DihedralPriorModule | None,
    init_steps: int,
) -> tuple[np.ndarray | None, int]:
    """Initial torsion guesses for ``--init-method`` etkdg or peaks.

    Returns ``(initial_dihedrals, init_steps)``: ``initial_dihedrals`` is None for
    ``random`` (Gaussian draws around the start) or when ETKDG finds no distinct
    clash-free cluster, in which case ``init_steps`` may be capped under ``--auto``.
    """
    from bouquet.solver import plan_initial_points
    from bouquet.structure import plan_etkdg_initial_points
    from bouquet.topology import dihedral_angles

    initial_dihedrals = None
    # Under --auto, cap the number of seeded points so the initial design can't
    # consume the whole budget and leave zero BO refinement (worst on small
    # molecules, where a peak grid can be >= the auto total).
    auto_init_cap = (
        max(1, auto_total_budget(len(dihedrals)) - DEFAULT_MIN_AUTO_BO_STEPS)
        if config.auto_steps
        else None
    )
    if config.init_method == "etkdg":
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
    elif config.init_method == "peaks":
        from bouquet.priors import create_prior_module

        planning_module = prior_module
        if planning_module is None:
            planning_module = create_prior_module(mol=mol, dihedrals=[d.chain for d in dihedrals])
        # The grid is best-first, so the --auto cap keeps the most probable mode
        # combinations.
        initial_dihedrals = plan_initial_points(
            planning_module,
            len(dihedrals),
            dihedral_angles(init_atoms, dihedrals),
            init_steps,
            config.init_grid_budget,
            config.seed,
            max_points=auto_init_cap,
            symmetry_orders=[d.symmetry_order for d in dihedrals],
        )
        logger.info(
            f"Planned {len(initial_dihedrals)} prior-peak initial guesses "
            f"(grid budget {config.init_grid_budget}"
            + (
                f", capped at {auto_init_cap} to keep >= {DEFAULT_MIN_AUTO_BO_STEPS} BO steps"
                if auto_init_cap is not None
                else ""
            )
            + ")"
        )
    return initial_dihedrals, init_steps


def _build_prior_module(
    config: Configuration, mol: Chem.Mol, dihedrals: list[DihedralInfo]
) -> DihedralPriorModule | None:
    """The PiBO prior for ``--priors`` / ``--bivariate-priors`` (None when neither
    is given or there are no dihedrals)."""
    if not dihedrals or (config.priors_file is None and config.bivariate_priors_file is None):
        return None
    from bouquet.priors import create_prior_module

    # <= 0 disables the cap (use the raw fitted concentrations).
    max_conc = config.prior_max_concentration if config.prior_max_concentration > 0 else None
    prior_module = create_prior_module(
        mol=mol,
        dihedrals=[d.chain for d in dihedrals],
        univariate_file=config.priors_file,
        bivariate_file=config.bivariate_priors_file,
        max_concentration=max_conc,
        background_weight=config.prior_background_weight,
    )
    sources = [str(f) for f in (config.priors_file, config.bivariate_priors_file) if f is not None]
    logger.info(f"Created prior module from {', '.join(sources)}")
    logger.info(prior_module.describe())
    return prior_module


def run(config: Configuration) -> RunResult:
    """Prepare and run a search, writing its outputs to ``config.out_dir``.

    ``config.out_dir`` must be set; it is created if missing. Writes ``initial.xyz``,
    ``final.xyz`` and, under ``config.ensemble``, the ensemble files, alongside the
    search's own outputs.
    """
    from bouquet.io import save_ensemble, save_structure
    from bouquet.solver import run_optimization

    out_dir = config.out_dir
    if out_dir is None:  # checked before the (expensive) preparation
        raise ValueError("pipeline.run needs config.out_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared = prepare(config)
    save_structure(out_dir, prepared.init_atoms, "initial.xyz")

    result = run_optimization(
        prepared.init_atoms,
        prepared.dihedrals,
        prepared.num_steps,
        prepared.calc,
        prepared.relax_calc,
        prepared.init_steps,
        out_dir,
        relax=config.relax,
        seed=config.seed,
        initial_conformers=prepared.initial_conformers,
        initial_dihedrals=prepared.initial_dihedrals,
        prior_module=prepared.prior_module,
        category_assignments=prepared.category_assignments,
        return_ensemble=config.ensemble,
        ensemble_seed_geometries=prepared.ensemble_seed_geometries,
        mol=prepared.mol,
        opts=config.run,
    )
    if config.ensemble:
        final_atoms, ensemble = result
        save_ensemble(out_dir, ensemble)
        logger.info(f"Wrote {len(ensemble)}-conformer ensemble to {out_dir}")
    else:
        final_atoms, ensemble = result, None

    save_structure(out_dir, final_atoms, "final.xyz")
    logger.info(f"Done. Files are stored in {str(out_dir)}")
    return RunResult(final_atoms, ensemble)
