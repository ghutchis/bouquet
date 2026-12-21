"""Building and reading molecular structures.

File readers, RDKit <-> ASE conversion, charge/spin stamping, the ETKDG + MMFF
conformer pool, and the initial structure / initial-point planning built on it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms
from ase.io import read
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds, rdMolTransforms

from bouquet.assess import reset_calculators
from bouquet.config import (
    DEFAULT_ETKDG_CLUSTER_DEG,
    DEFAULT_ETKDG_FALLBACK_CLUSTER_DEG,
    DEFAULT_RING_DEDUP_RMSD,
    DEFAULT_RING_EMBED_POOL,
    etkdg_seed_pool_size,
)
from bouquet.geometry import distinct_torsions, greedy_distinct, kabsch_rmsd
from bouquet.topology import (
    DihedralInfo,
    count_flexible_ring_atoms,
    detect_dihedrals,
    dihedral_angles,
    dihedral_periods,
    heavy_atom_indices,
    mol_bond_set,
)

if TYPE_CHECKING:
    from ase.calculators.calculator import Calculator

logger = logging.getLogger(__name__)


def mol_to_ase_atoms(mol: Chem.Mol, conf_id: int = -1) -> Atoms:
    """Convert an RDKit Mol to an ASE Atoms object.

    Args:
        mol: RDKit molecule with at least one conformer
        conf_id: Conformer ID to use (-1 for first/default conformer)

    Returns:
        ASE Atoms object with positions and charges set
    """
    conf = mol.GetConformer(conf_id)
    positions = conf.GetPositions()
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    formal_charges = [atom.GetFormalCharge() for atom in mol.GetAtoms()]

    atoms = Atoms(symbols=symbols, positions=positions)
    atoms.set_initial_charges(formal_charges)

    # Store total molecular charge
    atoms.info["charge"] = Chem.GetFormalCharge(mol)

    return atoms


def apply_charge_spin(atoms: Atoms, charge: int, multiplicity: int) -> None:
    """Stamp total charge and spin on an Atoms object, in place.

    xtb's ASE calculator reads charge and the number of unpaired electrons from the
    atoms (``get_initial_charges().sum()`` and ``get_initial_magnetic_moments().sum()``),
    so charge/spin must live on the Atoms (psi4 instead takes them via its
    constructor). These arrays are preserved across ``Atoms.copy()`` and relaxation,
    so stamping the starting structure carries them into every evaluation.

    ``charge`` is applied as the sum of per-atom initial charges (lumped onto the
    first atom; only the sum matters to xtb), preserving any existing per-atom
    formal charges only when they already match. ``multiplicity`` (2S+1) maps to
    ``uhf = multiplicity - 1`` unpaired electrons, lumped likewise.
    """
    n = len(atoms)
    if n == 0:
        return
    # Charge: keep the per-atom formal charges from mol_to_ase_atoms when they sum
    # to the requested total; otherwise set a sum-correct array (lumped on atom 0).
    if abs(float(atoms.get_initial_charges().sum()) - float(charge)) > 1e-6:
        q = [0.0] * n
        q[0] = float(charge)
        atoms.set_initial_charges(q)
    atoms.info["charge"] = int(charge)
    # Spin: uhf = multiplicity - 1 unpaired electrons (0 for a singlet -> no-op).
    mag = [0.0] * n
    mag[0] = float(multiplicity - 1)
    atoms.set_initial_magnetic_moments(mag)


def default_multiplicity(atoms: Atoms, charge: int = 0) -> int:
    """Lowest-spin multiplicity consistent with the electron count.

    The total electron count is ``sum(atomic numbers) - charge``. An odd electron
    count cannot pair into a closed shell, so it defaults to a doublet (2);
    an even count defaults to a singlet (1). This is only a sensible default for
    the common case -- genuinely high-spin even-electron species (e.g. O2 triplet)
    must be requested explicitly via ``--spin``.
    """
    electrons = int(atoms.get_atomic_numbers().sum()) - int(charge)
    return 2 if electrons % 2 else 1


def get_initial_structure(smiles: str, seed: int = 42) -> tuple[Atoms, Chem.Mol]:
    """Generate an initial guess for a molecular structure from SMILES.

    Args:
        smiles: SMILES string
        seed: ETKDG random seed for the embedding. Pass the run seed so different
            runs start from different 3D embeddings -- this is the ONLY source of
            ring-pucker / non-rotatable-DOF diversity across seeds, since the BO
            loop and its initial guesses perturb rotatable dihedrals only. Default
            42 (reproducible single embedding).

    Returns:
        Tuple of (ASE Atoms object, RDKit Mol object)
    """
    # A single embedding is just the multi-embedding path with the cap pinned to
    # one (see get_initial_candidates), so delegate to keep one embed/optimize
    # implementation.
    candidates, mol = get_initial_candidates(smiles, seed=seed, max_confs=1)
    return candidates[0], mol


def num_initial_embeddings(mol: Chem.Mol, cap: int) -> int:
    """Number of ETKDG embeddings to try for the initial structure.

    Scales with ring flexibility -- one embedding per flexible ring atom plus a
    baseline embedding -- and is clamped to ``[1, cap]``. A ``cap`` <= 1 forces
    the single embedding used historically.

    Args:
        mol: RDKit molecule to inspect for ring flexibility.
        cap: Upper bound on the embedding count.

    Returns:
        Embedding count in ``[1, cap]``.
    """
    if cap <= 1:
        return 1
    return max(1, min(cap, 1 + count_flexible_ring_atoms(mol)))


def _etkdg_params(seed: int, random_coords: bool = False):
    """ETKDGv3 parameters; the random-coordinate variant is the embedding fallback."""
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1  # deterministic, Slurm-safe
    if random_coords:
        params.useRandomCoords = True
    else:
        params.useSmallRingTorsions = True
        params.useMacrocycleTorsions = True
    return params


def _embed_mmff_pool(
    mol: Chem.Mol,
    num_confs: int,
    seed: int,
) -> tuple[list[int], list[float]]:
    """Embed ``num_confs`` ETKDGv3 conformers into ``mol`` in-place, optimize
    with MMFF94 (UFF fallback), and stamp each conformer's ``ff_energy`` prop."""
    mol.RemoveAllConformers()
    conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=_etkdg_params(seed)))
    if not conf_ids:
        logger.warning("ETKDG embedding failed, trying with random coordinates")
        conf_ids = list(
            AllChem.EmbedMultipleConfs(
                mol,
                numConfs=num_confs,
                params=_etkdg_params(seed, random_coords=True),
            )
        )
    if not conf_ids:
        return [], []

    results = ff_optimize_confs(mol, max_iters=200)
    energies = [float(e) for _, e in results]
    for cid, energy in zip(conf_ids, energies):
        mol.GetConformer(cid).SetDoubleProp("ff_energy", energy)
    return conf_ids, energies


def _dedup_mmff_conformers(
    mol: Chem.Mol,
    conf_ids: list[int],
    energies: list[float],
    max_keep: int,
    rmsd_thr: float = DEFAULT_RING_DEDUP_RMSD,
) -> list[int]:
    """Select up to ``max_keep`` geometrically distinct low-MMFF conformer IDs.

    Sorts conformers by ascending force-field energy and greedily keeps each
    candidate whose heavy-atom Kabsch RMSD to every already-kept conformer is
    at least ``rmsd_thr`` Angstroms.
    """
    if not conf_ids or max_keep <= 0:
        return []
    order = [cid for _, cid in sorted(zip(energies, conf_ids), key=lambda t: t[0])]
    heavy_idx = heavy_atom_indices(mol)
    heavy_pos = [
        np.asarray(mol.GetConformer(cid).GetPositions(), dtype=float)[heavy_idx] for cid in order
    ]
    keep = greedy_distinct(heavy_pos, rmsd_thr, kabsch_rmsd, max_keep=max_keep)
    return [order[i] for i in keep]


def get_initial_candidates(
    smiles: str,
    seed: int = 42,
    max_confs: int = 32,
    *,
    pool_size: int | None = None,
) -> tuple[list[Atoms], Chem.Mol]:
    """Generate ETKDG conformers as initial-structure candidates.

    The number of candidates returned for energy-calculator scoring scales with
    ring flexibility (see :func:`num_initial_embeddings`), capped at
    ``max_confs``. Every conformer is MMFF94-optimized (UFF fallback) with its
    force-field energy stored on the RDKit conformer as ``"ff_energy"``.

    When ``pool_size`` is provided (and exceeds ``n_score``), a larger cheap
    RDKit ETKDGv3 + MMFF94 pool of ``max(n_score, pool_size)`` conformers is
    embedded into ``mol`` and RMSD-deduplicated down to up to ``n_score``
    distinct low-MMFF candidates for scoring -- giving much broader ring-pucker
    coverage at zero extra QM cost, while leaving the full pool on ``mol`` for
    :func:`plan_etkdg_initial_points` to reuse without re-embedding.

    Args:
        smiles: SMILES string.
        seed: ETKDG random seed (the run seed, so different seeds explore
            different embeddings).
        max_confs: Upper bound on the number of candidates returned for scoring.
        pool_size: Optional larger RDKit ETKDGv3 + MMFF94 pool size to embed
            before RMSD-deduplicating down to ``<= n_score`` candidates.
            ``None`` (default) embeds exactly ``num_initial_embeddings``
            conformers without deduplication (historical behavior).

    Returns:
        Tuple of (list of ASE Atoms candidates to score) and the RDKit Mol
        carrying all embedded conformers.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles}")
    mol = Chem.AddHs(mol)

    n_score = num_initial_embeddings(mol, max_confs)
    n_embed = max(n_score, int(pool_size)) if pool_size is not None else n_score

    conf_ids, energies = _embed_mmff_pool(mol, n_embed, seed=seed)
    if not conf_ids:
        raise ValueError(f"Could not generate 3D coordinates for: {smiles}")

    # Only a pool larger than n_score needs trimming (without pool_size,
    # n_embed == n_score and every embedded conformer is a candidate).
    if len(conf_ids) > n_score:
        selected_ids = _dedup_mmff_conformers(mol, conf_ids, energies, max_keep=n_score)
        logger.info(
            f"Initial conformer pool: embedded {len(conf_ids)} ETKDG+MMFF conformers, "
            f"selected {len(selected_ids)} distinct low-MMFF candidate(s) for scoring."
        )
    else:
        selected_ids = conf_ids

    candidates = [mol_to_ase_atoms(mol, conf_id=cid) for cid in selected_ids]
    return candidates, mol


def initial_pool_size(
    smiles: str,
    *,
    candidate_cap: int,
    init_method: str,
    drop_h_c3: bool,
) -> int | None:
    """``pool_size`` for :func:`get_initial_candidates`, or None for no extra pool.

    One embedded pool serves two consumers, so it is sized for the larger need:

    * flexible-ring initial-structure selection (``candidate_cap > 1``) wants
      ``DEFAULT_RING_EMBED_POOL`` conformers to dedup down from;
    * ``--init-method etkdg`` wants ``etkdg_seed_pool_size(d)``. This must match the
      ``n_pool`` that :func:`plan_etkdg_initial_points` computes from the run's
      dihedrals, or it re-embeds instead of reusing the pool (it logs which).

    Args:
        smiles: SMILES string of the molecule.
        candidate_cap: Max initial-structure candidates (1 = single embedding).
        init_method: The run's ``--init-method``.
        drop_h_c3: Same flag passed to :func:`detect_dihedrals` for the run.

    Returns:
        The pool size, or None when neither consumer needs more than the
        default embedding count (or the SMILES does not parse).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    target = 0
    if candidate_cap > 1 and count_flexible_ring_atoms(mol) > 0:
        target = DEFAULT_RING_EMBED_POOL
    if init_method == "etkdg":
        n_active = len(detect_dihedrals(mol, drop_h_c3=drop_h_c3))
        if n_active > 0:
            target = max(target, etkdg_seed_pool_size(n_active))
    return target or None


def select_initial_structure(candidates: list[Atoms], calc: Calculator) -> tuple[Atoms, float]:
    """Pick the lowest single-point-energy structure from a candidate list.

    Used to choose the starting geometry among the ETKDG embeddings from
    :func:`get_initial_candidates`. A single candidate is returned unscored.
    Scoring is a single-point energy (no relaxation), so it stays cheap relative
    to the BO loop. Candidates whose energy evaluation raises are skipped.

    Args:
        candidates: Candidate structures (at least one), e.g. from
            get_initial_candidates; charge/spin should already be stamped.
        calc: Energy calculator used for the single-point scoring.

    Returns:
        Tuple of (chosen Atoms, its energy in eV). When only one candidate is
        supplied its energy is ``nan`` (it is not evaluated).
    """
    if len(candidates) == 1:
        return candidates[0], float("nan")

    best_atoms, best_energy = None, float("inf")
    last_error: Exception | None = None
    for i, cand in enumerate(candidates):
        try:
            energy = calc.get_potential_energy(cand)
        except Exception as e:
            logger.warning(f"Energy evaluation failed for candidate {i}: {e}")
            # The failed SCF must not seed the next candidate's, or the search's.
            reset_calculators(calc)
            last_error = e
            continue
        logger.info(f"Initial candidate {i}: {energy:.6f} eV")
        if energy < best_energy:
            best_atoms, best_energy = cand, energy

    if best_atoms is None:
        raise RuntimeError(
            f"Energy evaluation failed for all {len(candidates)} initial candidates"
        ) from last_error

    logger.info(
        f"Selected lowest-energy initial structure from {len(candidates)} "
        f"ETKDG embeddings ({best_energy:.6f} eV)"
    )
    return best_atoms, best_energy


# Formats whose bond table is read from the file. For .xyz the bonds are perceived
# from the coordinates (rdDetermineBonds), and RDKit's PDB reader adds proximity
# bonds even when CONECT records are present, so in those formats an atomic overlap
# is baked into the bond table rather than detectable against it.
FILE_BOND_TABLE_FORMATS = frozenset({".mol", ".sdf", ".mdl", ".mol2"})

# RDKit reader per extension, and whether to retry sanitizing after a failed
# sanitized read (MOL/SDF only; MOL2/PDB keep the unsanitized molecule).
_MOL_READERS = {
    ".mol": (Chem.MolFromMolFile, True),
    ".sdf": (Chem.MolFromMolFile, True),
    ".mdl": (Chem.MolFromMolFile, True),
    ".mol2": (Chem.MolFromMol2File, False),
    ".pdb": (Chem.MolFromPDBFile, False),
}


def _read_with_sanitize_fallback(reader, filepath: Path, resanitize: bool) -> Chem.Mol | None:
    """Read with sanitization, falling back to an unsanitized read if that fails."""
    mol = reader(str(filepath), removeHs=False, sanitize=True)
    if mol is not None:
        return mol
    mol = reader(str(filepath), removeHs=False, sanitize=False)
    if mol is not None and resanitize:
        try:
            Chem.SanitizeMol(mol)
        except Exception as e:
            logger.warning(f"Sanitization failed: {e}")
    return mol


def stamp_neutral(conformers: list[Atoms]) -> None:
    """Mark conformers read without charge information (XYZ, ring seeds) as neutral."""
    for atoms in conformers:
        atoms.info["charge"] = 0
        atoms.set_initial_charges([0] * len(atoms))


def _shortest_contact_hint(mol: Chem.Mol) -> str:
    """Name the shortest interatomic contact relative to its summed covalent radii:
    bonds perceived from coordinates fail most often on an unrelaxed input whose
    atoms overlap (real bonds sit near 1x; a severe overlap far below it)."""
    from ase.data import covalent_radii

    pos = mol.GetConformer().GetPositions()
    z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    if len(z) < 2:
        return ""
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    ratio = dist / (covalent_radii[z][:, None] + covalent_radii[z][None, :])
    np.fill_diagonal(ratio, np.inf)
    i, j = np.unravel_index(np.argmin(ratio), ratio.shape)
    sym = [a.GetSymbol() for a in mol.GetAtoms()]
    return (
        f"Shortest contact: {sym[i]}{i}-{sym[j]}{j} at {dist[i, j]:.2f} A "
        f"({ratio[i, j]:.2f}x the summed covalent radii). If atoms overlap, "
        "pre-relax the input with a force field (e.g. RDKit MMFF94) first."
    )


# A bond shorter than this fraction of the summed covalent radii is not a single bond. In
# force-field geometries of 39 small molecules, the shortest bond of each one with a
# multiple bond is at 0.79-0.91; single bonds are at 0.93 (P-OH), 0.94 (S-N) and above
# 0.97. Si-O and B-O single bonds can be this short too, hence the element list.
_MULTIPLE_BOND_RATIO = 0.92
_MULTIPLE_BOND_ELEMENTS = frozenset({6, 7, 8, 15, 16})


def _add_missing_hydrogens(mol: Chem.Mol, filepath: Path) -> Chem.Mol:
    """Add the hydrogens a structure file leaves out: all of them, or the C-H ones that
    docking output drops. Without them the search would run on a different species.

    MOL and SDF files give the bond orders and charges that fix how many belong (for XYZ
    they were perceived from the geometry). PDB and mol2 files do not, and there an open
    valence can also be the unmarked double bond or charge of a complete molecule. So
    hydrogens are never added to a mol2 file, or to a PDB file that has some: it is
    refused if its C-H hydrogens are clearly gone, and used as it is, with a warning, if
    only some carbon valence is open. A PDB file without any is completed unless a bond
    length shows that its double bonds are not marked (RDKit knows those of the standard
    residues, so peptides are fine).
    """
    has_hydrogens = any(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms())
    ext = filepath.suffix.lower()
    if ext == ".mol2" or (ext == ".pdb" and has_hydrogens):
        _check_carbon_valences(mol, filepath)
        return mol

    mol.UpdatePropertyCache(strict=False)  # an unsanitized read has no valences yet
    n_missing = sum(atom.GetTotalNumHs() for atom in mol.GetAtoms())
    if n_missing == 0:
        return mol
    if ext == ".pdb" and _has_unmarked_multiple_bond(mol):
        raise ValueError(
            f"{filepath} has no hydrogens and does not mark its double bonds, so the missing "
            "hydrogens cannot be counted. Add all hydrogens, or use an SDF/MOL file."
        )
    # A file with no hydrogens leaves them out by convention; one with some may be damaged.
    level = logging.WARNING if has_hydrogens else logging.INFO
    logger.log(level, f"Adding {n_missing} hydrogen(s) missing from {filepath}")
    return Chem.AddHs(mol, addCoords=True)


def _has_unmarked_multiple_bond(mol: Chem.Mol) -> bool:
    """Whether a bond marked single is as short as a double or aromatic one.

    Only bonds with an open valence count, and only between atoms without a marked
    multiple bond, which would shorten their single bonds too (amides, acids).
    """
    from ase.data import covalent_radii

    pos = mol.GetConformer().GetPositions()

    def saturated(atom: Chem.Atom) -> bool:
        return all(bond.GetBondType() == Chem.BondType.SINGLE for bond in atom.GetBonds())

    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        za, zb = a.GetAtomicNum(), b.GetAtomicNum()
        if not {za, zb} <= _MULTIPLE_BOND_ELEMENTS or not (saturated(a) and saturated(b)):
            continue
        if a.GetTotalNumHs() + b.GetTotalNumHs() == 0:
            continue
        length = np.linalg.norm(pos[a.GetIdx()] - pos[b.GetIdx()])
        if length < _MULTIPLE_BOND_RATIO * (covalent_radii[za] + covalent_radii[zb]):
            return True
    return False


def _check_carbon_valences(mol: Chem.Mol, filepath: Path) -> None:
    """Refuse a structure without its C-H hydrogens; warn if a carbon valence is open."""
    # RDKit's mol2 reader turns open valences into radicals. Undo that, on a copy.
    mol = Chem.Mol(mol)
    carbons = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6]
    for atom in carbons:
        atom.SetNoImplicit(False)
        atom.SetNumRadicalElectrons(0)
    mol.UpdatePropertyCache(strict=False)
    open_carbons = [atom for atom in carbons if atom.GetTotalNumHs() > 0]
    if not open_carbons:
        return

    advice = "Add all hydrogens, or use an SDF/MOL file."
    any_ch = any(n.GetAtomicNum() == 1 for atom in carbons for n in atom.GetNeighbors())
    # With three neighbors, the open valence may be just an unmarked C=O or C=C.
    if not any_ch and any(atom.GetDegree() < 3 for atom in open_carbons):
        raise ValueError(f"{filepath} appears to lack the hydrogens on its carbons. {advice}")
    logger.warning(
        f"{filepath}: {len(open_carbons)} carbon(s) with an open valence. Either hydrogens are "
        f"missing or double bonds are not marked; the structure is used as it is. {advice}"
    )


def get_initial_structure_from_file(filename: str) -> tuple[Atoms, Chem.Mol]:
    """Generate an initial molecular structure from a file.

    Supported formats: .xyz, .mol, .sdf, .mol2, .pdb

    Args:
        filename: Path to a file containing the structure

    Returns:
        Tuple of (ASE Atoms object, RDKit Mol object)
    """
    filepath = Path(filename)

    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    ext = filepath.suffix.lower()

    if ext == ".xyz":
        # XYZ files don't have bond info - need to determine bonds
        mol = Chem.MolFromXYZFile(str(filepath))
        if mol is None:
            raise ValueError(f"Could not read XYZ file: {filepath}")
        # Determine connectivity from geometry
        try:
            rdDetermineBonds.DetermineBonds(mol)
        except Exception as e:
            raise ValueError(
                f"Could not determine bonds for {filepath}: {str(e).rstrip('.')}. "
                f"{_shortest_contact_hint(mol)}"
            ) from e

    elif ext in _MOL_READERS:
        reader, resanitize = _MOL_READERS[ext]
        mol = _read_with_sanitize_fallback(reader, filepath, resanitize)

    else:
        supported = ", ".join([".xyz", *_MOL_READERS])
        raise ValueError(f"Unsupported file format: {ext}. Supported formats: {supported}")

    if mol is None:
        raise ValueError(f"Could not read molecule from file: {filepath}")

    mol = _add_missing_hydrogens(mol, filepath)

    # Ensure we have 3D coordinates
    if mol.GetNumConformers() == 0:
        logger.info("No conformer found in file, generating 3D coordinates")
        embed_result = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        if embed_result == -1:
            # Fallback: ETKDG from random starting coordinates (seed -1 = unseeded,
            # matching the primary embed above).
            AllChem.EmbedMolecule(mol, _etkdg_params(-1, random_coords=True))
        if mol.GetNumConformers() == 0:
            raise ValueError(f"Could not generate 3D coordinates for molecule from: {filepath}")
        # MMFF clean-up, falling back to UFF for atoms MMFF cannot type. Non-fatal:
        # the search relaxes the structure anyway.
        try:
            ff_optimize_confs(mol, max_iters=200)
        except Exception as exc:
            logger.warning(f"Force-field clean-up of the embedded structure failed: {exc}")

    atoms = mol_to_ase_atoms(mol)
    return atoms, mol


def get_conformers_from_file(filename: str, max_conformers: int = 0) -> list[Atoms]:
    """Read multiple conformers from a file.

    Args:
        filename: Path to a file containing multiple structures
                  (e.g., multi-frame XYZ or multi-molecule SDF)
        max_conformers: Cap on how many conformers to return (0 = all); the
                  formats have no ranking, so this truncates. Ring-seed ``.json``
                  files are read by :func:`bouquet.pipeline.load_initial_conformers`.

    Returns:
        List of Atoms objects, one for each conformer
    """
    filepath = Path(filename)

    if not filepath.exists():
        raise FileNotFoundError(f"Conformer file not found: {filepath}")

    ext = filepath.suffix.lower()
    conformers = []

    if ext == ".xyz":
        # Use ASE's read function for multi-frame XYZ
        conformers = read(str(filepath), index=":", format="xyz")
        # XYZ files don't contain charge info, default to neutral
        stamp_neutral(conformers)

    elif ext == ".sdf":
        # SDF files can contain multiple molecules/conformers
        suppl = Chem.SDMolSupplier(str(filepath), removeHs=False, sanitize=True)
        for mol in suppl:
            if mol is not None:
                # Handle case where mol has no conformer
                if mol.GetNumConformers() == 0:
                    logger.warning("Molecule in SDF has no conformer, skipping")
                    continue
                conformers.append(mol_to_ase_atoms(mol))

    elif ext in _MOL_READERS:  # .sdf is handled above
        # in principle, these could contain multiple conformers
        # For now, just read the first molecule
        atoms, _ = get_initial_structure_from_file(filename)
        conformers = [atoms]

    elif ext == ".json":
        raise ValueError(
            f"{filepath} is a ring-seed file; read it with bouquet.rings.seeds.read_seeds "
            "(bouquet.pipeline.load_initial_conformers applies --max-conformers)"
        )

    else:
        raise ValueError(f"Unsupported file format for conformers: {ext}")

    # These formats have no ranking to select on, so a cap is a plain truncation.
    if max_conformers and len(conformers) > max_conformers:
        logger.info(
            "Truncating %d conformers from %s to %d", len(conformers), filepath, max_conformers
        )
        conformers = conformers[:max_conformers]

    if len(conformers) == 0:
        raise ValueError(f"No conformers found in file: {filepath}")

    return conformers


def _connectivity_graph(atomic_numbers, bonds) -> Chem.Mol:
    """Element + bond-topology-only molecule (no bond orders, charges or implicit H)."""
    rw = Chem.RWMol()
    for z in atomic_numbers:
        atom = Chem.Atom(int(z))
        atom.SetNoImplicit(True)
        rw.AddAtom(atom)
    for i, j in bonds:
        rw.AddBond(int(i), int(j), Chem.BondType.SINGLE)
    graph = rw.GetMol()
    graph.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(graph)
    return graph


def _perceived_bonds(atoms: Atoms) -> set[tuple[int, int]] | None:
    """Bond graph perceived from a geometry (RDKit connectivity), or None on failure."""
    xyz = f"{len(atoms)}\n\n" + "\n".join(
        f"{s} {x:.8f} {y:.8f} {w:.8f}"
        for s, (x, y, w) in zip(atoms.get_chemical_symbols(), atoms.get_positions())
    )
    perceived = Chem.MolFromXYZBlock(xyz)
    try:
        rdDetermineBonds.DetermineConnectivity(perceived)
    except Exception:
        return None
    return mol_bond_set(perceived)


def align_conformers_to_mol(
    conformers: list[Atoms], mol: Chem.Mol, reference_atoms: Atoms | None = None
) -> list[Atoms]:
    """Map each conformer's atoms onto ``mol``'s atom order, dropping unmappable ones.

    Bouquet's torsions index atoms in ``mol``'s order, so a conformer whose atoms are
    ordered differently (e.g. a ring-seed file written from a different SMILES
    spelling) would silently put every torsion on the wrong atoms. Each conformer's
    connectivity is perceived from its geometry and compared to ``mol``'s bond graph:
    an already aligned conformer (same elements, same bonds, same order) is returned
    unchanged; otherwise its atoms are reordered by a graph isomorphism onto ``mol``.
    A conformer with no such correspondence is rejected with a warning.

    ``reference_atoms`` (the start geometry, in ``mol``'s atom order) supplies the
    reference graph when given, so both sides are perceived the same way: geometric
    perception can disagree with the SMILES graph (e.g. the ~1.85 A bridgehead
    contact of a bicyclo[1.1.1]pentane reads as a bond), which would otherwise reject
    correctly aligned conformers.

    Raises:
        ValueError: if no conformer can be mapped onto ``mol``.
    """
    ref_z = [a.GetAtomicNum() for a in mol.GetAtoms()]
    ref_bonds = _perceived_bonds(reference_atoms) if reference_atoms is not None else None
    if ref_bonds is None:
        ref_bonds = mol_bond_set(mol)
    ref_graph = None
    aligned = []
    for i, conf in enumerate(conformers):
        z = [int(v) for v in conf.get_atomic_numbers()]
        if len(z) != len(ref_z):
            raise ValueError(f"Conformer {i} has {len(z)} atoms, expected {len(ref_z)}")
        bonds = _perceived_bonds(conf)
        if bonds is None:
            logger.warning(f"Conformer {i}: connectivity perception failed; rejected")
            continue
        if z == ref_z and bonds == ref_bonds:
            aligned.append(conf)
            continue
        match = ()
        if len(bonds) == len(ref_bonds):
            if ref_graph is None:
                ref_graph = _connectivity_graph(ref_z, ref_bonds)
            # Same atom and bond counts, so a full-graph substructure match is an
            # isomorphism: match[k] is the conformer atom playing mol's atom k.
            match = _connectivity_graph(z, bonds).GetSubstructMatch(ref_graph)
        if not match:
            logger.warning(
                f"Conformer {i}: atoms do not correspond to the start molecule "
                f"(different elements or connectivity); rejected"
            )
            continue
        logger.info(f"Conformer {i}: reordered atoms to match the start molecule")
        aligned.append(conf[list(match)])
    if not aligned:
        raise ValueError("No conformer could be mapped onto the start molecule's atoms")
    return aligned


def ff_optimize_confs(mol: Chem.Mol, max_iters: int) -> list[tuple[int, float]]:
    """MMFF94-optimize every conformer of ``mol`` in place, falling back to UFF.

    UFF is used when MMFF raises (e.g. unparameterized atoms) or reports a setup
    failure (``-1``) for any conformer. Returns RDKit's per-conformer
    ``(status, energy)`` list from whichever force field ran last.

    Only the coordinates of ``mol`` change. MMFF atom typing rewrites the
    molecule's aromatic flags to MMFF's own aromaticity model (29% of ZINC
    molecules lose aromatic atoms, e.g. pyridones and fused heteroaromatics),
    and ``mol`` is the molecule every later SMARTS match runs on -- dihedral
    priors and category moves included. So the force field runs on a copy and
    only the optimized positions are written back.
    """
    work = Chem.Mol(mol)
    try:
        res = AllChem.MMFFOptimizeMoleculeConfs(work, numThreads=1, maxIters=max_iters)
        if not any(rc == -1 for rc, _ in res):
            _copy_positions(work, mol)
            return res
    except Exception:
        pass
    work = Chem.Mol(mol)
    res = AllChem.UFFOptimizeMoleculeConfs(work, numThreads=1, maxIters=max_iters)
    _copy_positions(work, mol)
    return res


def _copy_positions(src: Chem.Mol, dst: Chem.Mol) -> None:
    """Copy every conformer's coordinates from ``src`` onto ``dst`` (same atoms, same IDs)."""
    for conf in src.GetConformers():
        dst.GetConformer(conf.GetId()).SetPositions(conf.GetPositions())


def plan_etkdg_initial_points(
    mol: Chem.Mol,
    start_atoms: Atoms,
    dihedrals: list[DihedralInfo],
    max_points: int,
    seed: int = 42,
    pool_size: int | None = None,
    feasible=None,
) -> np.ndarray:
    """Generate distinct low-energy initial dihedral seeds via ETKDGv3 + MMFF94.

    Reuses the MMFF-optimized conformers already stored on ``mol`` (when it
    carries at least ``pool_size`` conformers with ``"ff_energy"`` properties
    from :func:`get_initial_candidates`; see :func:`initial_pool_size`),
    otherwise embeds a fresh dimension-scaled ETKDGv3 + MMFF94 pool on a working
    copy. Filters out any torsion vector that clashes when applied to
    ``start_atoms``, sorts feasible conformers by force-field energy, and
    greedily selects up to ``max_points`` distinct clusters separated in
    symmetry-reduced wrapped torsion RMSD from ``start_atoms`` and each other.

    If a small molecule genuinely has fewer than ``max_points`` distinct
    rotamers, returns only the unique clusters found (avoiding wasted
    evaluations on duplicate conformers); returns shape ``(0, d)`` if embedding
    fails or no distinct feasible clusters exist.
    """
    d_eff = len(dihedrals)
    if d_eff == 0 or max_points <= 0:
        return np.empty((0, d_eff), dtype=float)

    n_pool = pool_size if pool_size is not None else etkdg_seed_pool_size(d_eff)
    periods_deg = dihedral_periods(dihedrals)
    start_coords = dihedral_angles(start_atoms, dihedrals) % periods_deg

    reused = False
    if mol.GetNumConformers() >= n_pool:
        confs = list(mol.GetConformers())
        if all(c.HasProp("ff_energy") for c in confs):
            work = mol
            conf_ids = [c.GetId() for c in confs]
            energies = [c.GetDoubleProp("ff_energy") for c in confs]
            reused = True

    if not reused:
        work = Chem.Mol(mol)
        conf_ids, energies = _embed_mmff_pool(work, n_pool, seed=int(seed) + 10007)
        if not conf_ids:
            return np.empty((0, d_eff), dtype=float)

    raw_angles = np.empty((len(conf_ids), d_eff), dtype=float)
    chains = [di.chain for di in dihedrals]
    for idx, cid in enumerate(conf_ids):
        conf = work.GetConformer(cid)
        raw_angles[idx] = (
            np.array(
                [rdMolTransforms.GetDihedralDeg(conf, *c) for c in chains],
                dtype=float,
            )
            % periods_deg
        )

    if feasible is not None:
        ok_mask = np.asarray(feasible(raw_angles), dtype=bool)
    else:
        ok_mask = np.ones(len(conf_ids), dtype=bool)

    feas_idx = np.nonzero(ok_mask)[0]
    if feas_idx.size == 0:
        return np.empty((0, d_eff), dtype=float)
    order = feas_idx[np.argsort([energies[i] for i in feas_idx])]

    # Greedy clusters, topped up at the looser fallback threshold when the first pass
    # finds fewer than max_points.
    candidates = raw_angles[order]
    selected: list[np.ndarray] = []
    for thresh in (DEFAULT_ETKDG_CLUSTER_DEG, DEFAULT_ETKDG_FALLBACK_CLUSTER_DEG):
        if len(selected) >= max_points:
            break
        keep = distinct_torsions(
            candidates,
            thresh,
            periods_deg,
            max_keep=max_points - len(selected),
            exclude=[start_coords, *selected],
        )
        selected.extend(candidates[i] for i in keep)

    src = "reused pool" if reused else "fresh embeddings"
    logger.info(
        f"ETKDG cluster seeding: selected {len(selected)}/{max_points} distinct "
        f"cluster(s) from {len(conf_ids)} conformers ({src}, {int(ok_mask.sum())} clash-free)"
    )
    return np.asarray(selected, dtype=float) if selected else np.empty((0, d_eff), dtype=float)
