"""Molecular topology: rotatable dihedrals, their symmetry, bonds and stereo.

Detects the rotors the search moves (:class:`DihedralInfo`), their local symmetry
orders, the covalent bond sets used by the species guards, flexible-ring atoms,
and the 3D stereo signature used to reject structures whose stereochemistry
changed.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from rdkit import Chem

if TYPE_CHECKING:
    from ase import Atoms

logger = logging.getLogger(__name__)

StereoSignature = tuple  # (atom_idx -> "R"/"S", (i, j) -> "E"/"Z"), both dicts


def count_flexible_ring_atoms(mol: Chem.Mol) -> int:
    """Count sp3 atoms that sit in a non-aromatic ring.

    These atoms carry the ring-puckering degrees of freedom that the BO loop
    never explores (it perturbs rotatable dihedrals only, never ring bonds), so
    they are the right proxy for how many distinct ETKDG embeddings are worth
    generating: a rigid or fully aromatic molecule has none, while saturated
    mono-/poly-cyclic systems have several. Aromatic / sp2 ring atoms (planar,
    no pucker) and acyclic atoms are excluded.

    Args:
        mol: RDKit molecule (hydrogens may or may not be present; only heavy
            ring atoms can match).

    Returns:
        Number of sp3 non-aromatic ring atoms.
    """
    return sum(
        1
        for atom in mol.GetAtoms()
        if atom.IsInRing()
        and not atom.GetIsAromatic()
        and atom.GetHybridization() == Chem.HybridizationType.SP3
    )


@dataclass(slots=True)
class DihedralInfo:
    """Describes a dihedral angle within a molecule."""

    chain: tuple[int, int, int, int] = None
    """Atoms that form the dihedral. ASE rotates the last atom when setting a dihedral angle"""
    group: set[int] = None
    """List of atoms that should rotate along with this dihedral"""
    symmetry_order: int = 1
    """Exact local rotational symmetry order m (period = 360 / m degrees).

    1 for an asymmetric rotor (360 deg), 2 for a rigid planar C2 group (phenyl,
    para-Cl/F/CN-phenyl, -NO2, -CO2-; 180 deg), 3 for a tetrahedral C3 terminal
    top (-CH3, -CF3, -NH3+; 120 deg), or lcm(m_u, m_v) when both sides are
    symmetric (e.g. 6 for toluene / N-methylpyridinium; 60 deg).
    """

    @property
    def period_deg(self) -> float:
        """Irreducible angular period in degrees (360 / symmetry_order)."""
        return 360.0 / self.symmetry_order

    def get_angle(self, atoms: Atoms) -> float:
        """Get the value of the specified dihedral angle.

        Args:
            atoms: Structure to assess

        Returns:
            Dihedral angle in degrees
        """
        return atoms.get_dihedral(*self.chain)


def has_symmetric_rotor(symmetry_orders: Sequence[int] | None) -> bool:
    """True if any dihedral has a local rotational symmetry order above 1."""
    return symmetry_orders is not None and any(m > 1 for m in symmetry_orders)


def dihedral_periods(dihedrals: Sequence[DihedralInfo]) -> np.ndarray:
    """Irreducible period (degrees, ``360 / symmetry_order``) of every dihedral."""
    return np.array([d.period_deg for d in dihedrals], dtype=float)


def dihedral_angles(atoms: Atoms, dihedrals: Sequence[DihedralInfo]) -> np.ndarray:
    """Current value (degrees) of every dihedral in ``dihedrals`` for ``atoms``."""
    return np.array([d.get_angle(atoms) for d in dihedrals], dtype=float)


def _rotating_group(mol: Chem.Mol, bond: tuple[int, int]) -> set[int] | None:
    """Atoms on ``bond[1]``'s side of ``bond``, or None unless cutting it splits the
    molecule into exactly two pieces.

    The set is built in the same insertion order networkx's
    ``connected_components`` used on a copy of the bond graph (breadth-first from
    the side's lowest atom index; a node's neighbors below it in increasing order,
    then those above it in bond order). Set iteration order feeds floating-point
    sums over the group (e.g. the torsion gradient), so keeping it identical keeps
    results bit-for-bit reproducible.
    """
    cut = {bond, bond[::-1]}

    def neighbors(v: int) -> list[int]:
        nbrs = [
            n.GetIdx() for n in mol.GetAtomWithIdx(v).GetNeighbors() if (v, n.GetIdx()) not in cut
        ]
        return sorted(w for w in nbrs if w < v) + [w for w in nbrs if w > v]

    def bfs(source: int) -> set[int]:
        seen = {source}
        level = [source]
        while level:
            nxt = []
            for v in level:
                for w in neighbors(v):
                    if w not in seen:
                        seen.add(w)
                        nxt.append(w)
            level = nxt
        return seen

    side = bfs(bond[1])
    # Cutting the bond must leave exactly two pieces: not a ring bond (one piece),
    # and not a bond in a multi-fragment molecule (more than two).
    if bond[0] in side or len(side) + len(bfs(bond[0])) != mol.GetNumAtoms():
        return None
    return bfs(min(side))


def geometry_bond_set(atoms: Atoms, tol: float = 1.3) -> set[tuple[int, int]]:
    """Perceive bonds from a 3D geometry by covalent-radius distance cutoff.

    A pair (i, j) is bonded when ``dist < tol * (r_cov[i] + r_cov[j])``. Returns a
    set of sorted index pairs. ``tol`` 1.3 is a standard tolerance that flags both
    broken bonds (dissociation) and newly formed bonds (rearrangement).
    """
    from ase.data import covalent_radii

    z = atoms.get_atomic_numbers()
    pos = atoms.get_positions()
    rcov = covalent_radii[z]
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    cutoff = tol * (rcov[:, None] + rcov[None, :])
    iu = np.triu_indices(len(z), k=1)
    mask = d[iu] < cutoff[iu]
    return {(int(i), int(j)) for i, j, m in zip(iu[0], iu[1], mask, strict=True) if m}


def bond_key(bond: Chem.Bond) -> tuple[int, int]:
    """Sorted ``(i, j)`` atom-index pair identifying an RDKit bond."""
    return tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))


def mol_bond_set(mol: Chem.Mol) -> set[tuple[int, int]]:
    """Expected bond set (sorted index pairs) from an RDKit mol's bond table. The
    mol must have explicit Hs and atom order matching the geometry being checked
    (e.g. both from ``AddHs(MolFromSmiles(...))``)."""
    return {bond_key(b) for b in mol.GetBonds()}


def bonds_broken(atoms: Atoms, required_bonds: set[tuple[int, int]], tol: float = 1.3) -> bool:
    """True if any of ``required_bonds`` is no longer present in the geometry (the
    structure dissociated or rearranged). Only *broken* bonds count -- newly *close*
    non-bonded contacts (folded or strained/caged conformers, e.g. bicyclo[1.1.1]
    bridgeheads) are legitimate conformations, not connectivity changes, so they are
    deliberately ignored. This is the "retain the molecule's bonds" criterion."""
    return bool(set(required_bonds) - geometry_bond_set(atoms, tol))


# Bond-*formation* tolerance for the species guard: a non-bonded contact counts as
# a newly formed bond only inside this multiple of the summed covalent radii. Much
# stricter than the 1.3 breaking tolerance -- see species_changed.
BOND_FORMATION_TOL = 1.0


def bonds_formed(
    atoms: Atoms, reference_bonds: set[tuple[int, int]], tol: float = BOND_FORMATION_TOL
) -> bool:
    """True if the geometry has a covalent contact absent from ``reference_bonds``
    -- atoms drove into each other and made a new bond.

    The counterpart to :func:`bonds_broken`, and deliberately much stricter: a
    legitimately strained or folded conformer can push non-bonded atoms close
    (bicyclo[1.1.1] bridgeheads sit near 1.2x the summed covalent radii), so only
    a contact inside genuine covalent-bond range (``tol`` 1.0) counts. That
    asymmetry is what makes this safe to apply to every evaluation.

    The failure it catches is not subtle. In the d=8-12 stopbench runs the
    collapsed geometries formed 4-42 bonds at once with *zero* broken, at
    contacts of 0.9-1.2 A between heavy atoms -- one relaxation had driven atoms
    straight through each other. :func:`bonds_broken` is blind to that by
    construction, which is why those runs were never rejected and instead became
    absorbing states that consumed the rest of the budget.

    ``reference_bonds`` should be perceived at the *looser* breaking tolerance
    (as :func:`geometry_bond_set` defaults to). A pair that is already close in
    the reference -- e.g. a 1-3 Cl...Cl contact perceived as bonded -- is then in
    the reference set and cannot be reported as newly formed.
    """
    return bool(geometry_bond_set(atoms, tol) - set(reference_bonds))


def species_changed(
    atoms: Atoms,
    required_bonds: set[tuple[int, int]],
    tol_break: float = 1.3,
    tol_form: float = BOND_FORMATION_TOL,
) -> bool:
    """True if the geometry is no longer the same species -- a bond broke OR formed.

    The union of :func:`bonds_broken` and :func:`bonds_formed`; see those for why
    the two directions use different tolerances.
    """
    return bonds_broken(atoms, required_bonds, tol_break) or bonds_formed(
        atoms, required_bonds, tol_form
    )


def connectivity_changed(atoms: Atoms, mol: Chem.Mol, tol: float = 1.3) -> bool:
    """True if the geometry has lost any of the mol's bonds -- i.e. it dissociated
    or rearranged and is no longer the same molecule. Used to reject broken-bond
    conformers (the optimizer can rearrange odd species). Newly formed close
    contacts are ignored (see bonds_broken). ``atoms``/``mol`` share atom ordering."""
    return bonds_broken(atoms, mol_bond_set(mol), tol)


def extra_perceived_bonds(
    atoms: Atoms, mol: Chem.Mol, tol: float = 1.3
) -> list[tuple[int, int, float]]:
    """Non-bonded atom pairs in ``atoms`` close enough to be perceived as covalent
    bonds (``dist < tol * (r_cov[i] + r_cov[j])``) despite being absent from
    ``mol``'s bond table.

    Returns ``(i, j, dist_angstrom)`` sorted by distance ascending. An unrelaxed
    input file with atomic overlaps produces extra perceived bonds: distance-based
    force fields such as GFN-FF bake those overlaps into their bond topology, and
    the final-relaxation connectivity guard may revert once the clashes relieve.
    """
    extra = geometry_bond_set(atoms, tol) - mol_bond_set(mol)
    if not extra:
        return []
    pos = atoms.get_positions()
    out = [(i, j, float(np.linalg.norm(pos[i] - pos[j]))) for i, j in extra]
    out.sort(key=lambda item: item[2])
    return out


def get_dihedral_info(
    mol: Chem.Mol, bond: tuple[int, int], backbone_atoms: set[int]
) -> DihedralInfo | None:
    """For a rotatable bond, get the atoms defining the dihedral and the rotating group.

    Args:
        mol: RDKit molecule
        bond: Left and right indices of the bond, respectively
        backbone_atoms: List of atoms defined as part of the backbone (non-hydrogen)

    Returns:
        DihedralInfo object, or None if the bond doesn't form a valid dihedral
    """

    def terminal(end: int) -> int | None:
        """Lowest-index neighbor of ``end`` other than its bond partner, preferring
        backbone (heavy) atoms."""
        choices = {n.GetIdx() for n in mol.GetAtomWithIdx(end).GetNeighbors()} - set(bond)
        return min((choices & backbone_atoms) or choices) if choices else None

    left, right = terminal(bond[0]), terminal(bond[1])
    group = _rotating_group(mol, bond)
    if left is None or right is None or group is None:
        return None
    return DihedralInfo(chain=(left, bond[0], bond[1], right), group=group)


def _side_symmetry_order(
    mol: Chem.Mol,
    anchor_idx: int,
    other_idx: int,
    comp_atoms: set[int],
    ranks: list[int],
    rot_bonds: set[tuple[int, int]],
) -> int:
    """Exact rigid C_m rotational symmetry order of fragment ``comp_atoms``
    around the ``other_idx -> anchor_idx`` bond axis.

    Conservative by design (zero false positives): returns ``m > 1`` only when
    rotating ``comp_atoms`` by ``360 / m`` degrees is an exact symmetry of the
    3D geometry regardless of the rest of the molecule (no internal rotatable
    bonds, no non-aromatic puckerable rings, and no pyramidal lone-pair traps
    such as neutral -NH2).
    """
    anchor = mol.GetAtomWithIdx(anchor_idx)
    nbrs = [n for n in anchor.GetNeighbors() if n.GetIdx() != other_idx]
    k = len(nbrs)
    if k < 2:
        return 1

    # Internal rotatable bonds or puckerable non-aromatic rings break exact
    # invariance under a rigid rotation of this fragment.
    for i, j in rot_bonds:
        if i in comp_atoms and j in comp_atoms:
            return 1
    for idx in comp_atoms:
        at = mol.GetAtomWithIdx(idx)
        if at.IsInRing() and not at.GetIsAromatic():
            return 1

    hyb = anchor.GetHybridization()

    # Case 1: Tetrahedral sp3 terminal C3 top (-CH3, -CF3, -CCl3, -NH3+, -SiH3).
    if k == 3 and hyb == Chem.HybridizationType.SP3:
        if all(n.GetDegree() == 1 for n in nbrs):
            sigs = {(n.GetAtomicNum(), n.GetFormalCharge(), n.GetIsotope()) for n in nbrs}
            if len(sigs) == 1:
                return 3
        return 1

    # Case 2: Planar sp2 C2 rotor.
    if k == 2 and hyb == Chem.HybridizationType.SP2:
        n0, n1 = nbrs
        # (a) Terminal planar C2 group: resonance-symmetric -NO2, -CO2-, -CS2-
        # (exclude neutral N/P which pyramidalize, e.g. -NH2).
        if n0.GetDegree() == 1 and n1.GetDegree() == 1:
            if n0.GetAtomicNum() == n1.GetAtomicNum() and n0.GetIsotope() == n1.GetIsotope():
                if ranks[n0.GetIdx()] == ranks[n1.GetIdx()]:
                    if anchor.GetAtomicNum() == 6 or (
                        anchor.GetAtomicNum() == 7 and anchor.GetFormalCharge() == 1
                    ):
                        return 2
                elif n0.GetAtomicNum() in (8, 16):
                    b0 = mol.GetBondBetweenAtoms(anchor_idx, n0.GetIdx()).GetBondType()
                    b1 = mol.GetBondBetweenAtoms(anchor_idx, n1.GetIdx()).GetBondType()
                    pair = {(b0, n0.GetFormalCharge()), (b1, n1.GetFormalCharge())}
                    if pair == {
                        (Chem.BondType.DOUBLE, 0),
                        (Chem.BondType.SINGLE, -1),
                    }:
                        return 2

        # (b) Rigid planar aromatic ring with graph-equivalent ortho neighbors
        # (phenyl, para-F/Cl/Br/CN-phenyl, 3,5-disubstituted phenyl, 4-pyridyl,
        # 9-anthryl, etc.): no chiral centers and no out-of-plane sp3 atoms.
        if anchor.GetIsAromatic() and ranks[n0.GetIdx()] == ranks[n1.GetIdx()]:
            if any(
                mol.GetAtomWithIdx(i).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
                for i in comp_atoms
            ):
                return 1
            if all(
                mol.GetAtomWithIdx(i).GetDegree() == 1
                or mol.GetAtomWithIdx(i).GetHybridization()
                in (Chem.HybridizationType.SP2, Chem.HybridizationType.SP)
                for i in comp_atoms
            ):
                return 2

    return 1


def assign_dihedral_symmetries(mol: Chem.Mol, dihedrals: list[DihedralInfo]) -> None:
    """Compute and store exact ``symmetry_order`` on each :class:`DihedralInfo`."""
    if not dihedrals:
        return
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=True))
    rot_bonds = {tuple(sorted((d.chain[1], d.chain[2]))) for d in dihedrals}
    all_atoms = set(range(mol.GetNumAtoms()))
    for d in dihedrals:
        u, v = d.chain[1], d.chain[2]
        comp_v = set(d.group)
        comp_u = all_atoms - comp_v
        mu = _side_symmetry_order(mol, u, v, comp_u, ranks, rot_bonds)
        mv = _side_symmetry_order(mol, v, u, comp_v, ranks, rot_bonds)
        d.symmetry_order = math.lcm(mu, mv)


def is_trivial_h_c3_rotor(mol: Chem.Mol, dihedral: DihedralInfo) -> bool:
    """Return True if either side of the rotatable bond is a terminal tetrahedral
    sp3 hydrogen-only C3 top (e.g. ``-CH3``, ``-NH3+``, ``-SiH3``).

    All three staggered orientations of such a top are symmetry-identical and
    separated by a low barrier, so local relaxation (``--relax``) places the
    hydrogens without needing a dedicated BO dimension. Mixed-isotope tops
    (e.g. ``-CH2D``) and heavy tops (e.g. ``-CF3``) return False.
    """
    u, v = dihedral.chain[1], dihedral.chain[2]
    for anchor_idx, other_idx in ((u, v), (v, u)):
        anchor = mol.GetAtomWithIdx(anchor_idx)
        if anchor.GetHybridization() != Chem.HybridizationType.SP3:
            continue
        nbrs = [n for n in anchor.GetNeighbors() if n.GetIdx() != other_idx]
        if (
            len(nbrs) == 3
            and all(n.GetAtomicNum() == 1 and n.GetDegree() == 1 for n in nbrs)
            and len({n.GetIsotope() for n in nbrs}) == 1
        ):
            return True
    return False


def detect_dihedrals(mol: Chem.Mol, *, drop_h_c3: bool = False) -> list[DihedralInfo]:
    """Detect the bonds to be treated as rotors.

    Uses the RDKit definition of rotatable bonds:
    Single bonds between two atoms that each have at least one other
    non-triple bond neighbor, and the bond is not in a ring.

    Args:
        mol: RDKit Mol object
        drop_h_c3: If True, exclude trivial terminal H-only C3 tops
            (``-CH3``, ``-NH3+``, ``-SiH3``; see :func:`is_trivial_h_c3_rotor`)
            from the returned list, reducing BO dimensionality when local
            relaxation is enabled.

    Returns:
        List of DihedralInfo objects describing each rotatable dihedral
    """
    dihedrals = []

    # Indices of non-hydrogen atoms (backbone)
    backbone = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}

    # SMARTS pattern for rotatable bonds
    # Matches: [not triple bond and not terminal]-[single, not in ring]-[not triple bond and not terminal]
    rot_bond_smarts = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")

    if rot_bond_smarts is None:
        logger.error("Failed to parse rotatable bond SMARTS")
        return dihedrals

    matches = mol.GetSubstructMatches(rot_bond_smarts)

    for match in matches:
        i, j = match
        info = get_dihedral_info(mol, (i, j), backbone)
        if info is not None:
            dihedrals.append(info)

    assign_dihedral_symmetries(mol, dihedrals)
    n_total = len(dihedrals)
    n_dropped = 0
    if drop_h_c3:
        dihedrals = [d for d in dihedrals if not is_trivial_h_c3_rotor(mol, d)]
        n_dropped = n_total - len(dihedrals)

    n_sym = sum(1 for d in dihedrals if d.symmetry_order > 1)
    parts = []
    if n_dropped:
        parts.append(f"dropped {n_dropped} H-only C3 rotor(s) -> {len(dihedrals)} active")
    if n_sym:
        vol_cut = math.prod(d.symmetry_order for d in dihedrals)
        parts.append(f"{n_sym} symmetric; {vol_cut}x search-volume reduction")
    if parts:
        logger.info(f"Detected {n_total} rotatable dihedral angles ({'; '.join(parts)})")
    else:
        logger.info(f"Detected {n_total} rotatable dihedral angles")
    return dihedrals


# --------------------------------------------------------------------------- #
# Stereochemistry filter (atom R/S + bond E/Z)
# --------------------------------------------------------------------------- #
def stereo_signature(ref_mol, atoms: Atoms) -> StereoSignature:
    """Full 3D stereo signature perceived from ``atoms`` on ``ref_mol``'s topology.

    Returns ``(atom_cip, bond_cip)`` where ``atom_cip`` maps a stereocenter atom index to
    its CIP label ("R"/"S") and ``bond_cip`` maps a stereo double bond (sorted index pair)
    to "E"/"Z". Perceived from coordinates (``AssignStereochemistryFrom3D``) then labelled
    with the modern CIP algorithm, so it captures every real centre -- including ones the
    input SMILES left unspecified. ``ref_mol`` must carry explicit Hs (atom count matches).
    """
    from rdkit.Chem import rdCIPLabeler
    from rdkit.Geometry import Point3D

    m = Chem.Mol(ref_mol)
    pos = atoms.get_positions()
    if m.GetNumAtoms() != len(pos):
        raise ValueError("ref_mol atom count does not match the geometry")
    conf = Chem.Conformer(m.GetNumAtoms())
    for i, p in enumerate(pos):
        conf.SetAtomPosition(i, Point3D(float(p[0]), float(p[1]), float(p[2])))
    m.RemoveAllConformers()
    m.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(m)
    rdCIPLabeler.AssignCIPLabels(m)
    atom_cip = {a.GetIdx(): a.GetProp("_CIPCode") for a in m.GetAtoms() if a.HasProp("_CIPCode")}
    bond_cip = {bond_key(b): b.GetProp("_CIPCode") for b in m.GetBonds() if b.HasProp("_CIPCode")}
    return atom_cip, bond_cip


def stereo_retained(ref_mol, atoms: Atoms, reference: StereoSignature) -> bool:
    """True iff every atom and bond stereocentre matches the ``reference`` signature.

    ``reference`` is the START geometry's :func:`stereo_signature`. A differing, missing, or
    newly-flattened centre all count as a change and reject the structure.
    """
    return stereo_signature(ref_mol, atoms) == reference


def heavy_atom_indices(mol: Chem.Mol) -> list[int]:
    """Heavy-atom indices of ``mol`` for RMSD comparisons (all atoms if < 3 heavy)."""
    heavy_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    return heavy_idx if len(heavy_idx) >= 3 else list(range(mol.GetNumAtoms()))


def dihedral_heavy_split(
    mol: Chem.Mol,
    dihedral: DihedralInfo,
    heavy_atoms: set[int] | None = None,
) -> int:
    """Count of heavy atoms on the smaller side of ``dihedral``'s rotatable bond.

    Because every rotatable bond is a bridge in the molecular graph, its exact
    unweighted heavy-atom edge betweenness is ``2 * h_min * (N - h_min) /
    (N * (N - 1))``, which is strictly monotonic in ``h_min``. Large values
    mark central backbone rotors; small values mark terminal or pendant
    side-chain rotors (e.g. ``-OH`` = 1, ``-OMe`` = 2, phenyl / hexyl = 6).
    """
    if heavy_atoms is None:
        heavy_atoms = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
    n_heavy = len(heavy_atoms)
    right = len(dihedral.group & heavy_atoms)
    return min(right, n_heavy - right)


def partition_core_dihedrals(
    mol: Chem.Mol,
    dihedrals: Sequence[DihedralInfo],
    min_heavy_split: int = 7,
) -> tuple[list[int], list[int]]:
    """Split ``dihedrals`` into internal ("core") and peripheral ("external") indices.

    A dihedral index ``i`` is placed in ``core`` iff its smaller heavy-atom side
    has at least ``min_heavy_split`` heavy atoms (default 7, excluding common
    pendant groups such as phenyl/hexyl <= 6, tBu = 4, OMe = 2, OH/NH2 = 1).
    Original dihedral order is preserved in both returned index lists.
    """
    heavy_atoms = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
    core_idx: list[int] = []
    ext_idx: list[int] = []
    for i, di in enumerate(dihedrals):
        if dihedral_heavy_split(mol, di, heavy_atoms) >= min_heavy_split:
            core_idx.append(i)
        else:
            ext_idx.append(i)
    return core_idx, ext_idx


def flex_ring_heavy_indices(mol) -> list[int]:
    """Heavy-atom indices belonging to non-aromatic (flexible) rings."""
    ri = mol.GetRingInfo()
    idx: set[int] = set()
    for ring in ri.AtomRings():
        if not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            idx.update(i for i in ring if mol.GetAtomWithIdx(i).GetAtomicNum() > 1)
    return sorted(idx)
