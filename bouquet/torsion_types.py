"""Torsion types: SMARTS-based classification of dihedrals.

Matches each rotatable dihedral against SMARTS patterns -- the bundled torsion
library (``torlib.txt``) or the patterns of a fitted priors file -- to assign a
type id. Used for PiBO prior assignment and for the category-tied collective
move. Torch-free, so assigning categories does not load the BO stack.
"""

from __future__ import annotations

import importlib.resources as importlib_resources
import logging
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdMolTransforms

logger = logging.getLogger(__name__)


PriorTypeId = str | int


class BivariateTopology(Enum):
    """Defines how matched atoms map to two dihedrals in a bivariate pattern.

    Each topology specifies:
    - The minimum number of atoms in the SMARTS match
    - Which atom indices form the first dihedral (4 atoms)
    - Which atom indices form the second dihedral (4 atoms)

    Topologies:
        ADJACENT: 5 atoms, dihedrals share 3 atoms (1-2-3-4 and 2-3-4-5)
        SKIP_ONE: 6 atoms, dihedrals share central bond only (1-2-3-4 and 3-4-5-6)
        W_SHAPE: 6 atoms, branched/W pattern (1-2-3-4 and 4-3-5-6)
        Y_SHAPE: 6 atoms, adjacent bonds off a branch point (1-2-3-4 and 5-4-3-6)

    The order of the two dihedrals is part of the topology: a fitted bivariate
    mixture is generally not symmetric under swapping phi1 and phi2, so
    ``match_bivariate`` preserves this orientation rather than sorting.
    """

    ADJACENT = "adjacent"
    SKIP_ONE = "skip_one"
    W_SHAPE = "w_shape"
    Y_SHAPE = "y_shape"


# Mapping from topology to (min_atoms, dihedral1_indices, dihedral2_indices).
# These mirror the PAIRS table of the torsion-library generator that the fitted
# priors are measured with, so the atom ordering here must not be "tidied".
TOPOLOGY_DEFINITIONS: dict[BivariateTopology, tuple[int, tuple[int, ...], tuple[int, ...]]] = {
    BivariateTopology.ADJACENT: (5, (0, 1, 2, 3), (1, 2, 3, 4)),
    BivariateTopology.SKIP_ONE: (6, (0, 1, 2, 3), (2, 3, 4, 5)),
    BivariateTopology.W_SHAPE: (6, (0, 1, 2, 3), (3, 2, 4, 5)),
    BivariateTopology.Y_SHAPE: (6, (0, 1, 2, 3), (4, 3, 2, 5)),
}


def _matches_dihedral(match: tuple, dihedral: tuple) -> bool:
    """Check if match equals dihedral in either direction.

    Reversing a quartet leaves the dihedral angle unchanged, so both directions
    describe the same coordinate.
    """
    return match == dihedral or match[::-1] == dihedral


@dataclass(frozen=True)
class BivariateAssignment:
    """A matched correlated pair, with the offsets that put it in bouquet's frame.

    A fitted prior is measured on the quartets its SMARTS names, but bouquet
    searches over one canonical quartet per rotatable bond -- usually a
    *different* terminal atom, and never a hydrogen. The two choices differ by a
    constant: the four atoms of a quartet are joined by direct bonds, so no
    rotatable bond lies between them and torsional motion cannot change their
    relative geometry. Measured over a full rotation of the bond, the offset
    holds to ~1e-14 deg.

    ``offset_deg`` is ``angle(bouquet quartet) - angle(SMARTS quartet)``, so the
    angle the prior was fitted on is ``X[dim] - offset_deg``.
    """

    prior_type: PriorTypeId
    offset1_deg: float = 0.0
    offset2_deg: float = 0.0


# ============================================================================
# Built-in SMARTS Patterns (Generic)
# ============================================================================


@dataclass
class UnivariateSMARTS:
    """SMARTS pattern for assigning 1D prior types."""

    smarts: str
    prior_type: PriorTypeId
    description: str = ""
    priority: int = 0


@dataclass
class BivariateSMARTS:
    """SMARTS pattern for identifying correlated dihedral pairs.

    The topology field determines how the matched atoms map to two dihedrals:
    - ADJACENT (default): 5 atoms, dihedrals 0-1-2-3 and 1-2-3-4
    - SKIP_ONE: 6 atoms, dihedrals 0-1-2-3 and 2-3-4-5
    - W_SHAPE: 6 atoms, dihedrals 0-1-2-3 and 3-2-4-5 (branched)
    - Y_SHAPE: 6 atoms, dihedrals 0-1-2-3 and 4-3-2-5 (adjacent bonds off a branch point)
    """

    smarts: str
    prior_type: PriorTypeId
    topology: BivariateTopology = BivariateTopology.ADJACENT
    description: str = ""
    priority: int = 0


# Generic 1D patterns (low priority fallbacks)
BUILTIN_UNIVARIATE_SMARTS: list[UnivariateSMARTS] = [
    UnivariateSMARTS(
        smarts="[CX4:1]-[CX4:2]-[CX4:3]-[CX4:4]",
        prior_type="sp3_sp3",
        description="sp3-sp3 carbon chain",
        priority=10,
    ),
    UnivariateSMARTS(
        smarts="[*:1]-[CX4:2]-[CX3:3]=[*:4]",
        prior_type="sp3_sp2",
        description="sp3-sp2 rotation",
        priority=15,
    ),
]


# ============================================================================
# SMARTS Matching
# ============================================================================


class DihedralPriorMatcher:
    """Assigns prior types to dihedrals using SMARTS patterns."""

    def __init__(
        self,
        univariate_smarts: list[UnivariateSMARTS],
        bivariate_smarts: list[BivariateSMARTS],
    ):
        # Sort by priority (highest first)
        self.univariate_patterns = sorted(univariate_smarts, key=lambda p: p.priority, reverse=True)
        self.bivariate_patterns = sorted(bivariate_smarts, key=lambda p: p.priority, reverse=True)

        # Compile patterns (and precompute atom-map index lists once per pattern)
        self._compiled_uni = self._compile_patterns(self.univariate_patterns)
        self._compiled_bi = self._compile_patterns(self.bivariate_patterns)
        self._uni_map_lists = {
            smarts: self._atom_map_list(smarts_mol)
            for smarts, smarts_mol in self._compiled_uni.items()
        }

    @staticmethod
    def _atom_map_list(smarts_mol: Chem.Mol) -> list[int]:
        """Precompute the atom-index permutation for atom-mapped SMARTS."""
        index_map = {}
        for atom in smarts_mol.GetAtoms():
            map_num = atom.GetAtomMapNum()
            if map_num:
                index_map[map_num - 1] = atom.GetIdx()
        return [index_map[x] for x in sorted(index_map)]

    @staticmethod
    def _compile_patterns(patterns: list) -> dict[str, Chem.Mol]:
        """Compile SMARTS patterns into RDKit molecule objects."""
        compiled = {}
        for p in patterns:
            mol = Chem.MolFromSmarts(p.smarts)
            if mol:
                compiled[p.smarts] = mol
        return compiled

    @staticmethod
    def _dihedral_on_bond(
        dihedrals: list[tuple[int, int, int, int]],
        quartet: tuple[int, ...],
    ) -> int | None:
        """Index of the dihedral rotating the same bond as ``quartet``, if any."""
        bond = frozenset(quartet[1:3])
        for i, dih in enumerate(dihedrals):
            if frozenset(dih[1:3]) == bond:
                return i
        return None

    @staticmethod
    def _terminal_offset(
        conf, quartet: tuple[int, ...], bouquet_quartet: tuple[int, ...]
    ) -> float | None:
        """``angle(bouquet quartet) - angle(SMARTS quartet)``, in degrees.

        Both quartets turn about the same bond, so this is fixed by the rigid
        local geometry and is invariant to every torsion in the molecule.
        """
        if _matches_dihedral(tuple(bouquet_quartet), tuple(quartet)):
            return 0.0
        if conf is None:
            return None
        try:
            a_bq = rdMolTransforms.GetDihedralDeg(conf, *bouquet_quartet)
            a_hist = rdMolTransforms.GetDihedralDeg(conf, *quartet)
        except (ValueError, RuntimeError):
            # A planar inner angle leaves the torsion undefined; there is no
            # offset to measure, so decline the match rather than guess one.
            return None
        offset = a_bq - a_hist
        if offset != offset:  # NaN from a degenerate geometry
            return None
        return (offset + 180.0) % 360.0 - 180.0

    def match_bivariate(
        self,
        mol: Chem.Mol,
        dihedrals: list[tuple[int, int, int, int]],
        conf_id: int = -1,
    ) -> dict[tuple[int, int], BivariateAssignment]:
        """Find correlated pairs among dihedrals.

        Keys are ``(dim_of_dihedral1, dim_of_dihedral2)`` in the topology's own
        order, *not* sorted: ``DihedralPriorModule.forward`` feeds ``X[..., d1]``
        to the mixture as phi1, and a fitted mixture is not in general symmetric
        under transposing phi1/phi2 (the two arms of a w_shape or y_shape pattern
        are usually chemically distinct). Sorting the key here silently applied
        the transposed prior whenever the second dihedral happened to come first
        in ``dihedrals``.

        A pattern is matched on the *central bond* of each of its two dihedrals,
        not on the exact quartet. The fitted priors name particular terminal
        atoms -- often a hydrogen -- while bouquet searches one canonical quartet
        per rotatable bond, so requiring an exact quartet left most priors unable
        to fire at all (on 150 ZINC leads: 22% of dihedral slots matched exactly,
        while a further 64% were the right rotor with a different terminal). The
        constant difference between the two terminal choices is measured off the
        conformer and carried on the assignment; see ``BivariateAssignment``.

        Without a conformer only exact-quartet matches can be resolved, since
        there is no geometry to measure the offset from.
        """
        conf = mol.GetConformer(conf_id) if mol.GetNumConformers() else None

        results: dict[tuple[int, int], BivariateAssignment] = {}
        # Each dihedral joins at most ONE pair: a dihedral shared by two pairs would
        # become two independent joint axes (double-counted in ``forward`` and set to
        # conflicting values by ``peak_modes``). Patterns run highest priority first,
        # so the higher-priority pair keeps a contested dihedral; a pair that loses
        # one falls back to univariate priors for its other dihedral (assign_all).
        # This also dedups a physical pair matched in both orientations.
        claimed: set[int] = set()

        for pattern in self.bivariate_patterns:
            smarts_mol = self._compiled_bi.get(pattern.smarts)
            if smarts_mol is None:
                continue

            # Get topology definition for this pattern
            min_atoms, dih1_indices, dih2_indices = TOPOLOGY_DEFINITIONS[pattern.topology]

            for match in mol.GetSubstructMatches(smarts_mol):
                if len(match) < min_atoms:
                    continue

                # Extract dihedrals based on topology
                dih1 = tuple(match[i] for i in dih1_indices)
                dih2 = tuple(match[i] for i in dih2_indices)

                idx1 = self._dihedral_on_bond(dihedrals, dih1)
                idx2 = self._dihedral_on_bond(dihedrals, dih2)
                if idx1 is None or idx2 is None or idx1 == idx2:
                    continue

                off1 = self._terminal_offset(conf, dih1, dihedrals[idx1])
                off2 = self._terminal_offset(conf, dih2, dihedrals[idx2])
                if off1 is None or off2 is None:
                    continue

                if idx1 not in claimed and idx2 not in claimed:
                    claimed.update((idx1, idx2))
                    results[(idx1, idx2)] = BivariateAssignment(
                        prior_type=pattern.prior_type,
                        offset1_deg=off1,
                        offset2_deg=off2,
                    )

        return results

    def assign_all(
        self,
        mol: Chem.Mol,
        dihedrals: list[tuple[int, int, int, int]],
    ) -> tuple[dict[int, PriorTypeId], dict[tuple[int, int], BivariateAssignment]]:
        """
        Assign both univariate and bivariate types.

        Returns:
            (univariate_assignments, bivariate_assignments)
        """
        # First find bivariate pairs
        bivariate = self.match_bivariate(mol, dihedrals)
        bivariate_dims = set()
        for d1, d2 in bivariate.keys():
            bivariate_dims.add(d1)
            bivariate_dims.add(d2)

        # Then assign univariate to remaining in a single pass per pattern
        # (highest-priority pattern wins; each pattern runs GetSubstructMatches once).
        remaining: dict[tuple[int, int, int, int], list[int]] = {}
        for i, dih in enumerate(dihedrals):
            if i in bivariate_dims:
                continue
            key = tuple(dih)
            remaining.setdefault(key, []).append(i)
            rev = key[::-1]
            if rev != key:
                remaining.setdefault(rev, []).append(i)

        univariate: dict[int, PriorTypeId] = {}
        n_unassigned = sum(1 for i in range(len(dihedrals)) if i not in bivariate_dims)
        if n_unassigned > 0:
            for pattern in self.univariate_patterns:
                if len(univariate) >= n_unassigned:
                    break
                smarts_mol = self._compiled_uni.get(pattern.smarts)
                if smarts_mol is None:
                    continue
                map_list = self._uni_map_lists[pattern.smarts]
                if len(map_list) < 4:
                    continue
                for match in mol.GetSubstructMatches(smarts_mol):
                    mapped = tuple(match[x] for x in map_list)
                    idxs = remaining.get(mapped)
                    if idxs is not None:
                        for idx in idxs:
                            if idx not in univariate:
                                univariate[idx] = pattern.prior_type

        return univariate, bivariate


# ============================================================================
# Bundled data files (packaged under bouquet/data/)
# ============================================================================


def _data_file(name: str) -> Path:
    """Return the on-disk path of a file bundled under ``bouquet/data/``.

    Uses ``importlib.resources`` so it resolves correctly whether bouquet is run
    from a source checkout or an installed wheel. bouquet has heavyweight, non-zip-
    safe dependencies (RDKit, torch), so the package is always unpacked on disk and
    the traversable is a real filesystem path.
    """
    return Path(str(importlib_resources.files("bouquet") / "data" / name))


def default_priors_path() -> Path:
    """Path to the bundled fitted univariate priors JSON (PubChemQC GFN2 fits).

    This is the default used when ``--priors`` is given without an explicit file.
    Priors remain opt-in: no ``--priors`` flag means no PiBO steering.
    """
    return _data_file("gfn2_priors.json")


def default_torlib_path() -> Path:
    """Path to the bundled torsion-library SMARTS file (``torlib.txt``).

    Each non-empty line is ``<int id>\\t<SMARTS>``; the integer id is the category
    label used to tie chemically-equivalent rotors together for the category-tied
    collective move (see :func:`assign_categories`). This mapping is independent of
    the fitted priors JSON -- categories are available even when priors are off.
    """
    return _data_file("torlib.txt")


def load_torlib_smarts(
    torlib_path: str | Path | None = None,
) -> list[UnivariateSMARTS]:
    """Load the torsion-library SMARTS patterns as :class:`UnivariateSMARTS`.

    The first tab-separated column of each line is used as the (integer) prior type,
    so two dihedrals matching the same library row share a category id. Falls back to
    a 1-based running index when a line carries only a SMARTS string.

    Args:
        torlib_path: Path to a torlib file. ``None`` uses the bundled default.

    Returns:
        List of UnivariateSMARTS with integer ``prior_type`` category labels.
    """
    path = Path(torlib_path) if torlib_path is not None else default_torlib_path()
    patterns: list[UnivariateSMARTS] = []
    idx = 0
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                try:
                    idx = int(parts[0])
                except ValueError as exc:
                    raise ValueError(
                        f"Malformed torlib line in {path}: expected an integer "
                        f"category id in the first tab-separated field, got "
                        f"{parts[0]!r} (line: {line!r})"
                    ) from exc
                smarts = parts[1]
            else:
                idx += 1
                smarts = parts[0]
            patterns.append(
                UnivariateSMARTS(
                    smarts=smarts,
                    prior_type=idx,
                    description=f"torlib category {idx}",
                    priority=50,
                )
            )
    return patterns


@lru_cache(maxsize=4)
def _cached_torlib_matcher(resolved_path: Path) -> DihedralPriorMatcher:
    """Compile and cache the torsion-library SMARTS matcher for ``resolved_path``."""
    from rdkit import rdBase

    with rdBase.BlockLogs():
        return DihedralPriorMatcher(load_torlib_smarts(resolved_path), [])


def assign_categories(
    mol: Chem.Mol,
    dihedrals: list[tuple[int, int, int, int]],
    torlib_path: str | Path | None = None,
) -> dict[int, PriorTypeId]:
    """Assign a torsion-library category id to each dihedral via SMARTS matching.

    Categories tie chemically-equivalent rotors (e.g. the k-th backbone dihedral of
    every monomer in a foldamer) together for the category-tied collective move. This
    uses only the SMARTS->id mapping from ``torlib.txt`` -- it does NOT need the fitted
    priors JSON, so category moves are available with PiBO steering off.

    Args:
        mol: RDKit molecule.
        dihedrals: Dihedral atom-index tuples (from ``detect_dihedrals``).
        torlib_path: Path to a torlib file. ``None`` uses the bundled default.

    Returns:
        ``{dihedral_index: category_id}`` for every dihedral that matched a library
        pattern (unmatched dihedrals are absent and become their own singleton group
        downstream).
    """
    path = (
        Path(torlib_path).resolve() if torlib_path is not None else default_torlib_path().resolve()
    )
    matcher = _cached_torlib_matcher(path)
    univariate, _bivariate = matcher.assign_all(mol, dihedrals)
    return univariate
