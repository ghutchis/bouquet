"""Deprecated: the contents of this module moved to three focused modules.

- :mod:`bouquet.structure` -- file readers, RDKit/ASE conversion, charge and spin,
  the ETKDG conformer pool and initial-structure planning;
- :mod:`bouquet.topology` -- :class:`DihedralInfo`, dihedral detection and
  symmetry, bond sets and species guards, flexible-ring atoms;
- :mod:`bouquet.geometry` -- Kabsch RMSD, greedy distinct selection and other
  torch-free structure comparisons.

The public names are re-exported here so existing scripts keep working. Import
from the new modules instead; this shim will be removed.
"""

from __future__ import annotations

import warnings
from typing import Any

from bouquet import topology as _topology
from bouquet.structure import align_conformers_to_mol as align_conformers_to_mol
from bouquet.structure import apply_charge_spin as apply_charge_spin
from bouquet.structure import default_multiplicity as default_multiplicity
from bouquet.structure import ff_optimize_confs as ff_optimize_confs
from bouquet.structure import get_conformers_from_file as get_conformers_from_file
from bouquet.structure import get_initial_candidates as get_initial_candidates
from bouquet.structure import get_initial_structure as get_initial_structure
from bouquet.structure import get_initial_structure_from_file as get_initial_structure_from_file
from bouquet.structure import initial_pool_size as initial_pool_size
from bouquet.structure import mol_to_ase_atoms as mol_to_ase_atoms
from bouquet.structure import num_initial_embeddings as num_initial_embeddings
from bouquet.structure import plan_etkdg_initial_points as plan_etkdg_initial_points
from bouquet.structure import select_initial_structure as select_initial_structure
from bouquet.topology import BOND_FORMATION_TOL as BOND_FORMATION_TOL
from bouquet.topology import DihedralInfo as DihedralInfo
from bouquet.topology import assign_dihedral_symmetries as assign_dihedral_symmetries
from bouquet.topology import bonds_broken as bonds_broken
from bouquet.topology import bonds_formed as bonds_formed
from bouquet.topology import connectivity_changed as connectivity_changed
from bouquet.topology import count_flexible_ring_atoms as count_flexible_ring_atoms
from bouquet.topology import detect_dihedrals as detect_dihedrals
from bouquet.topology import geometry_bond_set as geometry_bond_set
from bouquet.topology import is_trivial_h_c3_rotor as is_trivial_h_c3_rotor
from bouquet.topology import mol_bond_set as mol_bond_set
from bouquet.topology import species_changed as species_changed


def get_bonding_graph(mol) -> Any:
    """Legacy NetworkX bond graph of an RDKit molecule (nodes carry ``z``, edges a
    ``rotor``/``ring`` data dict). Requires networkx, which bouquet no longer
    depends on; :mod:`bouquet.topology` works on the RDKit molecule directly."""
    import networkx as nx
    from rdkit import Chem

    g = nx.Graph()
    g.add_nodes_from((i, {"z": atom.GetAtomicNum()}) for i, atom in enumerate(mol.GetAtoms()))
    for bond in mol.GetBonds():
        in_ring = bond.IsInRing()
        g.add_edge(
            bond.GetBeginAtomIdx(),
            bond.GetEndAtomIdx(),
            data={
                "rotor": bond.GetBondType() == Chem.BondType.SINGLE and not in_ring,
                "ring": in_ring,
            },
        )
    return g


def get_dihedral_info(graph, bond: tuple[int, int], backbone_atoms: set[int]):
    """Legacy :func:`bouquet.topology.get_dihedral_info` that also accepts the
    NetworkX graph from :func:`get_bonding_graph` (an RDKit molecule is passed
    straight through)."""
    from rdkit import Chem

    if isinstance(graph, Chem.Mol):
        return _topology.get_dihedral_info(graph, bond, backbone_atoms)
    import networkx as nx

    def terminal(end: int) -> int | None:
        choices = set(graph[end]).difference(bond)
        return min((choices & backbone_atoms) or choices) if choices else None

    left, right = terminal(bond[0]), terminal(bond[1])
    if left is None or right is None:
        return None
    h = graph.copy()
    h.remove_edge(*bond)
    components = list(nx.connected_components(h))
    if len(components) != 2:
        return None
    a, b = components
    return DihedralInfo(chain=(left, bond[0], bond[1], right), group=a if bond[1] in a else b)


warnings.warn(
    "bouquet.setup is deprecated; import from bouquet.structure, bouquet.topology "
    "or bouquet.geometry instead.",
    DeprecationWarning,
    stacklevel=2,
)
