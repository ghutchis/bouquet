"""Deprecated: the contents of this module moved to three focused modules.

- :mod:`bouquet.structure` -- file readers, RDKit/ASE conversion, charge and spin,
  the ETKDG conformer pool and initial-structure planning;
- :mod:`bouquet.topology` -- :class:`DihedralInfo`, dihedral detection and
  symmetry, bond sets and species guards, flexible-ring atoms;
- :mod:`bouquet.geometry` -- Kabsch RMSD, greedy distinct selection and other
  torch-free structure comparisons.

Every name is re-exported here (private helpers under their old names) so existing
scripts keep working. Import from the new modules instead; this shim will be removed.
"""

from __future__ import annotations

import warnings

from bouquet.geometry import greedy_distinct as _greedy_distinct
from bouquet.geometry import heavy_atom_indices as _heavy_atom_indices
from bouquet.geometry import kabsch_rmsd as _kabsch_rmsd
from bouquet.geometry import periodic_torsion_rms_deg as _periodic_torsion_rms_deg
from bouquet.structure import _connectivity_graph as _connectivity_graph
from bouquet.structure import _dedup_mmff_conformers as _dedup_mmff_conformers
from bouquet.structure import _embed_mmff_pool as _embed_mmff_pool
from bouquet.structure import _etkdg_params as _etkdg_params
from bouquet.structure import _perceived_bonds as _perceived_bonds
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
from bouquet.topology import _side_symmetry_order as _side_symmetry_order
from bouquet.topology import assign_dihedral_symmetries as assign_dihedral_symmetries
from bouquet.topology import bonds_broken as bonds_broken
from bouquet.topology import bonds_formed as bonds_formed
from bouquet.topology import connectivity_changed as connectivity_changed
from bouquet.topology import count_flexible_ring_atoms as count_flexible_ring_atoms
from bouquet.topology import detect_dihedrals as detect_dihedrals
from bouquet.topology import geometry_bond_set as geometry_bond_set
from bouquet.topology import get_dihedral_info as get_dihedral_info
from bouquet.topology import is_trivial_h_c3_rotor as is_trivial_h_c3_rotor
from bouquet.topology import mol_bond_set as mol_bond_set
from bouquet.topology import species_changed as species_changed

warnings.warn(
    "bouquet.setup is deprecated; import from bouquet.structure, bouquet.topology "
    "or bouquet.geometry instead.",
    DeprecationWarning,
    stacklevel=2,
)
