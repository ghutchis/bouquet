# Copyright (c) 2026 Geoffrey Hutchison
# SPDX-License-Identifier: MIT
"""scripts/reference.py: the species guard on candidate global minima."""

import sys
from collections import Counter
from pathlib import Path

import pytest
from ase import Atoms
from rdkit import Chem
from rdkit.Chem import AllChem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reference  # noqa: E402


def _conformers(smiles, n=30):
    molh = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMultipleConfs(molh, n, randomSeed=7)
    AllChem.MMFFOptimizeMoleculeConfs(molh)
    syms = [a.GetSymbol() for a in molh.GetAtoms()]
    return molh, [Atoms(syms, c.GetPositions()) for c in molh.GetConformers()]


# With ASE's default skin, Br...C (2.9 A) and N-H...O contacts came and went as "bonds".
@pytest.mark.parametrize("smiles", ["OCCBr", "[NH3+]CCC(=O)[O-]"])
def test_fingerprint_counts_only_covalent_bonds(smiles):
    # Contacts are not bonds: every conformer has the graph of the SMILES.
    molh, confs = _conformers(smiles)
    bonds = Counter(
        tuple(sorted((b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol())))
        for b in molh.GetBonds()
    )
    assert {reference._bond_fingerprint(a) for a in confs} == {frozenset(bonds.items())}


def test_species_guard_keeps_conformers_and_drops_a_moved_proton():
    molh, confs = _conformers("OCCBr")
    # Move a hydroxyl H onto a carbon: another species, however low its energy.
    moved = confs[0].copy()
    o, h = next(
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in molh.GetBonds()
        if {b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()} == {"O", "H"}
    )
    c = next(a.GetIdx() for a in molh.GetAtomWithIdx(o).GetNeighbors() if a.GetIdx() != h)
    away = moved.positions[c] - moved.positions[o]
    moved.positions[h] = moved.positions[c] + 1.09 * away / (away @ away) ** 0.5

    pools = {"crest": [(a, 0.0) for a in confs], "bouquet": [(moved, -100.0)]}
    kept, rejected = reference._drop_off_species(pools)
    assert len(kept["crest"]) == len(confs)
    assert kept["bouquet"] == []
    assert rejected == {"crest": 0, "bouquet": 1}
