# Copyright (c) 2026 Geoffrey Hutchison
# SPDX-License-Identifier: MIT
"""Structure files that leave out some or all of their hydrogens."""

import logging

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from bouquet.structure import get_initial_structure_from_file

ACETANILIDE = "CC(=O)Nc1ccccc1"


@pytest.fixture(autouse=True)
def _bouquet_logs_reach_caplog(monkeypatch):
    """A CLI run earlier in the session stops the package logger from propagating."""
    monkeypatch.setattr(logging.getLogger("bouquet"), "propagate", True)


def _molecule(smiles: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=1) == 0
    Chem.Kekulize(mol, clearAromaticFlags=True)
    return mol


def _strip(mol: Chem.Mol, parents: set[int]) -> Chem.Mol:
    """Remove the hydrogens on atoms of the given elements."""
    rw = Chem.RWMol(mol)
    for atom in reversed(list(mol.GetAtoms())):
        if atom.GetAtomicNum() == 1 and atom.GetNeighbors()[0].GetAtomicNum() in parents:
            rw.RemoveAtom(atom.GetIdx())
    return rw.GetMol()


def _write_mol2(mol: Chem.Mol, path) -> None:
    """RDKit has no mol2 writer."""
    names = {6: "C.3", 7: "N.am", 8: "O.2", 1: "H"}
    sp2 = {a.GetIdx() for b in mol.GetBonds() if b.GetBondTypeAsDouble() == 2
           for a in (b.GetBeginAtom(), b.GetEndAtom())}  # fmt: skip
    lines = ["@<TRIPOS>MOLECULE", "x", f"{mol.GetNumAtoms()} {mol.GetNumBonds()}", "SMALL"]
    lines += ["NO_CHARGES", "", "@<TRIPOS>ATOM"]
    for atom, xyz in zip(mol.GetAtoms(), mol.GetConformer().GetPositions(), strict=True):
        i, z = atom.GetIdx(), atom.GetAtomicNum()
        kind = "C.2" if z == 6 and i in sp2 else names[z]
        lines.append(f"{i + 1} {atom.GetSymbol()}{i + 1} {xyz[0]} {xyz[1]} {xyz[2]} {kind} 1 X 0.0")
    lines.append("@<TRIPOS>BOND")
    for b in mol.GetBonds():
        order = int(b.GetBondTypeAsDouble())
        lines.append(f"{b.GetIdx() + 1} {b.GetBeginAtomIdx() + 1} {b.GetEndAtomIdx() + 1} {order}")
    path.write_text("\n".join(lines) + "\n")


def _write_pdb_without_bond_orders(mol: Chem.Mol, path) -> None:
    path.write_text(Chem.MolToPDBBlock(mol, flavor=8))  # 8: no multiple CONECT records


@pytest.mark.parametrize("parents", [{6}, {6, 7}], ids=["polar-only", "none"])
def test_mol_file_gets_its_missing_hydrogens(tmp_path, parents):
    full = _molecule(ACETANILIDE)
    path = tmp_path / "x.sdf"
    Chem.MolToMolFile(_strip(full, parents), str(path))

    atoms, mol = get_initial_structure_from_file(str(path))

    assert atoms.get_chemical_formula() == "C8H9NO"
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == ACETANILIDE
    distances = atoms.get_all_distances()
    np.fill_diagonal(distances, np.inf)
    assert distances.min() > 0.9  # placed in 3D, not stacked at the origin


@pytest.mark.parametrize(
    "smiles", [ACETANILIDE, "CC(=O)[O-]", "C[NH3+]", "C[N+](=O)[O-]", "[CH2]CC"]
)
def test_complete_mol_file_is_unchanged(tmp_path, caplog, smiles):
    full = _molecule(smiles)
    path = tmp_path / "x.mol"
    Chem.MolToMolFile(full, str(path))
    atoms, _ = get_initial_structure_from_file(str(path))
    assert len(atoms) == full.GetNumAtoms()
    assert "hydrogen" not in caplog.text


@pytest.mark.parametrize(
    "writer, ext", [(_write_mol2, "mol2"), (_write_pdb_without_bond_orders, "pdb")]
)
def test_formats_without_valences_are_never_guessed_at(tmp_path, caplog, writer, ext):
    """An open valence there can be an unmarked double bond or charge, so a complete
    file is left alone and one that lost its C-H hydrogens is refused."""
    full = _molecule(ACETANILIDE)
    path = tmp_path / f"x.{ext}"

    writer(full, path)
    atoms, _ = get_initial_structure_from_file(str(path))
    assert len(atoms) == full.GetNumAtoms()
    assert ("open valence" in caplog.text) == (ext == "pdb")

    writer(_strip(full, {6}), path)
    with pytest.raises(ValueError, match="lack the hydrogens on its carbons"):
        get_initial_structure_from_file(str(path))


def test_mol2_without_any_hydrogens_is_refused(tmp_path):
    path = tmp_path / "x.mol2"
    _write_mol2(_strip(_molecule(ACETANILIDE), {6, 7}), path)
    with pytest.raises(ValueError, match="lack the hydrogens on its carbons"):
        get_initial_structure_from_file(str(path))


@pytest.mark.parametrize("smiles", [ACETANILIDE, "CC(=O)O", "CC=CC", "CC#N", "CS(=O)(=O)N"])
def test_pdb_without_hydrogens_or_double_bonds_is_refused(tmp_path, smiles):
    """Filling every open valence would search the saturated molecule instead."""
    path = tmp_path / "x.pdb"
    _write_pdb_without_bond_orders(_strip(_molecule(smiles), {6, 7, 8}), path)
    with pytest.raises(ValueError, match="does not mark its double bonds"):
        get_initial_structure_from_file(str(path))


@pytest.mark.parametrize("smiles", [ACETANILIDE, "CC(=O)O", "COP(=O)(O)O"])
def test_pdb_with_marked_double_bonds_gets_its_hydrogens(tmp_path, smiles):
    full = _molecule(smiles)
    path = tmp_path / "x.pdb"
    Chem.MolToPDBFile(_strip(full, {6, 7, 8}), str(path))
    atoms, _ = get_initial_structure_from_file(str(path))
    assert len(atoms) == full.GetNumAtoms()


@pytest.mark.parametrize("mol", ["CCCO", "C1CC1", "OCC(O)CSSC", "peptide"])
def test_pdb_without_bond_orders_is_completed_when_none_are_missing(tmp_path, mol):
    """Saturated molecules, and residues whose bond orders RDKit knows."""
    if mol == "peptide":
        full = Chem.AddHs(Chem.MolFromSequence("AFHW"))
        assert AllChem.EmbedMolecule(full, randomSeed=1) == 0
        Chem.Kekulize(full, clearAromaticFlags=True)
    else:
        full = _molecule(mol)
    path = tmp_path / "x.pdb"
    _write_pdb_without_bond_orders(_strip(full, {6, 7, 8, 16}), path)
    atoms, _ = get_initial_structure_from_file(str(path))
    assert len(atoms) == full.GetNumAtoms()
