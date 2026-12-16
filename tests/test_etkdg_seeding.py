"""Tests for the dimension-scaled ETKDGv3 + MMFF94 cluster seeding."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem

from bouquet.clash import build_feasibility
from bouquet.config import DEFAULT_INIT_METHOD, auto_init_steps, etkdg_seed_pool_size
from bouquet.geometry import periodic_torsion_rms_deg
from bouquet.structure import get_initial_structure, plan_etkdg_initial_points
from bouquet.topology import detect_dihedrals, dihedral_angles, dihedral_periods


def test_etkdg_seed_pool_size_scales_and_clamps():
    assert etkdg_seed_pool_size(1) == 12
    assert etkdg_seed_pool_size(2) == 24
    assert etkdg_seed_pool_size(6) == 72
    assert etkdg_seed_pool_size(9) == 108
    assert etkdg_seed_pool_size(15) == 128


def test_auto_init_steps_scales_and_clamps():
    assert auto_init_steps(1) == 5
    assert auto_init_steps(3) == 5
    assert auto_init_steps(4) == 6
    assert auto_init_steps(6) == 8
    assert auto_init_steps(9) == 11
    assert auto_init_steps(10) == 12
    assert auto_init_steps(20) == 12


def test_plan_etkdg_initial_points_distinct_clash_free_and_deterministic():
    smiles = "CCCC(=O)NCCc1ccccc1"
    atoms, mol = get_initial_structure(smiles, seed=3)
    dihs = detect_dihedrals(mol, drop_h_c3=True)
    assert len(dihs) >= 5

    feas = build_feasibility(atoms, mol, dihs)
    pts1 = plan_etkdg_initial_points(mol, atoms, dihs, max_points=5, seed=7, feasible=feas)
    pts2 = plan_etkdg_initial_points(mol, atoms, dihs, max_points=5, seed=7, feasible=feas)

    assert pts1.shape == (5, len(dihs))
    assert np.allclose(pts1, pts2)

    periods = dihedral_periods(dihs)
    assert np.all(pts1 >= 0.0)
    assert np.all(pts1 < periods[None, :] + 1e-9)

    # Every returned seed is clash-free on start_atoms
    if feas is not None:
        assert bool(np.all(feas(pts1)))

    # Distinct from start_coords and from one another in symmetry-reduced torsion RMSD
    start = dihedral_angles(atoms, dihs) % periods
    for i in range(len(pts1)):
        assert periodic_torsion_rms_deg(pts1[i], start, periods) >= 20.0 - 1e-6
        for j in range(i + 1, len(pts1)):
            assert periodic_torsion_rms_deg(pts1[i], pts1[j], periods) >= 20.0 - 1e-6


def test_plan_etkdg_initial_points_small_d_and_zero_d():
    atoms, mol = get_initial_structure("CCCC", seed=1)
    dihs = detect_dihedrals(mol, drop_h_c3=True)
    assert len(dihs) == 1

    # Butane has only 3 staggered rotamers (1 start + at most 2 distinct others)
    pts = plan_etkdg_initial_points(mol, atoms, dihs, max_points=5, seed=1)
    assert pts.ndim == 2
    assert pts.shape[1] == 1
    assert 1 <= len(pts) <= 2

    # Zero-dihedral input returns empty (0, 0) array cleanly
    empty = plan_etkdg_initial_points(mol, atoms, [], max_points=5, seed=1)
    assert empty.shape == (0, 0)


def test_cli_init_method_default_and_choices():
    from bouquet.cli import build_parser

    assert DEFAULT_INIT_METHOD == "etkdg"
    parser = build_parser()
    assert parser.parse_args(["--smiles", "CCCC"]).init_method == "etkdg"
    assert (
        parser.parse_args(["--smiles", "CCCC", "--init-method", "random"]).init_method == "random"
    )
    assert parser.parse_args(["--smiles", "CCCC", "--init-method", "peaks"]).init_method == "peaks"
    assert parser.parse_args(["--smiles", "CCCC"]).init_steps is None
    assert parser.parse_args(["--smiles", "CCCC", "--init-steps", "7"]).init_steps == 7


def test_unified_pool_dedups_rings_and_reuses_conformers_without_reembedding(
    monkeypatch,
):
    """get_initial_candidates(pool_size=...) dedups to <= n_score distinct
    low-MMFF structures while leaving the full ff_energy-stamped pool on mol
    for plan_etkdg_initial_points to reuse directly."""
    from bouquet.structure import get_initial_candidates, num_initial_embeddings

    smiles = "O[C@@H]1CCCC[C@H]1CCC(=O)Nc1ccccc1"
    candidates, mol = get_initial_candidates(smiles, seed=5, max_confs=16, pool_size=64)
    n_score = num_initial_embeddings(mol, 16)
    assert mol.GetNumConformers() == 64
    assert 1 <= len(candidates) <= n_score
    assert all(c.HasProp("ff_energy") for c in mol.GetConformers())

    # plan_etkdg_initial_points reuses the 64 conformers already on mol cleanly;
    # a fresh embedding pass during planning is a failure.
    import bouquet.structure as structure_mod

    def _no_reembed(*args, **kwargs):
        raise AssertionError("plan_etkdg_initial_points re-embedded the pool")

    monkeypatch.setattr(structure_mod, "_embed_mmff_pool", _no_reembed)
    dihs = detect_dihedrals(mol, drop_h_c3=True)
    feas = build_feasibility(candidates[0], mol, dihs)
    pts = plan_etkdg_initial_points(
        mol, candidates[0], dihs, max_points=5, seed=5, pool_size=64, feasible=feas
    )
    assert pts.shape[1] == len(dihs)
    assert 1 <= len(pts) <= 5
    # Original mol conformer count was untouched (reused in place, no re-embed)
    assert mol.GetNumConformers() == 64


def test_mmff_pool_keeps_rdkit_aromaticity():
    """MMFF typing rewrites aromatic flags to MMFF's model (this fused
    pyridone/tropolone system goes from 16 aromatic atoms to 6). The pipeline
    matches dihedral priors on the pool's molecule, so the pool must keep
    RDKit's aromaticity and change only coordinates."""
    from rdkit import Chem

    from bouquet.structure import get_initial_candidates

    smiles = "CCOc1cc2c(-c3cc4-c(c(c(c(=O)c4)OCC)OCC)cn3CC2)cc1OCC"
    fresh = Chem.AddHs(Chem.MolFromSmiles(smiles))
    _, mol = get_initial_candidates(smiles, seed=1, max_confs=1, pool_size=4)

    assert mol.GetNumConformers() >= 1
    assert [a.GetIsAromatic() for a in mol.GetAtoms()] == [
        a.GetIsAromatic() for a in fresh.GetAtoms()
    ]
    assert [b.GetIsAromatic() for b in mol.GetBonds()] == [
        b.GetIsAromatic() for b in fresh.GetBonds()
    ]
    # The force field still ran: every conformer carries its MMFF energy.
    assert all(c.HasProp("ff_energy") for c in mol.GetConformers())


def _stub_ff(marker: float, status: int = 0):
    """A force-field stand-in that writes known coordinates and, like MMFF typing,
    clears the aromatic flags of the molecule it is given."""

    def run(mol, numThreads=1, maxIters=200):  # noqa: N803 -- RDKit's keyword names
        for conf in mol.GetConformers():
            n = mol.GetNumAtoms()
            pos = np.full((n, 3), marker) + conf.GetId() + np.arange(n)[:, None]
            conf.SetPositions(pos)
        for atom in mol.GetAtoms():
            atom.SetIsAromatic(False)
        for bond in mol.GetBonds():
            bond.SetIsAromatic(False)
        return [(status, marker) for _ in mol.GetConformers()]

    return run


def _pool_mol():
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("Cc1ccncc1CCO"))
    AllChem.EmbedMultipleConfs(mol, numConfs=3, randomSeed=11)
    return mol


def _expected(mol, marker: float, conf_id: int):
    n = mol.GetNumAtoms()
    return np.full((n, 3), marker) + conf_id + np.arange(n)[:, None]


@pytest.mark.parametrize("mmff_fails", [False, True], ids=["mmff", "uff_fallback"])
def test_ff_optimize_writes_back_coordinates_and_keeps_aromaticity(monkeypatch, mmff_fails):
    from rdkit.Chem import AllChem

    from bouquet.structure import ff_optimize_confs

    monkeypatch.setattr(
        AllChem, "MMFFOptimizeMoleculeConfs", _stub_ff(10.0, -1 if mmff_fails else 0)
    )
    monkeypatch.setattr(AllChem, "UFFOptimizeMoleculeConfs", _stub_ff(20.0))
    mol = _pool_mol()
    aromatic = [a.GetIsAromatic() for a in mol.GetAtoms()]
    assert any(aromatic)

    res = ff_optimize_confs(mol, max_iters=10)

    marker = 20.0 if mmff_fails else 10.0
    assert [e for _, e in res] == [marker] * mol.GetNumConformers()
    for conf in mol.GetConformers():
        assert np.allclose(conf.GetPositions(), _expected(mol, marker, conf.GetId()))
    assert [a.GetIsAromatic() for a in mol.GetAtoms()] == aromatic
