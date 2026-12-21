"""Joint-Newton dihedral pins (bouquet.constraints.FixDihedrals)."""

import json

import numpy as np
import pytest
from ase.constraints import FixInternals

from bouquet.assess import evaluate_energy, relax_structure, tight_relaxation
from bouquet.calc_rdkit import RDKitMMFFCalculator
from bouquet.constraints import FixDihedrals
from bouquet.geometry import dihedrals_and_jacobian
from bouquet.structure import get_initial_structure
from bouquet.topology import detect_dihedrals, dihedral_angles

# 30 rotors: ASE's pin-by-pin sweep does not converge on this one.
PENTAPEPTIDE = (
    "CC(C)C[C@H](NC(C)=O)C(=O)N[C@@H](CCSC)C(=O)N[C@@H](CO)C(=O)"
    "N[C@@H](CCCCN)C(=O)N[C@@H](CC(C)C)C(=O)NC"
)


def _setup(smiles):
    atoms, mol = get_initial_structure(smiles, seed=1)
    dihedrals = detect_dihedrals(mol, drop_h_c3=True)
    pins = [(a, d.chain) for a, d in zip(dihedral_angles(atoms, dihedrals), dihedrals)]
    return atoms, mol, dihedrals, pins


@pytest.fixture(scope="module")
def pentapeptide():
    return _setup(PENTAPEPTIDE)


def _drift(atoms, dihedrals, targets):
    diff = dihedral_angles(atoms, dihedrals) - np.asarray(targets)
    return np.abs((diff + 180.0) % 360.0 - 180.0).max()


def test_pins_hold_where_the_sequential_solve_fails(pentapeptide):
    atoms, _mol, dihedrals, pins = pentapeptide
    kicked = atoms.positions + np.random.default_rng(0).normal(0.0, 0.1, atoms.positions.shape)

    ase_atoms = atoms.copy()
    ase_atoms.set_constraint(FixInternals(dihedrals_deg=pins))
    with pytest.raises(ValueError, match="did not converge"):
        ase_atoms.set_positions(kicked)

    pinned = atoms.copy()
    pinned.set_constraint(FixDihedrals(pins))
    pinned.set_positions(kicked)
    assert _drift(pinned, dihedrals, [a for a, _ in pins]) < 1e-6
    # The correction only restores the torsions: it stays comparable to the kick.
    assert np.abs(pinned.positions - kicked).max() < 1.0


def test_forces_match_ase(pentapeptide):
    atoms, _mol, _dihedrals, pins = pentapeptide
    forces = np.random.default_rng(1).standard_normal(atoms.positions.shape)
    expected, projected = forces.copy(), forces.copy()
    FixInternals(dihedrals_deg=pins).adjust_forces(atoms, expected)
    constraint = FixDihedrals(pins)
    constraint.adjust_forces(atoms, projected)
    np.testing.assert_allclose(projected, expected, atol=1e-9)

    # The cached projection must follow the atoms.
    moved = atoms.copy()
    moved.rattle(0.05, seed=2)
    projected = forces.copy()
    constraint.adjust_forces(moved, projected)
    _, jac = dihedrals_and_jacobian(moved.positions, np.array([c for _, c in pins]))
    assert np.abs(jac @ projected.ravel()).max() < 1e-9
    assert np.abs(projected.sum(axis=0)).max() < 1e-9


def test_quick_relaxation_agrees_with_ase_when_ase_converges(monkeypatch):
    atoms, mol, dihedrals, pins = _setup("CCCCO")
    calc = RDKitMMFFCalculator(mol)
    angles = np.array([a for a, _ in pins]) + 20.0
    energy, relaxed = evaluate_energy(angles, atoms, dihedrals, calc, calc)
    assert _drift(relaxed, dihedrals, angles) < 1e-6
    assert not relaxed.constraints
    monkeypatch.setattr(
        "bouquet.assess.FixDihedrals", lambda pins: FixInternals(dihedrals_deg=pins)
    )
    ase_energy, _ = evaluate_energy(angles, atoms, dihedrals, calc, calc)
    assert energy == pytest.approx(ase_energy, abs=1e-3)


def test_quick_relaxation_runs_at_high_dimension(pentapeptide):
    atoms, mol, dihedrals, pins = pentapeptide
    calc = RDKitMMFFCalculator(mol)
    angles = np.array([a for a, _ in pins]) + 10.0
    unrelaxed, _ = evaluate_energy(angles, atoms, dihedrals, calc, calc, relax=False)
    with tight_relaxation() as log:
        energy, relaxed = evaluate_energy(angles, atoms, dihedrals, calc, calc)
    assert log.errors == 0
    assert energy < unrelaxed - 0.1
    assert _drift(relaxed, dihedrals, angles) < 1e-6


def test_a_relaxation_that_raises_is_counted(pentapeptide):
    atoms, mol, *_ = pentapeptide
    calc = RDKitMMFFCalculator(mol)

    class Broken:
        def get_forces(self, atoms):
            raise RuntimeError("SCF did not converge")

    with tight_relaxation() as log:
        relax_structure(atoms.copy(), calc, Broken(), steps=5)
    assert log.errors == 1 and log.count == 0


def test_run_result_reports_relax_errors(tmp_path):
    from bouquet.config import RunOptions
    from bouquet.solver import run_optimization

    atoms, mol, dihedrals, _pins = _setup("CCCO")
    calc = RDKitMMFFCalculator(mol)
    opts = RunOptions(acq_num_restarts=4, acq_raw_samples=4)
    run_optimization(atoms, dihedrals, 1, calc, calc, 2, tmp_path, seed=1, mol=mol, opts=opts)
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["relax_errors"] == 0 and "errors" not in result["tight_relax"]
