"""Small builders shared by several test modules."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import CalculationFailed, Calculator, all_changes

from bouquet.calculator import CalculatorFactory
from bouquet.solver import OptimizationState
from bouquet.topology import dihedral_angles


def h2(length: float) -> Atoms:
    """A two-atom placeholder molecule with a tunable bond length."""
    return Atoms("H2", positions=[[0, 0, 0], [0, 0, length]])


def require_method(method: str) -> None:
    """Skip the test unless the packages `method` needs are installed."""
    for module in CalculatorFactory.spec(method).requires:
        pytest.importorskip(module)


def fake_install(method: str):
    """Context manager with stand-in packages, so `method` reads as installed."""
    names = CalculatorFactory.spec(method).requires
    return patch.dict("sys.modules", {name: MagicMock() for name in names})


def assert_forces_match_energy(atoms: Atoms, **tolerance) -> None:
    """Check the forces against the energy change along one random direction."""
    forces = atoms.get_forces()
    start = atoms.get_positions()
    step = np.random.default_rng(0).normal(size=start.shape) * 1e-4
    energy = []
    for sign in (1, -1):
        atoms.set_positions(start + sign * step)
        energy.append(atoms.get_potential_energy())
    expected = -2 * (forces * step).sum()
    assert abs(expected) > 1e-6
    assert energy[0] - energy[1] == pytest.approx(expected, **tolerance)


class FailingCalculator(Calculator):
    """Raises CalculationFailed on any evaluation, mimicking xtb SCF failure."""

    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        raise CalculationFailed("Self consistent charge iterator did not converge")


def pin_drift(atoms: Atoms, dihedrals, targets) -> float:
    """Largest deviation (degrees) of the dihedrals from their pinned values."""
    diff = dihedral_angles(atoms, dihedrals) - np.asarray(targets)
    return np.abs((diff + 180.0) % 360.0 - 180.0).max()


def make_state(energies, coords, atoms, start_energy: float = -100.0) -> OptimizationState:
    """An OptimizationState holding the given observations (relative energies)."""
    return OptimizationState(
        start_atoms=atoms[0],
        start_coords=np.zeros(coords.shape[1]),
        start_energy=start_energy,
        initial_coords=coords,
        initial_energies=energies,
        observed_atoms=atoms,
    )
