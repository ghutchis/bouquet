"""Small builders shared by several test modules."""

from __future__ import annotations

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
