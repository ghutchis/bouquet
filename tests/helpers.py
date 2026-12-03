"""Small builders shared by several test modules."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from bouquet.solver import OptimizationState


def h2(length: float) -> Atoms:
    """A two-atom placeholder molecule with a tunable bond length."""
    return Atoms("H2", positions=[[0, 0, 0], [0, 0, length]])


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
