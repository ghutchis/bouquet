"""Dihedral pins for the constrained relaxations (:func:`bouquet.assess.evaluate_energy`)."""

from __future__ import annotations

# See bouquet/__init__.py for the lazy-import rationale.
__lazy_modules__ = ["numpy"]

import numpy as np
from ase.constraints import FixInternals

from bouquet.geometry import dihedrals_and_jacobian, wrap_to_pi

_MAX_ITERATIONS = 50


class FixDihedrals(FixInternals):
    """``FixInternals(dihedrals_deg=...)`` that solves for all the pins together.

    ASE restores the pins one after another, each along its Jacobian at the previous
    geometry. The rotors of a chain share atoms, so every correction disturbs its
    neighbours' pins, and with many rotors the sweep often fails to converge within its
    50 passes: at d=30 it raised in every evaluation tested, which left the search
    scoring structures that had never been relaxed. Here each pass is one Newton step on
    all the pins, along their current Jacobian, which converges in a few passes.

    The rest matches ASE: positions move by the smallest mass-weighted displacement, and
    forces lose their components along the pins and the overall translations and
    rotations. Still a ``FixInternals``, so TRIC reads the pins from it as before.
    """

    def __init__(self, dihedrals_deg):
        super().__init__(dihedrals_deg=[[float(a), list(chain)] for a, chain in dihedrals_deg])
        # Values, Jacobian and force basis at the last geometry seen. adjust_forces is
        # called where adjust_positions converged, and several times per geometry (FIRE2:
        # about 3.5 per step).
        self._positions = self._values = self._jac = self._basis = None

    def _linearize(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pinned dihedral values (radians) and their Jacobian at ``positions``."""
        if not np.array_equal(self._positions, positions):
            chains = np.array([chain for _, chain in self.dihedrals])
            self._values, self._jac = dihedrals_and_jacobian(positions, chains)
            self._positions = positions.copy()
            self._basis = None
        return self._values, self._jac

    def adjust_positions(self, atoms, newpos):
        targets = np.radians([target for target, _ in self.dihedrals])
        inv_masses = 1.0 / np.repeat(atoms.get_masses(), 3)
        pos = newpos.copy()
        for _ in range(_MAX_ITERATIONS):
            values, jac = self._linearize(pos)
            residual = wrap_to_pi(targets - values)
            if np.abs(residual).max() < np.radians(self.epsilon):
                newpos[:] = pos
                return
            weighted = jac * inv_masses
            multipliers = np.linalg.solve(weighted @ jac.T, residual)
            pos += (multipliers @ weighted).reshape(-1, 3)
        raise ValueError("FixDihedrals.adjust_positions did not converge.")

    def adjust_forces(self, atoms, forces):
        _, jac = self._linearize(atoms.positions)
        if self._basis is None:
            self._basis = _constrained_basis(atoms.positions, jac)
        forces -= (self._basis @ (self._basis.T @ forces.ravel())).reshape(-1, 3)


def _constrained_basis(positions: np.ndarray, jac: np.ndarray) -> np.ndarray:
    """Orthonormal basis (3N, d + 6) of the pinned and rigid-body directions."""
    axes = np.eye(3)
    translations = np.tile(axes, len(positions))
    rotations = np.cross(axes[:, None], positions - positions.mean(axis=0)).reshape(3, -1)
    directions = np.vstack([jac, translations, rotations])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    basis, _ = np.linalg.qr(directions.T)
    return basis
