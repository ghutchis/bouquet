"""Dihedral pins for the constrained relaxations (:func:`bouquet.assess.evaluate_energy`)."""

from __future__ import annotations

# See bouquet/__init__.py for the lazy-import rationale.
__lazy_modules__ = ["numpy"]

import numpy as np
from ase.constraints import FixInternals

from bouquet.geometry import dihedrals_and_jacobian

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
        self._basis_positions = None  # geometry self._basis was built for
        self._basis = None

    def adjust_positions(self, atoms, newpos):
        targets = np.radians([target for target, _ in self.dihedrals])
        chains = np.array([chain for _, chain in self.dihedrals])
        inv_masses = 1.0 / np.repeat(atoms.get_masses(), 3)
        pos = newpos.copy()
        for _ in range(_MAX_ITERATIONS):
            values, jac = dihedrals_and_jacobian(pos, chains)
            residual = (targets - values + np.pi) % (2.0 * np.pi) - np.pi
            if np.abs(residual).max() < np.radians(self.epsilon):
                newpos[:] = pos
                return
            weighted = jac * inv_masses
            multipliers = np.linalg.solve(weighted @ jac.T, residual)
            pos += (multipliers @ weighted).reshape(-1, 3)
        raise ValueError("FixDihedrals.adjust_positions did not converge.")

    def adjust_forces(self, atoms, forces):
        # Optimizers ask for the forces several times per geometry (FIRE2: about 3.5 per
        # step), so the projection basis is kept until the atoms move.
        if self._basis_positions is None or not np.array_equal(
            self._basis_positions, atoms.positions
        ):
            self._basis = self._constrained_basis(atoms.positions)
            self._basis_positions = atoms.positions.copy()
        flat = forces.ravel()
        forces -= (self._basis @ (self._basis.T @ flat)).reshape(-1, 3)

    def _constrained_basis(self, positions: np.ndarray) -> np.ndarray:
        """Orthonormal basis (3N, d + 6) of the pinned and rigid-body directions."""
        _, jac = dihedrals_and_jacobian(positions, np.array([c for _, c in self.dihedrals]))
        centered = positions - positions.mean(axis=0)
        axes = np.eye(3)
        rigid = [np.broadcast_to(axis, positions.shape).ravel() for axis in axes]
        rigid += [np.cross(axis, centered).ravel() for axis in axes]
        directions = np.vstack([jac, rigid])
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        basis, _ = np.linalg.qr(directions.T)
        return basis
