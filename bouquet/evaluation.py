"""Evaluate one torsion vector during the search, with the species guard applied.

Shared by the BO loop, the initial guesses and the ensemble exploration
(:func:`evaluate_point`), and by the collective moves (:func:`species_guard`).
State is referenced only for typing, so this module imports nothing from the
solver layer.
"""

from __future__ import annotations

# See bouquet/__init__.py for the lazy-import rationale.
__lazy_modules__ = ["numpy"]

from dataclasses import dataclass
from typing import TYPE_CHECKING

from bouquet.assess import (
    evaluate_energy,
    evaluate_energy_with_gradient,
    is_failed,
    reset_calculators,
)
from bouquet.config import RELAX_FAILURE_ENERGY_EV
from bouquet.topology import bonds_broken, bonds_formed

if TYPE_CHECKING:
    import numpy as np
    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from bouquet.solver import OptimizationState
    from bouquet.topology import DihedralInfo


@dataclass(slots=True)
class GuardStats:
    """Counts of evaluations rejected by the run's guards."""

    bond_forms: int = 0  # species guard: relaxation formed a bond
    bond_breaks: int = 0  # --retain-bonds: relaxation broke a bond
    collective_clash_rejects: int = 0  # collective moves screened out before evaluation

    def summary(self) -> list[str]:
        """One log line per guard that rejected anything."""
        lines = []
        if self.bond_forms:
            lines.append(
                f"Species guard: rejected {self.bond_forms} evaluation(s) whose "
                f"relaxation formed a new bond (collapsed geometry)."
            )
        if self.bond_breaks:
            lines.append(
                f"--retain-bonds: rejected {self.bond_breaks} evaluation(s) that broke a bond."
            )
        if self.collective_clash_rejects:
            lines.append(
                f"Clash constraint: rejected {self.collective_clash_rejects} collective "
                f"move(s) before evaluation."
            )
        return lines


def species_guard(
    state: OptimizationState,
    atoms: Atoms,
    energy: float,
    *calcs: Calculator | None,
) -> bool:
    """Apply the species guard to one evaluated geometry; return True if rejected.

    A relaxed geometry that changed connectivity is a different species, not a
    conformer. Bond FORMATION is checked by default; bond BREAKING only under
    --retain-bonds. Rejections are counted in ``state.guard_stats``.

    A rejected or failed evaluation may have left the calculator holding a broken
    SCF solution that would corrupt every later point, so ``calcs`` are reset on
    that path only (the normal path keeps the wavefunction restart and its speedup).
    """
    rejected = False
    if state.required_bonds is not None and not is_failed(energy):
        if state.check_bond_forms and bonds_formed(atoms, state.required_bonds):
            state.guard_stats.bond_forms += 1
            rejected = True
        elif state.check_bond_breaks and bonds_broken(atoms, state.required_bonds):
            state.guard_stats.bond_breaks += 1
            rejected = True
    if rejected or is_failed(energy):
        reset_calculators(*(c for c in calcs if c is not None))
    return rejected


def evaluate_point(
    state: OptimizationState,
    guess: np.ndarray,
    dihedrals: list[DihedralInfo],
    calc: Calculator,
    relax_calc: Calculator,
    relax: bool,
) -> tuple[float, Atoms, np.ndarray | None]:
    """Evaluate a dihedral guess on the start structure, optionally also returning
    dE/dtheta (eV/rad, when ``state.use_gradients``; otherwise None).

    A geometry the :func:`species_guard` rejects gets the failure energy and no
    gradient, so a collapsed structure (which reports a hugely negative energy) can
    never become the incumbent or bias the GP. A failed evaluation, including a NaN
    or -inf energy, is likewise stored as the finite failure sentinel.
    """
    if state.use_gradients:
        energy, cur_atoms, gradient = evaluate_energy_with_gradient(
            guess, state.start_atoms, dihedrals, calc, relax_calc, relax
        )
    else:
        energy, cur_atoms = evaluate_energy(
            guess, state.start_atoms, dihedrals, calc, relax_calc, relax
        )
        gradient = None
    if species_guard(state, cur_atoms, energy, calc, relax_calc) or is_failed(energy):
        energy = RELAX_FAILURE_ENERGY_EV
        gradient = None
    return energy, cur_atoms, gradient
