# Copyright (c) 2026 Geoffrey Hutchison
# SPDX-License-Identifier: MIT
"""Fallbacks in _perform_final_relaxation when the final relaxation fails.

The final relaxation re-relaxes the best observed structure, first with the
dihedrals pinned and then released. If the calculator fails on that geometry
(e.g. xtb SCF non-convergence -> sentinel failure energy), the released
structure is garbage; the function must fall back rather than emit it. These
tests force the failure deterministically by patching the relaxation calls.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from bouquet import solver  # noqa: E402
from bouquet.assess import RELAX_FAILURE_ENERGY_EV  # noqa: E402
from bouquet.calc_rdkit import RDKitMMFFCalculator  # noqa: E402
from bouquet.structure import get_initial_structure  # noqa: E402
from bouquet.topology import detect_dihedrals, dihedral_angles  # noqa: E402


@pytest.fixture
def populated_state():
    """A butane state with a handful of real (valid) observed evaluations."""
    atoms, mol = get_initial_structure("CCCC")
    dihedrals = detect_dihedrals(mol)
    calc = RDKitMMFFCalculator(mol)
    state = solver._setup_initial_state(atoms, dihedrals, calc, calc, False, None)
    solver._evaluate_initial_guesses(state, dihedrals, calc, calc, False, 4, 0, None, None)
    return state, dihedrals, calc


def test_final_relaxation_reverts_to_constrained(populated_state, monkeypatch):
    """If only the UNCONSTRAINED relax fails, keep the valid constrained result."""
    state, dihedrals, calc = populated_state

    # The unconstrained relax goes through solver.relax_structure; the constrained
    # one goes through solver.evaluate_energy -> assess.relax_structure, which we
    # leave real. So patching solver.relax_structure fails only the released step.
    def failing_relax(atoms, energy_calc, relax_calc, steps):
        return RELAX_FAILURE_ENERGY_EV, atoms

    monkeypatch.setattr(solver, "relax_structure", failing_relax)

    _, rel_energy = solver._perform_final_relaxation(state, dihedrals, calc, calc)

    # Must not be the sentinel: it reverted to the (valid) constrained relaxation.
    assert rel_energy + state.start_energy < RELAX_FAILURE_ENERGY_EV


def test_final_relaxation_reverts_on_formed_bond(populated_state, monkeypatch):
    """If the UNCONSTRAINED relax changes connectivity (a formed/broken bond) and
    lands on a bogusly low energy -- a different species, e.g. ring closure -- the
    function must revert to the constrained best rather than emit the transmuted
    structure as a spurious global minimum."""
    import numpy as np

    from bouquet.topology import geometry_bond_set

    state, dihedrals, calc = populated_state

    # Patch only the unconstrained relax (solver.relax_structure): return a geometry
    # with a NEW bond (collapse the two terminal carbons together) at an absurdly low
    # energy. The constrained relax (assess.evaluate_energy) is left real and valid.
    def transmuting_relax(atoms, energy_calc, relax_calc, steps):
        bad = atoms.copy()
        pos = bad.get_positions()
        pos[3] = pos[0] + np.array([0.5, 0.0, 0.0])  # C3 onto C0 -> forms a bond
        bad.set_positions(pos)
        return -500.0, bad  # bogusly low "energy" of the wrong species

    monkeypatch.setattr(solver, "relax_structure", transmuting_relax)

    best_atoms, rel_energy = solver._perform_final_relaxation(state, dihedrals, calc, calc)

    # Reverted: energy is the (valid, physical) constrained result, not the -500 species.
    assert rel_energy + state.start_energy > -100.0
    # And the returned geometry keeps the original connectivity (no formed bond).
    assert geometry_bond_set(best_atoms) == geometry_bond_set(state.start_atoms)


def test_final_relaxation_reverts_to_best_observed(populated_state, monkeypatch):
    """If BOTH constrained and unconstrained relaxes fail, keep the best observed."""
    state, dihedrals, calc = populated_state
    best_idx = state.observed_energies.argmin().item()
    best_observed_eV = state.observed_energies[best_idx].item()

    def failing_relax(atoms, energy_calc, relax_calc, steps):
        return RELAX_FAILURE_ENERGY_EV, atoms

    def failing_eval(*args, **kwargs):
        # (energy, atoms) with the constrained relaxation failing too.
        atoms = args[1]
        return RELAX_FAILURE_ENERGY_EV, atoms.copy()

    monkeypatch.setattr(solver, "relax_structure", failing_relax)
    monkeypatch.setattr(solver, "evaluate_energy", failing_eval)

    _, rel_energy = solver._perform_final_relaxation(state, dihedrals, calc, calc)

    # Reverted to the lowest structure actually observed during the search.
    assert rel_energy == pytest.approx(best_observed_eV)
    assert best_observed_eV < RELAX_FAILURE_ENERGY_EV


def test_final_relaxation_reverts_on_unconstrained_energy_regression(populated_state, monkeypatch):
    """If unconstrained relax returns a finite energy HIGHER than constrained/observed,
    keep the lower-energy geometry instead of regressing."""
    state, dihedrals, calc = populated_state
    best_idx = state.observed_energies.argmin().item()
    best_observed_abs = state.observed_energies[best_idx].item() + state.start_energy

    def regressing_relax(atoms, energy_calc, relax_calc, steps):
        # Finite energy below RELAX_FAILURE_ENERGY_EV, but +3.5 eV worse!
        return best_observed_abs + 3.5, atoms.copy()

    monkeypatch.setattr(solver, "relax_structure", regressing_relax)

    _, rel_energy = solver._perform_final_relaxation(state, dihedrals, calc, calc)
    assert rel_energy + state.start_energy <= best_observed_abs + 1e-6


def test_final_relaxation_reverts_on_constrained_energy_regression(populated_state, monkeypatch):
    """If constrained relax regresses in energy (finite but worse than best observed),
    revert to best observed BEFORE unconstrained relaxation so it seeds cleanly."""
    state, dihedrals, calc = populated_state
    best_idx = state.observed_energies.argmin().item()
    best_observed_eV = state.observed_energies[best_idx].item()
    best_observed_abs = best_observed_eV + state.start_energy

    def regressing_eval(*args, **kwargs):
        atoms = args[1]
        return best_observed_abs + 4.0, atoms.copy()

    def failing_relax(atoms, energy_calc, relax_calc, steps):
        return RELAX_FAILURE_ENERGY_EV, atoms.copy()

    monkeypatch.setattr(solver, "evaluate_energy", regressing_eval)
    monkeypatch.setattr(solver, "relax_structure", failing_relax)

    _, rel_energy = solver._perform_final_relaxation(state, dihedrals, calc, calc)
    assert rel_energy == pytest.approx(best_observed_eV)


# --------------------------------------------------------------------------- #
# Rotamer polish
# --------------------------------------------------------------------------- #
def _gauche_butane(state, dihedrals, calc):
    """Tight-relaxed gauche butane (a real local minimum above anti on MMFF)."""
    from bouquet.clash import TorsionGeometry

    central = next(k for k, d in enumerate(dihedrals) if d.symmetry_order == 1)
    atoms = state.start_atoms.copy()
    atoms.set_constraint()
    angles = list(dihedral_angles(atoms, dihedrals))
    angles[central] = 65.0
    atoms.positions[:] = TorsionGeometry(atoms, dihedrals).build(angles)
    energy, atoms = solver.relax_structure(atoms, calc, calc, None)
    return central, atoms, energy


def test_rotamer_polish_finds_anti_butane(populated_state):
    """Real MMFF: from gauche butane the polish must reach the lower anti rotamer."""
    state, dihedrals, calc = populated_state
    central, gauche, e_gauche = _gauche_butane(state, dihedrals, calc)
    assert abs(dihedrals[central].get_angle(gauche) % 360 - 180) > 90  # really gauche

    best, e_e0 = solver._rotamer_polish(
        gauche, e_gauche - state.start_energy, state, dihedrals, calc, calc
    )
    assert e_e0 + state.start_energy < e_gauche - 1e-3
    ang = dihedrals[central].get_angle(best) % 360
    assert abs(ang - 180.0) < 15.0


def test_rotamer_polish_skips_symmetric_tops(populated_state, monkeypatch):
    """C3 methyl tops (all offsets symmetry-equivalent) are never tried."""
    state, dihedrals, calc = populated_state
    n_sym1 = sum(d.symmetry_order == 1 for d in dihedrals)
    calls = []

    def fake_relax(atoms, energy_calc, relax_calc, steps):
        calls.append(1)
        return 0.0, atoms.copy()  # never lower -> one pass, every candidate tried once

    monkeypatch.setattr(solver, "relax_structure", fake_relax)
    best_e_e0 = -1.0
    solver._rotamer_polish(state.start_atoms.copy(), best_e_e0, state, dihedrals, calc, calc)
    assert len(calls) == 3 * n_sym1


def test_rotamer_polish_rejects_connectivity_change(populated_state, monkeypatch):
    """A flip whose relaxation forms a bond (e.g. nitrile cyclization) is discarded."""
    import numpy as np

    state, dihedrals, calc = populated_state

    def transmuting_relax(atoms, energy_calc, relax_calc, steps):
        bad = atoms.copy()
        pos = bad.get_positions()
        pos[3] = pos[0] + np.array([0.5, 0.0, 0.0])
        bad.set_positions(pos)
        return -500.0, bad

    monkeypatch.setattr(solver, "relax_structure", transmuting_relax)
    start = state.start_atoms.copy()
    best, e_e0 = solver._rotamer_polish(start, 0.0, state, dihedrals, calc, calc)
    assert e_e0 == 0.0
    assert best is start


def test_run_options_rotamer_polish_default_on():
    from bouquet.config import RunOptions

    assert RunOptions().rotamer_polish is True
    assert RunOptions(rotamer_polish=False).rotamer_polish is False


def test_ensemble_rotamer_expansion_adds_anti_butane(populated_state):
    """Ensemble mode: from a gauche-only ensemble the flips must add the anti rotamer,
    which becomes the lowest member, and the ensemble must grow."""
    from bouquet.solver_ensemble import _expand_ensemble_with_rotamers

    state, dihedrals, calc = populated_state
    central, gauche, e_gauche = _gauche_butane(state, dihedrals, calc)
    ensemble = [(gauche, e_gauche - state.start_energy, 1.0)]

    out = solver._expand_ensemble_with_rotamers(ensemble, state, dihedrals, calc, calc)
    assert _expand_ensemble_with_rotamers is solver._expand_ensemble_with_rotamers
    assert len(out) > len(ensemble)
    best, e0, _w = out[0]
    assert e0 < ensemble[0][1] - 1e-3
    assert abs(dihedrals[central].get_angle(best) % 360 - 180.0) < 15.0
    assert abs(sum(w for _, _, w in out) - 1.0) < 1e-9
    assert [e for _, e, _ in out] == sorted(e for _, e, _ in out)


def test_ensemble_rotamer_expansion_rejects_connectivity_change(populated_state, monkeypatch):
    """A flip whose relaxation forms a bond must not enter the ensemble."""
    import numpy as np

    from bouquet import solver_ensemble

    state, dihedrals, calc = populated_state

    def transmuting_relax(atoms, energy_calc, relax_calc, steps=None):
        bad = atoms.copy()
        pos = bad.get_positions()
        pos[3] = pos[0] + np.array([0.5, 0.0, 0.0])
        bad.set_positions(pos)
        return state.start_energy - 5.0, bad

    monkeypatch.setattr(solver_ensemble, "relax_structure", transmuting_relax)
    member = state.start_atoms.copy()
    ensemble = [(member, 0.0, 1.0)]
    out = solver._expand_ensemble_with_rotamers(ensemble, state, dihedrals, calc, calc)
    assert len(out) == 1 and out[0][0] is member


def test_ensemble_rotamer_expansion_never_drops_existing_members(populated_state):
    """Existing members are kept as-is even if they would dedup against each other
    (e.g. an ensemble from a run with different dedup settings): the polish only adds."""
    state, dihedrals, calc = populated_state
    central, gauche, e_gauche = _gauche_butane(state, dihedrals, calc)
    rel = e_gauche - state.start_energy
    twin = gauche.copy()  # identical geometry + energy: a duplicate by any criterion
    ensemble = [(gauche, rel, 0.5), (twin, rel, 0.5)]

    out = solver._expand_ensemble_with_rotamers(ensemble, state, dihedrals, calc, calc)
    kept = [a for a, _e, _w in out]
    assert any(a is gauche for a in kept) and any(a is twin for a in kept)
    assert len(out) >= 3  # both originals + at least the anti rotamer


# --------------------------------------------------------------------------- #
# Calculator resets after rejected relaxations (xtb restart-wavefunction guard)
# --------------------------------------------------------------------------- #
def _record_resets(monkeypatch, module):
    resets: list[int] = []
    monkeypatch.setattr(module, "reset_calculators", lambda *calcs: resets.append(len(calcs)))
    return resets


def test_final_relaxation_resets_only_on_rejection(populated_state, monkeypatch):
    """A rejected release resets the calculators before grafts/polish run; an
    accepted one keeps the restart guess."""
    state, dihedrals, calc = populated_state

    resets = _record_resets(monkeypatch, solver)
    solver._perform_final_relaxation(state, dihedrals, calc, calc)
    assert resets == []  # real MMFF: constrained + release both accepted

    monkeypatch.setattr(
        solver, "relax_structure", lambda atoms, *a, **k: (RELAX_FAILURE_ENERGY_EV, atoms)
    )
    solver._perform_final_relaxation(state, dihedrals, calc, calc)
    assert resets == [2]


def test_rotamer_polish_resets_after_each_rejected_flip(populated_state, monkeypatch):
    state, dihedrals, calc = populated_state
    resets = _record_resets(monkeypatch, solver)
    tried: list[int] = []

    def failing_relax(atoms, energy_calc, relax_calc, steps):
        tried.append(1)
        return RELAX_FAILURE_ENERGY_EV, atoms.copy()

    monkeypatch.setattr(solver, "relax_structure", failing_relax)
    solver._rotamer_polish(state.start_atoms.copy(), 0.0, state, dihedrals, calc, calc)
    assert tried and len(resets) == len(tried)

    # Valid but not lower: nothing rejected, so the restart guess is kept.
    resets.clear()
    monkeypatch.setattr(solver, "relax_structure", lambda atoms, *a, **k: (0.0, atoms.copy()))
    solver._rotamer_polish(state.start_atoms.copy(), -1.0, state, dihedrals, calc, calc)
    assert resets == []


def test_ensemble_rotamer_expansion_resets_after_each_rejected_flip(populated_state, monkeypatch):
    from bouquet import solver_ensemble

    state, dihedrals, calc = populated_state
    resets = _record_resets(monkeypatch, solver_ensemble)
    tried: list[int] = []

    def failing_relax(atoms, energy_calc, relax_calc, steps=None):
        tried.append(1)
        return RELAX_FAILURE_ENERGY_EV, atoms.copy()

    monkeypatch.setattr(solver_ensemble, "relax_structure", failing_relax)
    ensemble = [(state.start_atoms.copy(), 0.0, 1.0)]
    solver._expand_ensemble_with_rotamers(ensemble, state, dihedrals, calc, calc)
    assert tried and len(resets) == len(tried)
