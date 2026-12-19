"""The tight-relaxation optimizer selection (RunOptions.tight_optimizer).

Every tight relaxation goes through relax_structure(steps=None); the optimizer is
chosen per run by assess.tight_relaxation, which run_optimization scopes from its
options, so no caller passes it along.
"""

import json
from unittest.mock import patch

import numpy as np
import pytest
from ase.constraints import FixInternals

from bouquet import assess
from bouquet.assess import current_tight_log, relax_structure, tight_relaxation
from bouquet.calc_rdkit import RDKitMMFFCalculator
from bouquet.config import DEFAULT_TIGHT_OPTIMIZER, TIGHT_FMAX, RunOptions
from bouquet.solver import run_optimization
from bouquet.structure import get_initial_structure
from bouquet.topology import detect_dihedrals, dihedral_angles
from bouquet.tric import TRICOptimizer

_PENTANOL = "CCCCCO"


@pytest.fixture
def pentanol():
    atoms, mol = get_initial_structure(_PENTANOL, seed=1)
    atoms.rattle(0.05, seed=3)  # off the MMFF minimum, so there is work to do
    return atoms, mol


def _max_force(atoms) -> float:
    return float(np.linalg.norm(atoms.get_forces(), axis=1).max())


@pytest.fixture
def spies():
    """(L-BFGS, TRIC.run) spies that still run the real optimizers."""
    with (
        patch.object(assess, "LBFGS", wraps=assess.LBFGS) as lbfgs,
        patch.object(
            TRICOptimizer, "run", autospec=True, side_effect=TRICOptimizer.run
        ) as tric_run,
    ):
        yield lbfgs, tric_run


def test_tight_optimizer_choice_validated():
    with pytest.raises(ValueError, match="tight_optimizer must be one of"):
        RunOptions(tight_optimizer="bfgs")


def test_tric_is_the_default_everywhere():
    """The run option, the scope and an unscoped relax_structure call all use TRIC."""
    assert DEFAULT_TIGHT_OPTIMIZER == "tric"
    assert RunOptions().tight_optimizer == "tric"
    with tight_relaxation() as log:
        assert log.optimizer == "tric"


def test_unscoped_tight_relaxation_uses_tric(pentanol):
    atoms, mol = pentanol
    calc = RDKitMMFFCalculator(mol)
    with patch("bouquet.tric.TRICOptimizer.run", autospec=True, side_effect=RuntimeError) as run:
        _, relaxed = relax_structure(atoms.copy(), calc, calc, steps=None)
    assert run.called  # TRIC tried first; L-BFGS then finished
    assert _max_force(relaxed) < TIGHT_FMAX


def test_tight_relaxations_are_logged_only_inside_the_scope(pentanol, spies):
    atoms, mol = pentanol
    lbfgs, tric_run = spies
    calc = RDKitMMFFCalculator(mol)
    assert current_tight_log() is None
    with tight_relaxation("lbfgs") as log:
        relax_structure(atoms.copy(), calc, calc, steps=10)  # search relaxation: not logged
        assert log.count == 0
        _, relaxed = relax_structure(atoms.copy(), calc, calc, steps=None)
        assert log.count == 1 and log.seconds > 0 and log.fallbacks == 0
    assert current_tight_log() is None
    assert lbfgs.called and not tric_run.called  # the override picked the path
    assert _max_force(relaxed) < TIGHT_FMAX


def test_tric_failure_is_finished_by_lbfgs(pentanol):
    atoms, mol = pentanol
    calc = RDKitMMFFCalculator(mol)

    def broken(*args, **kwargs):
        raise RuntimeError("coordinate setup failed")

    with patch("bouquet.tric.TRICOptimizer", broken), tight_relaxation("tric") as log:
        energy, relaxed = relax_structure(atoms.copy(), calc, calc, steps=None)
    assert log.fallbacks == 1 and log.count == 1
    assert np.isfinite(energy)
    assert _max_force(relaxed) < TIGHT_FMAX


@pytest.mark.parametrize("optimizer", ["tric", "lbfgs"])
def test_tight_optimizers_hold_fixinternals_pins(pentanol, optimizer):
    atoms, mol = pentanol
    calc = RDKitMMFFCalculator(mol)
    dihedrals = detect_dihedrals(mol)
    targets = dihedral_angles(atoms, dihedrals) + 15.0  # pin away from the current value
    atoms = atoms.copy()
    atoms.set_constraint(
        FixInternals(dihedrals_deg=[(t, d.chain) for t, d in zip(targets, dihedrals)])
    )
    with tight_relaxation(optimizer) as log:
        _, relaxed = relax_structure(atoms, calc, calc, steps=None)
    assert log.fallbacks == 0
    drift = np.abs((dihedral_angles(relaxed, dihedrals) - targets + 180.0) % 360.0 - 180.0)
    assert drift.max() < 1e-4


@pytest.mark.parametrize("optimizer", ["tric", "lbfgs"])
def test_run_reports_tight_relaxations(tmp_path, pentanol, optimizer, spies):
    atoms, mol = pentanol
    lbfgs, tric_run = spies
    calc = RDKitMMFFCalculator(mol)
    run_optimization(
        atoms,
        detect_dihedrals(mol, drop_h_c3=True),
        n_steps=3,
        calc=calc,
        relax_calc=calc,
        init_steps=3,
        out_dir=tmp_path,
        seed=1,
        mol=mol,
        opts=RunOptions(
            tight_optimizer=optimizer, ring_grafts=0, acq_num_restarts=4, acq_raw_samples=4
        ),
    )
    tight = json.loads((tmp_path / "result.json").read_text())["tight_relax"]
    assert tight["optimizer"] == optimizer
    # At least the final relaxation's pinned and released stages (plus any polish).
    assert tight["count"] >= 2 and tight["seconds"] > 0 and tight["fallbacks"] == 0
    assert current_tight_log() is None
    assert lbfgs.called == (optimizer == "lbfgs")
    assert tric_run.called == (optimizer == "tric")
