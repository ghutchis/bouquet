"""The collective-move path must carry the same guards as an ordinary BO step.

This is a regression suite for a real gap: the clash feasibility region, the
bond-formation species guard and the calculator reset were wired into
``evaluation.evaluate_point`` (BO steps and initial guesses) but NOT into the
low-mode / category moves. Those moves are a committed geometry change followed
by an UNCONSTRAINED relaxation -- the step with the most freedom to collapse --
and low-mode auto-enables at high d, so the hole opened exactly where it did the
most damage: two d=12 molecules in the kernel A/B collapsed mid-run and stayed
collapsed in every arm, reporting energies near -6000 kcal/mol.
"""

import numpy as np
import pytest
from ase import Atoms

from bouquet.config import RELAX_FAILURE_ENERGY_EV, RunOptions
from bouquet.evaluation import GuardStats
from bouquet.solver_moves import CategoryState, _collective_clash_reject, _collective_result
from bouquet.topology import DihedralInfo


class _State:
    """Minimal stand-in for OptimizationState's guard-related fields."""

    def __init__(self, **kw):
        self.clash_feasibility = None
        self.required_bonds = None
        self.check_bond_forms = True
        self.check_bond_breaks = False
        self.guard_stats = GuardStats()
        self.__dict__.update(kw)


class _SpyCalc:
    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1


@pytest.fixture
def chain():
    """A short carbon chain with one dihedral, and its reference bond set."""
    from bouquet.topology import geometry_bond_set

    atoms = Atoms("CCCC", positions=[[0, 0, 0], [1.5, 0, 0], [2.2, 1.3, 0], [3.7, 1.3, 0]])
    dihedrals = [DihedralInfo(chain=(0, 1, 2, 3), group={3})]
    return atoms, dihedrals, geometry_bond_set(atoms)


class TestClashPreScreen:
    def test_rejects_an_infeasible_proposal(self):
        state = _State(clash_feasibility=lambda a: np.zeros(len(np.atleast_2d(a)), bool))
        assert _collective_clash_reject(state, np.array([10.0, 20.0]))
        assert state.guard_stats.collective_clash_rejects == 1

    def test_accepts_a_feasible_proposal(self):
        state = _State(clash_feasibility=lambda a: np.ones(len(np.atleast_2d(a)), bool))
        assert not _collective_clash_reject(state, np.array([10.0, 20.0]))
        assert state.guard_stats.collective_clash_rejects == 0

    def test_no_constraint_configured_is_a_no_op(self):
        state = _State(clash_feasibility=None)
        assert not _collective_clash_reject(state, np.array([10.0, 20.0]))

    def test_screens_on_the_anchor_geometry(self, chain):
        """The screen must judge the geometry the move is applied to (the
        incumbent), not the start structure the shared region was built from."""
        from bouquet.clash import TorsionFeasibility, TorsionGeometry

        atoms, dihedrals, _ = chain

        class _Detector:
            threshold = 0.5
            seen = None

            def min_ratio_batch(self, positions):
                self.seen = np.array(positions)
                return np.ones(len(positions))

        det = _Detector()
        state = _State(clash_feasibility=TorsionFeasibility(TorsionGeometry(atoms, dihedrals), det))
        anchor = atoms.copy()
        anchor.positions += 10.0  # distinguishable from the start structure
        assert not _collective_clash_reject(state, np.array([60.0]), anchor, dihedrals)
        # Atom 0 is not rotated by the dihedral, so it shows which geometry was built.
        np.testing.assert_allclose(det.seen[0][0], anchor.positions[0])

    def test_screens_the_proposal_as_a_single_batch_row(self):
        """The feasibility callable takes (n_candidates, n_dihedrals)."""
        seen = {}

        def feas(a):
            seen["shape"] = np.atleast_2d(a).shape
            return np.ones(len(np.atleast_2d(a)), bool)

        _collective_clash_reject(_State(clash_feasibility=feas), np.array([1.0, 2.0, 3.0]))
        assert seen["shape"] == (1, 3)


class TestSpeciesGuardOnCollectiveResult:
    def test_rejects_a_collapsed_geometry_by_default(self, chain):
        _atoms, dihedrals, reference = chain
        collapsed = Atoms("CCCC", positions=[[0, 0, 0], [1.5, 0, 0], [0.8, 0.7, 0], [1.4, 1.0, 0]])
        state = _State(required_bonds=reference)
        assert _collective_result(state, collapsed, -5.0, dihedrals) is None
        assert state.guard_stats.bond_forms == 1

    def test_accepts_an_intact_geometry(self, chain):
        atoms, dihedrals, reference = chain
        state = _State(required_bonds=reference)
        out = _collective_result(state, atoms, -5.0, dihedrals)
        assert out is not None
        coords, got, energy = out
        assert energy == -5.0 and len(coords) == 1
        assert state.guard_stats.bond_forms == 0

    @pytest.mark.parametrize("energy", [RELAX_FAILURE_ENERGY_EV, float("nan")])
    def test_rejects_a_failed_relaxation(self, chain, energy):
        """A failed relax is a failed move (BO fallback), never a committed point,
        and the calculators are reset."""
        atoms, dihedrals, reference = chain
        spy = _SpyCalc()
        state = _State(required_bonds=reference)
        assert _collective_result(state, atoms, energy, dihedrals, spy) is None
        assert spy.resets == 1

    def test_bond_breaking_stays_opt_in(self, chain):
        """Matches the BO path: formation is default-on, breaking needs --retain-bonds."""
        atoms, dihedrals, reference = chain
        broken = Atoms("CCCC", positions=[[0, 0, 0], [1.5, 0, 0], [2.2, 1.3, 0], [9.0, 9.0, 9.0]])
        assert (
            _collective_result(_State(required_bonds=reference), broken, -5.0, dihedrals)
            is not None
        )
        state = _State(required_bonds=reference, check_bond_breaks=True)
        assert _collective_result(state, broken, -5.0, dihedrals) is None
        assert state.guard_stats.bond_breaks == 1


class TestCalculatorResetOnCollectiveRejection:
    def test_resets_when_the_geometry_is_rejected(self, chain):
        _atoms, dihedrals, reference = chain
        collapsed = Atoms("CCCC", positions=[[0, 0, 0], [1.5, 0, 0], [0.8, 0.7, 0], [1.4, 1.0, 0]])
        calc, relax = _SpyCalc(), _SpyCalc()
        _collective_result(
            _State(required_bonds=reference), collapsed, -5.0, dihedrals, calc, relax
        )
        assert calc.resets == 1 and relax.resets == 1

    def test_resets_on_a_failed_evaluation(self, chain):
        atoms, dihedrals, reference = chain
        calc = _SpyCalc()
        _collective_result(
            _State(required_bonds=reference), atoms, RELAX_FAILURE_ENERGY_EV, dihedrals, calc
        )
        assert calc.resets == 1

    def test_does_not_reset_on_a_good_move(self, chain):
        atoms, dihedrals, reference = chain
        calc = _SpyCalc()
        _collective_result(_State(required_bonds=reference), atoms, -5.0, dihedrals, calc)
        assert calc.resets == 0, "resetting on the good path throws away the SCF restart"


class TestEveryCollectiveMoveIsGuarded:
    def test_no_move_reaches_the_calculator_without_the_screen(self):
        """A new collective move must not be able to skip the guards.

        Both move functions have to route through _collective_clash_reject before
        _collective_kick_relax, and through _collective_result afterwards. Checked
        on the source so an added move that calls _collective_kick_relax directly
        fails here rather than silently reopening the hole.
        """
        import inspect

        from bouquet import solver_moves

        for name in ("low_mode_move", "category_move"):
            src = inspect.getsource(getattr(solver_moves, name))
            assert "_collective_kick_relax" in src, f"{name} changed shape"
            assert "_collective_clash_reject" in src, f"{name} skips the clash screen"
            assert "_collective_result" in src, f"{name} skips the species guard"

    def test_category_move_does_not_record_collapsed_energy_in_reduced_gp(self, chain, monkeypatch):
        """A species-guard-rejected collapse must record the failure sentinel in category.Y,
        not its bogus huge negative energy."""
        import torch

        from bouquet import solver_moves

        atoms, dihedrals, reference = chain
        collapsed = Atoms(
            "CCCC",
            positions=[[0, 0, 0], [1.5, 0, 0], [0.8, 0.7, 0], [1.4, 1.0, 0]],
        )
        state = _State(
            required_bonds=reference,
            category=CategoryState(groups=[[0]]),
            opts=RunOptions(category_min_moves=6),
            prior_module=None,
            observed_atoms=[atoms],
            incumbent_atoms=atoms,
            observed_energies=torch.tensor([0.0], dtype=torch.float64),
            observed_coords=torch.tensor([[180.0]], dtype=torch.float64),
            start_energy=-10.0,
        )
        monkeypatch.setattr(
            solver_moves, "_collective_kick_relax", lambda *a, **kw: (-5000.0, collapsed)
        )
        out = solver_moves.category_move(
            state, dihedrals, _SpyCalc(), _SpyCalc(), np.random.default_rng(0)
        )
        assert out is None
        assert len(state.category.Y) == 1
        assert state.category.Y[0] == pytest.approx(RELAX_FAILURE_ENERGY_EV - state.start_energy)


@pytest.mark.parametrize("bad", [float("nan"), float("-inf"), float("inf")])
@pytest.mark.parametrize("use_gradients", [False, True])
def test_evaluate_point_stores_nonfinite_energy_as_failure(monkeypatch, bad, use_gradients):
    """A non-finite energy (e.g. a NaN guard energy that skips relaxation) must come
    back as the finite failure sentinel with no gradient, and reset the calculators,
    so it can never reach observed_energies or the GP."""
    import bouquet.evaluation as evaluation

    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    grad = np.array([float("nan")])
    monkeypatch.setattr(evaluation, "evaluate_energy", lambda *a, **k: (bad, atoms))
    monkeypatch.setattr(
        evaluation, "evaluate_energy_with_gradient", lambda *a, **k: (bad, atoms, grad)
    )
    state = _State(start_atoms=atoms, use_gradients=use_gradients)
    calc, relax_calc = _SpyCalc(), _SpyCalc()
    energy, _, gradient = evaluation.evaluate_point(
        state, np.zeros(1), [], calc, relax_calc, relax=True
    )
    assert energy == RELAX_FAILURE_ENERGY_EV
    assert gradient is None
    assert calc.resets == 1 and relax_calc.resets == 1
