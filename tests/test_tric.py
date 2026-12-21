"""Tests for bouquet.tric, the pure NumPy/SciPy TRIC tight-relaxation minimizer."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import molecule
from ase.constraints import FixInternals
from ase.optimize import LBFGS

from bouquet import tric
from bouquet.calc_rdkit import RDKitMMFFCalculator
from bouquet.geometry import dihedrals_and_jacobian
from bouquet.structure import get_initial_structure


def _structure(smiles: str, seed: int = 1):
    atoms, mol = get_initial_structure(smiles, seed=seed)
    return atoms, mol


def _bend(atoms, i: int, j: int, k: int, deg: float, moving: list[int]):
    """Set the i-j-k angle by rotating the ``moving`` atoms (k's side) about j."""
    atoms.positions[k] += [0.05, 0.03, 0.0]  # an exactly linear angle has no rotation axis
    atoms.set_angle(i, j, k, deg, mask=[a in moving for a in range(len(atoms))])
    return atoms


def _two_waters():
    a = molecule("H2O")
    b = molecule("H2O")
    b.translate((3.5, 0.4, 0.3))
    return a + b


def _fd_B(ic: tric.InternalCoords, pos: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Central finite-difference Wilson B (M, 3N), dihedral differences wrapped."""
    flat = pos.ravel()
    B = np.empty((ic.nprim, flat.size))
    for c in range(flat.size):
        xp, xm = flat.copy(), flat.copy()
        xp[c] += h
        xm[c] -= h
        dq = ic.diff_q(ic.calc_q(xp.reshape(-1, 3)), ic.calc_q(xm.reshape(-1, 3)))
        B[:, c] = dq / (2 * h)
    return B


# ---------------------------------------------------------------------------
# Coordinates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["pentanol", "butynoic", "two_waters"])
def test_B_matrix_matches_finite_differences(case):
    """Every primitive type: bonds, bends, linear pairs, (bridged) dihedrals, TRIC."""
    if case == "two_waters":
        atoms = _two_waters()
    else:
        atoms, _ = _structure({"pentanol": "CCCCCO", "butynoic": "CC#CC(=O)O"}[case])
    pos = atoms.positions / tric.BOHR
    ic = tric.InternalCoords(pos, atoms.numbers)
    if case == "butynoic":
        assert ic.nl > 0 and ic.dihedral_bridged.any()
    if case == "two_waters":
        assert ic.use_tric and ic.nt_trans == 6 and ic.nt_rot == 6
    x = pos + 0.02 * np.random.default_rng(0).standard_normal(pos.shape)
    q, B = ic.calc_q_and_B(x)
    np.testing.assert_allclose(q, ic.calc_q(x), atol=1e-12)
    np.testing.assert_allclose(B, _fd_B(ic, x), atol=2e-6)


def test_dihedral_sign_matches_ase():
    atoms, _ = _structure("CCCCCO")
    ic = tric.InternalCoords(atoms.positions / tric.BOHR, atoms.numbers)
    vals, _ = dihedrals_and_jacobian(atoms.positions / tric.BOHR, ic.dihedrals, False)
    ase_vals = [atoms.get_dihedral(*d) for d in ic.dihedrals]
    diff = (np.degrees(vals) - ase_vals + 180.0) % 360.0 - 180.0
    assert np.abs(diff).max() < 1e-8


def test_pins_share_rows_with_matching_dihedrals():
    """A pin given in reverse order is the same dihedral, not a new row."""
    atoms, _ = _structure("CCCCCO")
    pos = atoms.positions / tric.BOHR
    plain = tric.InternalCoords(pos, atoms.numbers)
    chain = tuple(int(i) for i in plain.dihedrals[2])
    pinned = tric.InternalCoords(pos, atoms.numbers, pinned_dihedrals=[(60.0, chain[::-1])])
    assert pinned.nd == plain.nd
    assert tuple(pinned.dihedrals[pinned.constrained_local_idx[0]]) in (chain, chain[::-1])


def test_enforce_constraints_restores_pins():
    atoms, _ = _structure("CCCCCO")
    pos = atoms.positions / tric.BOHR
    ic0 = tric.InternalCoords(pos, atoms.numbers)
    chains = [tuple(int(i) for i in ic0.dihedrals[k]) for k in (0, 5)]
    targets = [atoms.get_dihedral(*c) + 20.0 for c in chains]
    ic = tric.InternalCoords(pos, atoms.numbers, pinned_dihedrals=list(zip(targets, chains)))
    x, ok = tric.TRICOptimizer._enforce_constraints(ic, pos)
    assert ok
    vals, _ = ic.calc_constrained_q_and_B(x)
    drift = (np.degrees(vals) - targets + 180.0) % 360.0 - 180.0
    assert np.abs(drift).max() < 1e-8


# ---------------------------------------------------------------------------
# Linear algebra
# ---------------------------------------------------------------------------


def test_primitive_hessian_matches_dense_bfgs():
    rng = np.random.default_rng(1)
    M = 60
    d = rng.uniform(0.05, 1.0, M)
    dense = np.diag(d)
    lowrank = tric._PrimitiveHessian(d.copy())
    A = rng.standard_normal((M, M))
    H_true = A @ A.T / M + np.eye(M)
    for _ in range(40):  # more updates than the initial buffer holds
        s = 0.1 * rng.standard_normal(M)
        y = H_true @ s
        Hs = dense @ s
        dense = dense + np.outer(y, y) / (s @ y) - np.outer(Hs, Hs) / (s @ Hs)
        lowrank.update(s, y)
    U = np.linalg.qr(rng.standard_normal((M, 25)))[0]
    np.testing.assert_allclose(lowrank.project(U), U.T @ dense @ U, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(lowrank.matvec(s), dense @ s, rtol=1e-10, atol=1e-12)


def test_damped_update_keeps_hessian_positive_definite():
    rng = np.random.default_rng(2)
    H = tric._PrimitiveHessian(np.full(20, 0.5))
    for _ in range(30):
        s = rng.standard_normal(20)
        H.update(s, -s)  # negative curvature: plain BFGS would lose definiteness
    assert np.linalg.eigvalsh(H.project(np.eye(20))).min() > 0


@pytest.mark.parametrize("pinned", [False, True])
def test_gram_least_squares_matches_pseudoinverse(pinned):
    atoms, _ = _structure("CCCCCO")
    pos = atoms.positions / tric.BOHR
    pins = None
    if pinned:
        ic0 = tric.InternalCoords(pos, atoms.numbers)
        pins = [(atoms.get_dihedral(*ic0.dihedrals[k]), tuple(ic0.dihedrals[k])) for k in (0, 5)]
    ic = tric.InternalCoords(pos, atoms.numbers, pinned_dihedrals=pins)
    _, B = ic.calc_q_and_B(pos)
    B = tric.TRICOptimizer._project_out_pins(ic, B)[0]
    solve_ref, err_ref = tric._lstsq_from_subspace(*tric._subspace_from_B(B))
    solve, err = tric._lstsq_from_gram(B)
    r = 0.01 * np.random.default_rng(3).standard_normal(ic.nprim)
    np.testing.assert_allclose(solve(r), solve_ref(r), rtol=1e-3, atol=1e-8)
    assert err(r) == pytest.approx(err_ref(r), rel=1e-5)


@pytest.mark.parametrize("g0", [0.0, 0.5e-12, -0.5e-12])
def test_hard_case_step_fills_exactly_the_trust_radius(g0):
    """Negative curvature with (almost) no gradient along it: the step spends the
    radius left after the other components on the lowest mode, downhill in g."""
    evals, evecs = np.array([-1.0, 1.0, 2.0]), np.eye(3)
    trust = 0.4
    g = np.array([g0 * trust, 0.1, 0.05])
    step, dE = tric._trust_region_step(evals, evecs, g, trust)
    assert np.linalg.norm(step) == pytest.approx(trust, rel=1e-9)
    assert dE < 0.0
    if g0:
        assert np.sign(step[0]) == -np.sign(g0)


def test_ring_of_linear_atoms_does_not_hang():
    """A closed chain of linear centers (cyclo[30]carbon) has no ends to bridge."""
    n = 30
    radius = 1.28 / (2.0 * np.sin(np.pi / n))
    phi = 2.0 * np.pi * np.arange(n) / n
    pos = np.column_stack([radius * np.cos(phi), radius * np.sin(phi), np.zeros(n)])
    ic = tric.InternalCoords(pos / tric.BOHR, np.full(n, 6))
    assert ic.nl == n and not ic.dihedral_bridged.any()


def test_reduced_model_matches_eigen_trust_step():
    rng = np.random.default_rng(4)
    n = 30
    for trial in range(100):
        Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
        evals = rng.uniform(-0.2 if trial % 3 == 0 else 0.01, 1.0, n)  # some indefinite
        H = (Q * evals) @ Q.T
        g = rng.standard_normal(n) * 10 ** rng.uniform(-4, 0)
        trust = 10 ** rng.uniform(-2, 0)
        e, v = np.linalg.eigh(H)
        s_ref, dE_ref = tric._trust_region_step(e, v, v.T @ g, trust)
        s, dE = tric._ReducedModel(H, g).step(trust)
        np.testing.assert_allclose(s, s_ref, rtol=1e-6, atol=1e-10)
        assert dE == pytest.approx(dE_ref, rel=1e-6, abs=1e-14)
        assert np.linalg.norm(s) <= trust * (1 + 1e-8)
        assert dE <= 0.0


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------


class _Counting(RDKitMMFFCalculator):
    calls = 0

    def calculate(self, *args, **kwargs):
        type(self).calls += 1
        super().calculate(*args, **kwargs)


def _max_force(atoms) -> float:
    return float(np.linalg.norm(atoms.get_forces(), axis=1).max())


def test_minimizes_to_the_lbfgs_minimum():
    atoms, mol = _structure("CCCCCO")
    atoms.rattle(0.05, seed=3)
    ref = atoms.copy()
    ref.calc = RDKitMMFFCalculator(mol)
    LBFGS(ref, logfile=None).run(fmax=1e-3, steps=500)

    atoms.calc = RDKitMMFFCalculator(mol)
    assert tric.TRICOptimizer(atoms).run(fmax=1e-3, steps=500)
    assert _max_force(atoms) < 1e-3
    assert atoms.get_potential_energy() == pytest.approx(ref.get_potential_energy(), abs=1e-4)


def test_steps_count_force_calls():
    atoms, mol = _structure("CCCCCO")
    atoms.rattle(0.05, seed=3)
    atoms.calc = _Counting(mol)
    _Counting.calls = 0
    opt = tric.TRICOptimizer(atoms)
    assert not opt.run(fmax=1e-3, steps=3)
    assert opt.nsteps == 3
    assert _Counting.calls == opt.nsteps + 1  # plus the starting point; forces bring energy


def test_already_converged_takes_no_steps():
    atoms, mol = _structure("CCCCCO")
    atoms.calc = RDKitMMFFCalculator(mol)
    LBFGS(atoms, logfile=None).run(fmax=1e-4, steps=500)
    opt = tric.TRICOptimizer(atoms)
    assert opt.run(fmax=1e-3) and opt.nsteps == 0


def test_bend_turning_linear_rebuilds_coordinates(monkeypatch):
    """A C-C#N bend starting at 150 deg straightens past the linear cutoff: the
    coordinates are rebuilt (it becomes a linear pair) and the run still converges."""
    atoms, mol = _structure("CC#N")
    _bend(atoms, 0, 1, 2, 150.0, moving=[2])
    atoms.calc = RDKitMMFFCalculator(mol)
    builds = []
    real = tric.InternalCoords

    def counting(*args, **kwargs):
        ic = real(*args, **kwargs)
        builds.append(ic.nl)
        return ic

    monkeypatch.setattr(tric, "InternalCoords", counting)
    assert tric.TRICOptimizer(atoms).run(fmax=1e-3, steps=200)
    assert len(builds) >= 2 and builds[0] == 0 and builds[-1] == 1
    assert atoms.get_angle(0, 1, 2) > 175.0


def test_fragments_relax_with_tric_coordinates():
    atoms, mol = _structure("O.O", seed=2)
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "O"]
    second = [heavy[1]] + [n.GetIdx() for n in mol.GetAtomWithIdx(heavy[1]).GetNeighbors()]
    atoms.positions[second] += atoms.positions[heavy[0]] - atoms.positions[heavy[1]] + (3.0, 0, 0)
    assert tric.InternalCoords(atoms.positions / tric.BOHR, atoms.numbers).use_tric
    atoms.calc = RDKitMMFFCalculator(mol)
    assert tric.TRICOptimizer(atoms).run(fmax=1e-3, steps=500)
    assert _max_force(atoms) < 1e-3


def test_holds_pins_through_a_run():
    atoms, mol = _structure("CCCCCO")
    ic = tric.InternalCoords(atoms.positions / tric.BOHR, atoms.numbers)
    chains = [[int(i) for i in ic.dihedrals[k]] for k in (0, 5)]
    targets = [atoms.get_dihedral(*c) + 25.0 for c in chains]
    atoms.set_constraint(FixInternals(dihedrals_deg=list(zip(targets, chains))))
    atoms.calc = RDKitMMFFCalculator(mol)
    assert tric.TRICOptimizer(atoms).run(fmax=1e-3, steps=500)
    drift = [(atoms.get_dihedral(*c) - t + 180.0) % 360.0 - 180.0 for c, t in zip(chains, targets)]
    assert np.abs(drift).max() < 1e-6


def test_unreachable_pins_raise_and_leave_the_input_geometry():
    atoms, mol = _structure("CCCCCO")
    ic = tric.InternalCoords(atoms.positions / tric.BOHR, atoms.numbers)
    chain = [int(i) for i in ic.dihedrals[0]]
    atoms.set_constraint(FixInternals(dihedrals_deg=[(60.0, chain), (90.0, chain)]))
    atoms.calc = RDKitMMFFCalculator(mol)
    start = atoms.positions.copy()
    with pytest.raises(RuntimeError, match="pins"):
        tric.TRICOptimizer(atoms).run(fmax=1e-3, steps=50)
    assert np.array_equal(atoms.positions, start)


@pytest.mark.parametrize("fail_at", [2, 5])
def test_failed_evaluation_restores_the_last_accepted_geometry(fail_at):
    """A calculator that raises after the starting point was evaluated: the atoms go
    back to a geometry TRIC accepted, never the trial that failed."""
    atoms, mol = _structure("CCCCCO")
    atoms.rattle(0.05, seed=3)
    start = atoms.positions.copy()
    seen = []

    class Failing(RDKitMMFFCalculator):
        def calculate(self, atoms=None, *args, **kwargs):
            seen.append(atoms.positions.copy())
            if len(seen) == fail_at:
                raise RuntimeError("SCF did not converge")
            super().calculate(atoms, *args, **kwargs)

    atoms.calc = Failing(mol)
    with pytest.raises(RuntimeError, match="SCF"):
        tric.TRICOptimizer(atoms).run(fmax=1e-3, steps=50)
    assert len(seen) == fail_at
    assert not np.array_equal(atoms.positions, seen[-1])
    assert any(np.array_equal(atoms.positions, x) for x in seen[:-1])
    if fail_at == 2:  # only the start was evaluated (round-tripped through Bohr)
        assert np.allclose(atoms.positions, start, rtol=0.0, atol=1e-12)
