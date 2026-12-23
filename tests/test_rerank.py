"""Final re-rank: tight-relax the low-energy distinct search points, keep the lowest."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase.optimize import LBFGS

from bouquet import solver
from bouquet.calc_rdkit import RDKitMMFFCalculator
from bouquet.config import KCAL_TO_EV, RERANK_MIN_CAP, RunOptions
from bouquet.solver import _rerank_distinct_minima, run_optimization, select_rerank_indices
from bouquet.structure import get_initial_structure
from bouquet.topology import detect_dihedrals


def test_select_window_distinct_and_cap():
    periods = np.array([360.0, 360.0])
    energies = np.array([0.30, 0.00, 0.01, 0.05, 0.50])
    coords = np.array(
        [
            [60.0, 180.0],  # 0: distinct, inside a 0.4 eV window
            [180.0, 180.0],  # 1: incumbent
            [182.0, 179.0],  # 2: same basin as the incumbent -> dropped
            [300.0, 180.0],  # 3: distinct
            [60.0, 60.0],  # 4: outside the window
        ]
    )
    picked, n_distinct = select_rerank_indices(energies, coords, periods, 0.4, max_keep=10)
    assert picked == [1, 3, 0]  # incumbent first, then by energy; duplicate dropped
    assert n_distinct == 3
    capped, n_distinct = select_rerank_indices(energies, coords, periods, 0.4, max_keep=2)
    assert capped == [1, 3] and n_distinct == 3  # the cap does not change the count
    assert select_rerank_indices(energies[:0], coords[:0], periods, 0.4, 10) == ([], 0)


def test_auto_cap_is_max_of_floor_and_d():
    opts = RunOptions()
    assert opts.resolve_rerank_max(3) == RERANK_MIN_CAP
    assert opts.resolve_rerank_max(25) == 25
    assert RunOptions(rerank_max=4).resolve_rerank_max(25) == 4
    with pytest.raises(ValueError):
        RunOptions(rerank_window_kcal=-1.0)


def _butane_state(recorded_eV):
    """A minimal stand-in for OptimizationState holding gauche and anti butane, with
    the given RECORDED (quick-relax) energies -- deliberately misranked."""
    atoms, mol = get_initial_structure("CCCC", seed=1)
    dihs = detect_dihedrals(mol, drop_h_c3=True)
    assert len(dihs) == 1
    calc = RDKitMMFFCalculator(mol)
    conformers = []
    for phi in (60.0, 180.0):
        a = atoms.copy()
        a.set_dihedral(*dihs[0].chain, phi, indices=sorted(dihs[0].group))
        conformers.append(a)
    energies = torch.tensor(recorded_eV, dtype=torch.float64)
    state = SimpleNamespace(
        opts=RunOptions(),
        start_energy=0.0,
        observed_energies=energies,
        observed_coords=torch.tensor([[60.0], [180.0]], dtype=torch.float64),
        observed_atoms=conformers,
        valid_indices=lambda: torch.arange(len(energies)),
        log_structure=lambda *args: None,
        rerank=None,
    )
    return state, dihs, calc


def _tight(atoms, calc):
    a = atoms.copy()
    a.calc = calc
    LBFGS(a, logfile=None).run(fmax=1e-3, steps=500)
    return a, a.get_potential_energy()


def test_rerank_recovers_a_misranked_minimum():
    # Gauche is RECORDED lowest (as a quick pinned relaxation can misrank a fold), so
    # the final relaxation released gauche; anti is the true tight minimum.
    state, dihs, calc = _butane_state([0.0, 0.02])
    gauche, e_gauche = _tight(state.observed_atoms[0], calc)
    _, e_anti = _tight(state.observed_atoms[1], calc)
    assert e_anti < e_gauche - 0.1 * KCAL_TO_EV

    best, best_e_e0 = _rerank_distinct_minima(gauche, e_gauche, state, dihs, calc, calc)
    assert best_e_e0 == pytest.approx(e_anti, abs=1e-4)
    assert abs(best.get_dihedral(*dihs[0].chain) - 180.0) < 15.0
    rr = state.rerank
    assert rr["winner_rank"] == 2 and rr["n_relaxed"] == 1 and rr["n_rejected"] == 0
    assert rr["gain_kcal"] == pytest.approx((e_gauche - e_anti) / KCAL_TO_EV, abs=1e-3)
    assert [c["rank"] for c in rr["candidates"]] == [1, 2]


def test_rerank_window_excludes_far_points_and_zero_disables():
    # Anti recorded 5 kcal/mol above gauche: outside the 2 kcal/mol window.
    state, dihs, calc = _butane_state([0.0, 5.0 * KCAL_TO_EV])
    gauche, e_gauche = _tight(state.observed_atoms[0], calc)
    _, e = _rerank_distinct_minima(gauche, e_gauche, state, dihs, calc, calc)
    assert e == pytest.approx(e_gauche)
    assert state.rerank["winner_rank"] == 1 and state.rerank["n_relaxed"] == 0

    state, dihs, calc = _butane_state([0.0, 0.02])
    state.opts = RunOptions(rerank_window_kcal=0.0)
    _, e = _rerank_distinct_minima(gauche, e_gauche, state, dihs, calc, calc)
    assert e == pytest.approx(e_gauche) and state.rerank is None


def _run(out_dir, **opts):
    out_dir.mkdir()
    atoms, mol = get_initial_structure("CCCCO", seed=1)
    calc = RDKitMMFFCalculator(mol)
    final = run_optimization(
        atoms,
        detect_dihedrals(mol),
        n_steps=4,
        calc=calc,
        relax_calc=calc,
        init_steps=4,
        out_dir=out_dir,
        seed=1,
        mol=mol,
        opts=RunOptions(rotamer_polish=False, **opts),
    )
    return final, json.loads((out_dir / "result.json").read_text())


def test_result_json_reports_rerank_and_never_raises_the_energy(tmp_path):
    _, on = _run(tmp_path / "on")
    _, off = _run(tmp_path / "off", rerank_window_kcal=0.0)
    assert "rerank" not in off
    rr = on["rerank"]
    assert rr["window_kcal"] == 2.0 and rr["cap"] == RERANK_MIN_CAP
    assert rr["n_relaxed"] == len(rr["candidates"]) - 1 <= rr["cap"] - 1
    assert rr["winner_rank"] >= 1 and rr["gain_kcal"] >= 0.0
    assert 0.0 <= rr["seconds"] <= on["wall_s"]
    # The search is identical (the re-rank runs after it), so the re-ranked final
    # energy can only match or beat the incumbent's.
    assert on["n_calls"] == off["n_calls"]
    assert on["final_energy_eV"] <= off["final_energy_eV"] + 1e-6


@pytest.mark.parametrize(
    ("winner", "graft", "polish", "polished", "kept", "final"),
    [
        # The re-rank found nothing lower: one structure, polished once.
        (None, None, True, ["incumbent"], None, -2.0),
        # The winner stays lower after polishing.
        (-1.8, None, True, ["winner", "incumbent"], "winner", -2.8),
        # The winner starts lower but the incumbent polishes further down.
        (-1.2, None, True, ["winner", "incumbent"], "incumbent", -2.0),
        # A graft below the winner replaces both.
        (-1.8, -3.0, True, ["graft"], "graft", -3.0),
        # A graft between them only replaces the incumbent.
        (-1.8, -1.5, True, ["winner", "graft"], "winner", -2.8),
        # No polish: the lower start is the answer.
        (-1.2, None, False, [], "winner", -1.2),
    ],
)
def test_finish_polishes_both_structures_and_keeps_the_lower(
    monkeypatch, caplog, winner, graft, polish, polished, kept, final
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _bench.logparse import parse_log_output

    # Atoms are stand-in labels; each stage reports a fixed energy (eV).
    drop = {"incumbent": 1.0, "winner": 1.0 if winner == -1.8 else 0.1, "graft": 0.0}
    seen = []
    state = SimpleNamespace(
        opts=RunOptions(rotamer_polish=polish), start_energy=-100.0, rerank={"winner_rank": 1}
    )

    def fake_polish(atoms, e, *args):
        seen.append(atoms)
        e -= drop[atoms]
        solver.logger.info(f"Rotamer polish: done. E: {e - 100.0}. E-E0: {e}")
        return atoms, e

    monkeypatch.setattr(solver, "_perform_final_relaxation", lambda *a: ("incumbent", -1.0))
    monkeypatch.setattr(
        solver,
        "_rerank_distinct_minima",
        lambda atoms, e, *a: (atoms, e) if winner is None else ("winner", winner),
    )
    monkeypatch.setattr(solver, "evaluate_ring_grafts", lambda *a: ("graft", graft))
    monkeypatch.setattr(solver, "_rotamer_polish", fake_polish)

    # The CLI's logging setup turns propagation off, which would hide records from caplog.
    monkeypatch.setattr(logging.getLogger("bouquet"), "propagate", True)
    with caplog.at_level("INFO", logger="bouquet.solver"):
        atoms, e = solver._finish_single_best(
            state, [], None, None, mol=None, ring_grafts=[] if graft is None else ["g"]
        )
    assert e == pytest.approx(final) and seen == polished
    assert state.rerank.get("kept") == kept
    if polished or kept:
        # Log parsers read the LAST energy record as the final energy, which must be
        # the kept structure's, not that of whichever was polished last.
        parsed = parse_log_output(caplog.text)
        assert parsed["e_e0_unconstrained"] == pytest.approx(final)
