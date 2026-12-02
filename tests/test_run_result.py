"""out_dir/result.json: the machine-readable run summary benchmarks read instead of logs."""

from __future__ import annotations

import json

import pytest

from bouquet.calc_rdkit import RDKitMMFFCalculator
from bouquet.config import RUN_RESULT_SCHEMA
from bouquet.setup import detect_dihedrals, get_initial_structure
from bouquet.solver import run_optimization


def _run(smiles: str, out_dir, **kwargs):
    atoms, mol = get_initial_structure(smiles, seed=1)
    dihs = detect_dihedrals(mol)
    calc = RDKitMMFFCalculator(mol)
    result = run_optimization(
        atoms,
        dihs,
        n_steps=4,
        calc=calc,
        relaxCalc=calc,
        init_steps=2,
        out_dir=out_dir,
        relax=True,
        seed=1,
        mol=mol,
        **kwargs,
    )
    with (out_dir / "result.json").open() as fp:
        return result, json.load(fp), dihs


def test_single_best_result(tmp_path):
    final_atoms, res, dihs = _run("CCCCO", tmp_path)
    assert res["schema"] == RUN_RESULT_SCHEMA
    assert res["n_dihedrals"] == len(dihs) > 0
    assert res["n_calls"] >= res["init_steps"] == 2
    assert res["best_step"] >= 1
    assert res["good_step"] is not None and res["low_step"] is not None
    assert res["low_step"] <= res["good_step"]
    assert res["e_e0_constrained_eV"] is not None
    assert res["ensemble_size"] is None
    # The reported final energy is the returned structure's.
    assert res["final_energy_eV"] == pytest.approx(final_atoms.get_potential_energy())
    assert res["final_energy_eV"] == pytest.approx(res["start_energy_eV"] + res["e_e0_final_eV"])
    assert set(res["moves"]) == {"lowmode", "category", "graph_crossover"}
    assert res["wall_s"] >= 0


def test_ensemble_result_reports_milestones(tmp_path):
    # The ensemble finish skips the single-best final relaxation, which is where
    # the step milestones are logged; result.json must still carry them.
    (best_atoms, ensemble), res, _ = _run("CCCCO", tmp_path, return_ensemble=True)
    assert res["ensemble_size"] == len(ensemble) >= 1
    assert res["best_step"] >= 1
    assert res["e_e0_final_eV"] == pytest.approx(ensemble[0][1])


def test_zero_rotor_result(tmp_path):
    _, res, dihs = _run("C1CCCCC1", tmp_path)
    assert dihs == []
    assert res["n_dihedrals"] == 0
    assert res["n_calls"] == 1
    assert res["best_step"] is None
    assert res["e_e0_final_eV"] == pytest.approx(0.0)


def test_no_out_dir_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    atoms, mol = get_initial_structure("CCCC", seed=1)
    calc = RDKitMMFFCalculator(mol)
    run_optimization(atoms, detect_dihedrals(mol), 2, calc, calc, 2, None, seed=1, mol=mol)
    assert not list(tmp_path.rglob("result.json"))
