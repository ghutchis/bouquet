"""out_dir/result.json: the machine-readable run summary benchmarks read instead of logs."""

from __future__ import annotations

import csv
import json
from io import StringIO

import numpy as np
import pytest
from ase.io import read

from bouquet.calc_rdkit import RDKitMMFFCalculator
from bouquet.config import RUN_RESULT_SCHEMA
from bouquet.solver import run_optimization
from bouquet.structure import get_initial_structure
from bouquet.topology import detect_dihedrals


def _run(smiles: str, out_dir, n_steps: int = 4, **kwargs):
    atoms, mol = get_initial_structure(smiles, seed=1)
    dihs = detect_dihedrals(mol)
    calc = RDKitMMFFCalculator(mol)
    result = run_optimization(
        atoms,
        dihs,
        n_steps=n_steps,
        calc=calc,
        relax_calc=calc,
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
    assert res["best_step"] is None or res["best_step"] >= 1
    assert res["good_step"] is not None and res["low_step"] is not None
    assert res["low_step"] <= res["good_step"]
    assert res["e_e0_constrained_eV"] is not None
    assert res["ensemble_size"] is None
    # The reported final energy is the returned structure's.
    assert res["final_energy_eV"] == pytest.approx(final_atoms.get_potential_energy())
    assert res["final_energy_eV"] == pytest.approx(res["start_energy_eV"] + res["e_e0_final_eV"])
    assert set(res["moves"]) == {"lowmode", "category", "graph_crossover"}
    assert res["wall_s"] >= 0
    assert res["relax_errors"] == 0 and "errors" not in res["tight_relax"]


def test_ensemble_result_reports_milestones(tmp_path):
    # The ensemble finish skips the single-best final relaxation, which is where
    # the step milestones are logged; result.json must still carry them.
    (best_atoms, ensemble), res, _ = _run("CCCCO", tmp_path, return_ensemble=True)
    assert res["ensemble_size"] == len(ensemble) >= 1
    assert res["best_step"] is None or res["best_step"] >= 1
    assert res["e_e0_final_eV"] == pytest.approx(ensemble[0][1])


def test_zero_rotor_result(tmp_path):
    _, res, dihs = _run("C1CCCCC1", tmp_path)
    assert dihs == []
    assert res["n_dihedrals"] == 0
    assert res["n_calls"] == 1
    assert res["best_step"] is None
    assert res["e_e0_final_eV"] == pytest.approx(0.0)


@pytest.mark.parametrize("n_steps", [0, 4])
def test_current_best_written_even_without_bo_improvement(tmp_path, n_steps):
    # current_best.xyz is the best structure so far. It used to be written only when
    # a BO step improved, so a run whose best stayed the start or an initial guess
    # (n_steps=0 forces that) ended with no current_best.xyz at all.
    _, res, _ = _run("CCCCO", tmp_path, n_steps=n_steps)
    if n_steps == 0:
        assert res["best_step"] is None
    best = read(tmp_path / "current_best.xyz")
    csv.field_size_limit(10**9)
    with (tmp_path / "structures.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    # The search's incumbent: the lowest-energy of the first n_calls rows (start +
    # initial guesses + BO steps); the final relaxation appends its rows after them.
    search_rows = rows[: res["n_calls"]]
    incumbent = min(search_rows, key=lambda r: float(r["energy"]))
    expected = read(StringIO(incumbent["xyz"]), format="xyz")
    np.testing.assert_allclose(best.positions, expected.positions, atol=1e-5)


def test_no_out_dir_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    atoms, mol = get_initial_structure("CCCC", seed=1)
    calc = RDKitMMFFCalculator(mol)
    run_optimization(atoms, detect_dihedrals(mol), 2, calc, calc, 2, None, seed=1, mol=mol)
    assert not list(tmp_path.rglob("result.json"))


def test_milestones_best_step_tracks_bo_improvement():
    """best_step is None until a BO step improves on the initial observations; an
    improvement on the first BO step (0-based step 0) reports step 1."""
    from types import SimpleNamespace

    import torch

    from bouquet.solver import _search_milestones

    energies = torch.tensor([0.0, -0.01, -0.5])  # 2 initial guesses + 1 BO step
    state = SimpleNamespace(observed_energies=energies, init_steps=2, best_step=None)
    assert _search_milestones(state)["best_step"] is None
    state.best_step = 0
    assert _search_milestones(state)["best_step"] == 1


def test_zero_bo_steps_reports_no_best_step(tmp_path):
    atoms, mol = get_initial_structure("CCCCO", seed=1)
    calc = RDKitMMFFCalculator(mol)
    run_optimization(atoms, detect_dihedrals(mol), 0, calc, calc, 2, tmp_path, seed=1, mol=mol)
    res = json.loads((tmp_path / "result.json").read_text())
    assert res["best_step"] is None
    assert res["n_calls"] >= 2
