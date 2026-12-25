"""Setup of a run: bouquet.pipeline.prepare."""

import pytest

from bouquet import structure
from bouquet.calculator import CalculatorFactory
from bouquet.config import Configuration
from bouquet.pipeline import prepare


def _config(tmp_path, energy, optimizer, smiles="CCCC"):
    return Configuration(
        smiles=smiles,
        energy_method=energy,
        optimizer_method=optimizer,
        out_dir=tmp_path,
        seed=1,
    )


@pytest.mark.parametrize(("optimizer", "shared"), [("mmff", True), ("uff", False)])
def test_one_method_in_both_roles_shares_one_calculator(tmp_path, optimizer, shared):
    prepared = prepare(_config(tmp_path, "mmff", optimizer))
    assert (prepared.relax_calc is prepared.calc) == shared


def test_shared_gfnff_takes_its_bonds_from_the_selected_structure(tmp_path, monkeypatch):
    if "gfnff" not in CalculatorFactory.available_methods():
        pytest.skip("gfnff is not available")
    good, mol = structure.get_initial_structure("CCCCCO", seed=1)
    crowded = good.copy()
    crowded.positions *= 0.7  # non-bonded atoms look bonded
    monkeypatch.setattr(
        structure, "get_initial_candidates", lambda *args, **kwargs: ([crowded, good], mol)
    )

    prepared = prepare(_config(tmp_path, "gfnff", "gfnff", smiles="CCCCCO"))

    assert prepared.init_atoms.positions == pytest.approx(good.positions)
    fresh = CalculatorFactory.create("gfnff").get_potential_energy(prepared.init_atoms.copy())
    energy = prepared.relax_calc.get_potential_energy(prepared.init_atoms.copy())
    assert energy == pytest.approx(fresh, abs=1e-6)
