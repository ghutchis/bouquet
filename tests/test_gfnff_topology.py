"""A GFN-FF calculator must keep the topology of the first geometry it evaluates.

bouquet resets calculators after every rejected evaluation; if that re-derives the bonds
from the next (possibly crowded) geometry, all later energies shift.
"""

import pytest

from bouquet.assess import reset_calculators
from bouquet.calculator import CalculatorFactory
from bouquet.structure import apply_charge_spin, get_initial_structure

GFNFF_METHODS = ["gfnff", "gfnff-xtb"]  # one implementation each, where registered


@pytest.fixture(params=GFNFF_METHODS)
def make_calc(request):
    if request.param not in CalculatorFactory.available_methods():
        pytest.skip(f"{request.param} is not available")
    return lambda: CalculatorFactory.create(request.param)


def _crowded(atoms):
    """The same molecule squeezed until non-bonded atoms look bonded."""
    crowded = atoms.copy()
    crowded.positions *= 0.7
    return crowded


@pytest.fixture(scope="module")
def pentanol():
    return get_initial_structure("CCCCCO", seed=1)[0]


def test_reset_keeps_the_topology(make_calc, pentanol):
    calc, crowded = make_calc(), _crowded(pentanol)
    e_start = calc.get_potential_energy(pentanol.copy())
    e_crowded = calc.get_potential_energy(crowded)
    forces = calc.get_forces(pentanol.copy())

    for _ in range(2):
        reset_calculators(calc)
        assert calc.get_potential_energy(crowded) == pytest.approx(e_crowded, abs=1e-6)
        assert calc.get_potential_energy(pentanol.copy()) == pytest.approx(e_start, abs=1e-6)
        assert calc.get_forces(pentanol.copy()) == pytest.approx(forces, abs=1e-5)

    # The case is a real one: bonds perceived on the crowded geometry do change the answer.
    other = make_calc()
    other.get_potential_energy(crowded)
    assert abs(other.get_potential_energy(pentanol.copy()) - e_start) > 0.01


def test_a_failed_geometry_update_keeps_the_topology(make_calc, pentanol, monkeypatch):
    calc = make_calc()
    e_start = calc.get_potential_energy(pentanol.copy())
    api = getattr(calc, "_xtb", None)
    if api is None:
        pytest.skip("only xtb-python rebuilds its API object when an update fails")
    from xtb.interface import XTBException

    def fail(*args, **kwargs):
        raise XTBException("could not update structure data")

    monkeypatch.setattr(api, "update", fail)
    calc.get_potential_energy(_crowded(pentanol))
    assert calc._xtb is not api  # rebuilt, but not on the crowded geometry
    assert calc.get_potential_energy(pentanol.copy()) == pytest.approx(e_start, abs=1e-6)


def test_a_new_charge_or_molecule_gets_its_own_topology(make_calc, pentanol):
    acetate = get_initial_structure("CC(=O)[O-]", seed=1)[0]
    anion, neutral = acetate.copy(), acetate.copy()
    apply_charge_spin(anion, -1, 1)
    apply_charge_spin(neutral, 0, 1)
    calc = make_calc()
    for atoms in (pentanol, anion, neutral, anion):
        fresh = make_calc().get_potential_energy(atoms.copy())
        assert calc.get_potential_energy(atoms.copy()) == pytest.approx(fresh, abs=1e-6)
