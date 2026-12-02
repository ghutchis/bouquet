"""Ring-conformer seeding for bouquet via RMSD-biased metadynamics.

Bouquet's Bayesian optimization searches acyclic torsions only; ring pucker is fixed by
whatever ETKDG produced at t=0. For spiro/polycyclic/macrocyclic systems ETKDG can miss
the ring conformer of the global minimum entirely (measured: 0 of 1000 ETKDG conformers
within 0.25 A of the CREST ring for the hard cases), so the BO cannot recover it. This
subpackage discovers ring conformers with a ring-atom RMSD bias (CREST's mechanism,
narrowed to ring atoms) and hands bouquet a small set of ranked ring-state seeds.

Calculators come from :class:`bouquet.calculator.CalculatorFactory` (``gfnff``, ``gfn2``,
...) -- the driver uses it directly, like the rest of bouquet.

Top-level entry point: :func:`bouquet.rings.mtd.run_ring_mtd`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

# Public names and the submodule that defines each. Resolved lazily (PEP 562) so
# importing one submodule -- or running the CLI, or a ProcessPool worker -- does
# not load the others.
_EXPORTS = {
    "RMSDBias": "bias",
    "kabsch_rotation": "bias",
    "rmsd_sq_and_grad": "bias",
    "HarvestResult": "harvest",
    "RingStateSeed": "harvest",
    "harvest": "harvest",
    "RingMTDConfig": "mtd",
    "RingMTDError": "mtd",
    "run_ring_mtd": "mtd",
    "should_run": "mtd",
    "RingSeeds": "seeds",
    "read_seeds": "seeds",
    "write_seeds": "seeds",
    "RingSystem": "systems",
    "perceive_ring_systems": "systems",
    "ring_state_distance": "systems",
}

__all__ = list(_EXPORTS)

if TYPE_CHECKING:
    from bouquet.rings.bias import RMSDBias as RMSDBias
    from bouquet.rings.bias import kabsch_rotation as kabsch_rotation
    from bouquet.rings.bias import rmsd_sq_and_grad as rmsd_sq_and_grad
    from bouquet.rings.harvest import HarvestResult as HarvestResult
    from bouquet.rings.harvest import RingStateSeed as RingStateSeed
    from bouquet.rings.harvest import harvest as harvest
    from bouquet.rings.mtd import RingMTDConfig as RingMTDConfig
    from bouquet.rings.mtd import RingMTDError as RingMTDError
    from bouquet.rings.mtd import run_ring_mtd as run_ring_mtd
    from bouquet.rings.mtd import should_run as should_run
    from bouquet.rings.seeds import RingSeeds as RingSeeds
    from bouquet.rings.seeds import read_seeds as read_seeds
    from bouquet.rings.seeds import write_seeds as write_seeds
    from bouquet.rings.systems import RingSystem as RingSystem
    from bouquet.rings.systems import perceive_ring_systems as perceive_ring_systems
    from bouquet.rings.systems import ring_state_distance as ring_state_distance


def __getattr__(name: str):
    if name in _EXPORTS:
        value = getattr(importlib.import_module(f"{__name__}.{_EXPORTS[name]}"), name)
        globals()[name] = value  # cache so later access skips __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
