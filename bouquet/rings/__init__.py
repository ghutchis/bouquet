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
    from bouquet.rings.bias import RMSDBias, kabsch_rotation, rmsd_sq_and_grad
    from bouquet.rings.harvest import HarvestResult, RingStateSeed, harvest
    from bouquet.rings.mtd import RingMTDConfig, RingMTDError, run_ring_mtd, should_run
    from bouquet.rings.seeds import RingSeeds, read_seeds, write_seeds
    from bouquet.rings.systems import RingSystem, perceive_ring_systems, ring_state_distance


def __getattr__(name: str):
    if name in _EXPORTS:
        value = getattr(importlib.import_module(f"{__name__}.{_EXPORTS[name]}"), name)
        globals()[name] = value  # cache so later access skips __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
