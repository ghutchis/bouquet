"""Utilities for conformer optimization"""

import importlib
from typing import TYPE_CHECKING

# Defer the heavy scientific stack (torch, botorch, gpytorch, rdkit, ase)
# pulled in transitively by these submodules: `import bouquet` stays
# cheap and each submodule loads only when first accessed.
#
# On Python 3.15+ the interpreter honors ``__lazy_modules__`` natively for the
# ``from . import ...`` statement. On earlier runtimes (3.7+) the PEP 562
# ``__getattr__`` below provides the same lazy behavior, so importing bouquet
# does not eagerly drag in torch/botorch/rdkit/ase.
__lazy_modules__ = [
    "bouquet.assess",
    "bouquet.calc_openff",
    "bouquet.calc_rdkit",
    "bouquet.calculator",
    "bouquet.clash",
    "bouquet.config",
    "bouquet.constraints",
    "bouquet.enm",
    "bouquet.ensemble",
    "bouquet.evaluation",
    "bouquet.geometry",
    "bouquet.gradient_gp",
    "bouquet.gradients",
    "bouquet.io",
    "bouquet.periodic_grad_kernel",
    "bouquet.pipeline",
    "bouquet.priors",
    "bouquet.rings",
    "bouquet.setup",  # deprecated shim; warns on first access
    "bouquet.solver",
    "bouquet.solver_ensemble",
    "bouquet.solver_moves",
    "bouquet.structure",
    "bouquet.subspace",
    "bouquet.surrogate",
    "bouquet.topology",
    "bouquet.torsion_types",
]

_SUBMODULES = frozenset(name.split(".", 1)[1] for name in __lazy_modules__)

if TYPE_CHECKING:  # keep static analyzers / IDEs aware of the attributes
    from . import (
        assess,
        calc_openff,
        calc_rdkit,
        calculator,
        clash,
        config,
        constraints,
        enm,
        ensemble,
        evaluation,
        geometry,
        gradient_gp,
        gradients,
        io,
        periodic_grad_kernel,
        pipeline,
        priors,
        rings,
        setup,
        solver,
        solver_ensemble,
        solver_moves,
        structure,
        subspace,
        surrogate,
        topology,
        torsion_types,
    )


def __getattr__(name: str):
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module  # cache so subsequent access skips __getattr__
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _SUBMODULES)
