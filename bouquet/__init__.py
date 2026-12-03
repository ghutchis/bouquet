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
    "bouquet.calculator",
    "bouquet.config",
    "bouquet.ensemble",
    "bouquet.evaluation",
    "bouquet.geometry",
    "bouquet.gradients",
    "bouquet.io",
    "bouquet.pipeline",
    "bouquet.priors",
    "bouquet.setup",  # deprecated shim; warns on first access
    "bouquet.solver",
    "bouquet.solver_ensemble",
    "bouquet.solver_moves",
    "bouquet.structure",
    "bouquet.surrogate",
    "bouquet.topology",
    "bouquet.torsion_types",
]

_SUBMODULES = frozenset(name.split(".", 1)[1] for name in __lazy_modules__)

if TYPE_CHECKING:  # keep static analyzers / IDEs aware of the attributes
    from . import (
        assess,
        calculator,
        config,
        ensemble,
        evaluation,
        geometry,
        gradients,
        io,
        pipeline,
        priors,
        setup,
        solver,
        solver_ensemble,
        solver_moves,
        structure,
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
