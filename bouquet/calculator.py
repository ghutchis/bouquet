"""Factory for creating ASE calculators with capability detection.

To add a calculator, write a builder (see _ani() or the _xtb()/_psi4()/_rdkit()
factories) and register it in _build_full_registry().
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ase.calculators.calculator import Calculator
    from rdkit import Chem

    from bouquet.config import Configuration

_DEFAULT_NUM_THREADS = 4


# ---- Metadata model ---------------------------------------------------------


@dataclass(frozen=True)
class MethodSpec:
    builder: Callable[[Chem.Mol | None, int, int, int, str | None], Calculator]
    category: str
    requires: tuple[str, ...] = ()  # importable Python modules
    executables: tuple[str, ...] = ()  # CLI tools that must be on PATH (e.g. gcp)
    description: str = ""


# ---- Dependency checking ----------------------------------------------------


def _module_available(module: str) -> bool:
    # Already-imported (or test-injected) modules count as available without
    # re-importing -- mirrors __import__'s sys.modules-first lookup and lets tests
    # inject mocks via patch.dict("sys.modules", ...).
    # sys.modules[name] = None is the standard way to block an import.
    if module in sys.modules:
        return sys.modules[module] is not None
    # Otherwise check importability without executing the module, so building the
    # registry never eagerly imports heavy backends. For dotted names, find_spec
    # imports the parent packages and raises ModuleNotFoundError if one is missing
    # (ValueError if a parent is a stub without __spec__).
    try:
        return importlib.util.find_spec(module) is not None
    except (ModuleNotFoundError, ValueError):
        return False


# The ASE wrapper module ships with ASE itself and imports fine without psi4, so
# psi4 must be checked directly; otherwise every psi4 method is listed as available.
_PSI4_REQUIRES = ("psi4", "ase.calculators.psi4")


def _check_requirements(spec: MethodSpec) -> bool:
    return all(_module_available(m) for m in spec.requires) and all(
        shutil.which(exe) is not None for exe in spec.executables
    )


# ---- Helpers ----------------------------------------------------------------


def _psi4_calculator(
    method: str,
    *,
    basis: str | None,
    num_threads: int,
    charge: int,
    multiplicity: int,
    solvent: str | None = None,
) -> Calculator:
    try:
        import psi4  # noqa: F401 -- the ASE wrapper below imports without psi4
        from ase.calculators.psi4 import Psi4
    except ImportError as e:
        raise RuntimeError("Psi4 is required for this method") from e

    kwargs = dict(
        method=method,
        num_threads=num_threads,
        charge=charge,
        multiplicity=multiplicity,
    )

    if basis is not None:
        kwargs["basis"] = basis

    if solvent is None:
        return Psi4(**kwargs)
    return _solvated_psi4_class()(solvent=solvent, **kwargs)


@lru_cache(maxsize=1)
def _solvated_psi4_class():
    """ASE ``Psi4`` with DDX implicit solvation, built once on first use.

    ASE's Psi4 calculator only forwards a fixed set of parameter names
    (method/basis/reference/memory/num_threads/symmetry/charge/multiplicity) into
    the actual psi4 calls -- any other kwarg (e.g. a "solvent" kwarg) is stored but
    silently never used. So solvation is wired in by setting psi4's DDX options
    directly around each calculate() call.
    """
    from ase.calculators.calculator import all_changes
    from ase.calculators.psi4 import Psi4

    class _SolvatedPsi4(Psi4):
        def __init__(self, *, solvent: str, **kwargs):
            self.solvent = solvent
            super().__init__(**kwargs)

        def calculate(
            self,
            atoms=None,
            properties=("energy",),
            system_changes=all_changes,
            symmetry="c1",
        ):
            self.psi4.set_options({"ddx": True, "ddx_solvent": self.solvent})
            try:
                super().calculate(
                    atoms=atoms,
                    properties=properties,
                    system_changes=system_changes,
                    symmetry=symmetry,
                )
            finally:
                # Reset global Psi4 DDX state so subsequent gas-phase Psi4
                # calculations in the same process do not inherit solvation.
                self.psi4.set_options({"ddx": False})

    return _SolvatedPsi4


# ---- Builders ---------------------------------------------------------------


def _no_solvent(method_name: str, solvent: str | None) -> None:
    if solvent is not None:
        raise ValueError(f"{method_name} does not support implicit solvent models")


def _ani(mol, num_threads, charge, multiplicity, solvent):
    _no_solvent("ANI-2x", solvent)
    import torchani

    return torchani.models.ANI2x().ase()


def _aimnet2(mol, num_threads, charge, multiplicity, solvent):
    _no_solvent("AIMNet2", solvent)
    # AIMNet2's ASE calculator takes the total charge in its constructor (it is a
    # charge-aware potential). Spin/multiplicity is not part of the documented
    # AIMNet2ASE API, so only charge is passed; the charge stamped on the Atoms by
    # structure.apply_charge_spin is redundant here but harmless.
    from aimnet.calculators import AIMNet2ASE

    return AIMNet2ASE("aimnet2", charge=charge)


def _xtb(method: str, supports_solvent: bool = True):
    # xtb's ASE calculator takes neither charge nor spin in its constructor -- it
    # reads them from each Atoms it evaluates (sum of initial charges / magnetic
    # moments). So the builder ignores the charge/multiplicity args; those are
    # stamped on the Atoms instead (see structure.apply_charge_spin).
    #
    # GFN0-xTB has no fitted GBSA/ALPB solvation parameters -- passing a solvent
    # reaches xtb's Fortran layer and fails there with an opaque
    # "Cannot construct calculator for xtb" InputError, so it's rejected here
    # with a clearer message instead (GFN2-xTB and GFN-FF do support it).
    def builder(mol, num_threads, charge, multiplicity, solvent):
        if not supports_solvent:
            _no_solvent(method, solvent)
        from xtb.ase.calculator import XTB

        kwargs = {"method": method}
        if solvent is not None:
            kwargs["solvent"] = solvent
        return XTB(**kwargs)

    return builder


def _psi4(method: str, basis: str | None = None):
    """Registry builder for a psi4 method (charge, multiplicity and solvent are
    passed to the calculator)."""

    def builder(mol, num_threads, charge, multiplicity, solvent):
        return _psi4_calculator(
            method,
            basis=basis,
            num_threads=num_threads,
            charge=charge,
            multiplicity=multiplicity,
            solvent=solvent,
        )

    return builder


def _rdkit(class_name: str, label: str):
    """Registry builder for an RDKit force field (needs the RDKit molecule)."""

    def builder(mol, num_threads, charge, multiplicity, solvent):
        _no_solvent(label, solvent)
        if mol is None:
            raise ValueError(f"{label} requires RDKit molecule")
        import bouquet.calc_rdkit

        return getattr(bouquet.calc_rdkit, class_name)(mol)

    return builder


# ---- Full registry ----------------------------------------------------------


def _build_full_registry() -> dict[str, MethodSpec]:
    return {
        # ---- ML --------------------------------------------------------------
        "ani": MethodSpec(
            builder=_ani,
            category="ml",
            requires=("torchani",),
            description="ANI-2x neural network potential",
        ),
        "aimnet2": MethodSpec(
            builder=_aimnet2,
            category="ml",
            requires=("aimnet.calculators",),
            description="AIMNet2 neural network potential",
        ),
        # ---- xTB -------------------------------------------------------------
        "gfn2": MethodSpec(
            builder=_xtb("GFN2xTB"),
            category="semiempirical",
            requires=("xtb.ase.calculator",),
            description="GFN2-xTB tight-binding method",
        ),
        "gfn0": MethodSpec(
            builder=_xtb("GFN0xTB", supports_solvent=False),
            category="semiempirical",
            requires=("xtb.ase.calculator",),
            description="GFN0-xTB very fast tight-binding",
        ),
        "gfnff": MethodSpec(
            builder=_xtb("gfnff"),
            category="forcefield",
            requires=("xtb.ase.calculator",),
            description="GFN-FF force field",
        ),
        # ---- DFT -------------------------------------------------------------
        "b3lyp": MethodSpec(
            builder=_psi4("b3lyp-d4", basis="def2-svp"),
            category="dft",
            requires=_PSI4_REQUIRES,
            executables=("dftd4",),
            description="B3LYP with D4 dispersion",
        ),
        "wb97x": MethodSpec(
            builder=_psi4("wb97x-d3bj", basis="def2-svp"),
            category="dft",
            requires=_PSI4_REQUIRES,
            executables=("s-dftd3",),
            description="ωB97X with D3(BJ) dispersion",
        ),
        # ---- Wavefunction ----------------------------------------------------
        "mp2": MethodSpec(
            builder=_psi4("df-mp2", basis="def2-tzvp"),
            category="wavefunction",
            requires=_PSI4_REQUIRES,
            description="Density-fitted MP2",
        ),
        # ---- 3c methods ------------------------------------------------------
        # The -3c composites need psi4 plus the gCP and dispersion CLI tools
        # (conda-forge: gcp-correction -> `gcp`; s-dftd3 -> `s-dftd3`; dftd4 ->
        # `dftd4`). These are command-line programs, not importable modules, so
        # they are checked via `executables` (shutil.which), not `requires`.
        "hf3c": MethodSpec(
            builder=_psi4("hf3c"),
            category="qm-fast",
            requires=_PSI4_REQUIRES,
            executables=("gcp", "s-dftd3"),
            description="HF-3c composite method",
        ),
        "b973c": MethodSpec(
            builder=_psi4("b973c"),
            category="qm-fast",
            requires=_PSI4_REQUIRES,
            executables=("gcp", "s-dftd3"),
            description="B97-3c composite DFT",
        ),
        "r2scan3c": MethodSpec(
            builder=_psi4("r2scan3c"),
            category="qm-fast",
            requires=_PSI4_REQUIRES,
            executables=("gcp", "dftd4"),
            description="r2SCAN-3c composite DFT",
        ),
        # ---- RDKit ----------------------------------------------------------
        "mmff": MethodSpec(
            builder=_rdkit("RDKitMMFFCalculator", "MMFF"),
            category="forcefield",
            requires=("rdkit",),
            description="MMFF94 force field",
        ),
        "uff": MethodSpec(
            builder=_rdkit("RDKitUFFCalculator", "UFF"),
            category="forcefield",
            requires=("rdkit",),
            description="Universal force field",
        ),
    }


_FULL_REGISTRY = _build_full_registry()


def _build_available_registry() -> dict[str, MethodSpec]:
    # Resolved at call time (not import time) so that requirement checks reflect
    # the modules/executables present when a calculator is actually requested.
    # This also lets tests inject optional dependencies via
    # `patch.dict("sys.modules", ...)` before the registry is consulted.
    return {name: spec for name, spec in _FULL_REGISTRY.items() if _check_requirements(spec)}


# Methods are registry-driven (not a fixed Literal), so the config field/type-hint
# alias is just a str. The selectable set is CalculatorFactory.available_methods()
# -- the installed subset of the registry.
MethodType = str


# ---- Factory ----------------------------------------------------------------


class CalculatorFactory:
    """Factory for creating ASE calculators with automatic capability detection."""

    @staticmethod
    def create(
        method: str,
        mol: Chem.Mol | None = None,
        num_threads: int = _DEFAULT_NUM_THREADS,
        charge: int = 0,
        multiplicity: int = 1,
        solvent: str | None = None,
    ) -> Calculator:
        registry = _build_available_registry()
        try:
            spec = registry[method]
        except KeyError:
            available = ", ".join(sorted(registry))
            raise ValueError(
                f"Method '{method}' is not available. Available methods: {available}"
            ) from None

        return spec.builder(mol, num_threads, charge, multiplicity, solvent)

    @classmethod
    def available_methods(cls) -> tuple[str, ...]:
        return tuple(sorted(_build_available_registry()))

    @classmethod
    def uses_psi4(cls, method: str) -> bool:
        """Whether `method` is built on psi4 (b3lyp, wb97x, mp2, hf3c, b973c, r2scan3c)."""
        spec = _FULL_REGISTRY.get(method)
        return spec is not None and "psi4" in spec.requires

    @classmethod
    def describe_methods(cls) -> dict[str, str]:
        return {name: spec.description for name, spec in _build_available_registry().items()}

    @classmethod
    def methods_by_category(cls) -> dict[str, tuple[str, ...]]:
        out: dict[str, list[str]] = {}
        for name, spec in _build_available_registry().items():
            out.setdefault(spec.category, []).append(name)
        return {k: tuple(sorted(v)) for k, v in out.items()}

    @classmethod
    def from_config(
        cls,
        config: Configuration,
        for_optimizer: bool = False,
        mol: Chem.Mol | None = None,
    ) -> Calculator:
        method = config.optimizer_method if for_optimizer else config.energy_method
        # An unresolved charge/multiplicity (see Configuration) means a neutral singlet.
        return cls.create(
            method=method,
            mol=mol,
            num_threads=config.num_threads,
            charge=0 if config.charge is None else config.charge,
            multiplicity=1 if config.multiplicity is None else config.multiplicity,
            solvent=config.solvent,
        )
