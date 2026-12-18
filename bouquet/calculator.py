"""Factory for creating ASE calculators with capability detection.

To add a calculator, write a builder (see _ani() or the _xtb()/_psi4()/_rdkit()
factories) and register it in _build_full_registry(), declaring its capabilities
on the MethodSpec; builders need no capability checks of their own.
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
    # ---- Capabilities: a method refuses what it cannot represent (check_capabilities)
    # rather than silently computing something else (e.g. ANI-2x has no charge input).
    elements: frozenset[str] | None = None  # element symbols covered; None = any
    supports_charge: bool = True  # a net charge reaches the calculation
    # The calculator takes its net charge from the RDKit molecule's formal charges
    # (not from the requested charge), so only a charge that matches them reaches it.
    charge_from_molecule: bool = False
    supports_open_shell: bool = True  # multiplicity > 1 reaches the calculation
    supports_solvent: bool = True  # --solvent reaches the calculation
    # Solvated forces are validated, so --solvent may be combined with relaxation on
    # this optimizer (psi4's DDX solvation is validated for single points only).
    supports_solvent_forces: bool = True
    # Forces are exact derivatives of the energy (-dE/dx). The gradient-enhanced GP
    # projects forces onto torsions and treats the result as dE/dtheta, so a model
    # whose forces come from a separate (direct-force) head would feed it gradient
    # labels inconsistent with its values. See Configuration's --use-gradients check.
    conservative_forces: bool = True


# Published element coverage of the fixed-element ML potentials.
_ANI2X_ELEMENTS = frozenset({"H", "C", "N", "O", "F", "S", "Cl"})
_AIMNET2_ELEMENTS = frozenset(
    {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Se", "Br", "I"}
)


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
# Shared by every psi4 registry entry: DDX solvation gradients are not validated.
_PSI4_SPEC = {"requires": _PSI4_REQUIRES, "supports_solvent_forces": False}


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


def _molecule_elements(mol: Chem.Mol | None) -> frozenset[str] | None:
    """Element symbols in `mol` (None when no molecule is given)."""
    if mol is None:
        return None
    symbols = set()
    for atom in mol.GetAtoms():
        symbols.add(atom.GetSymbol())
        if atom.GetTotalNumHs():  # implicit hydrogens are atoms the calculator sees
            symbols.add("H")
    return frozenset(symbols)


def _capability_violations(
    spec: MethodSpec,
    *,
    elements: frozenset[str] | None,
    formal_charge: int | None,
    charge: int,
    multiplicity: int,
    solvent: str | None,
) -> list[str]:
    """Why `spec` cannot evaluate this system, one reason per entry (empty = it can)."""
    reasons = []
    if spec.elements is not None and elements is not None:
        missing = sorted(elements - spec.elements)
        if missing:
            reasons.append(
                f"does not cover element(s) {', '.join(missing)} "
                f"(covers {', '.join(sorted(spec.elements))})"
            )
    if charge != 0 and not spec.supports_charge:
        reasons.append(f"does not support charged molecules (charge={charge:+d})")
    if spec.charge_from_molecule and formal_charge is not None and charge != formal_charge:
        reasons.append(
            f"takes its charge from the molecule's formal charges ({formal_charge:+d}), "
            f"so it cannot represent charge={charge:+d}"
        )
    if multiplicity != 1 and not spec.supports_open_shell:
        reasons.append(f"does not support open-shell molecules (multiplicity={multiplicity})")
    if solvent is not None and not spec.supports_solvent:
        reasons.append("does not support implicit solvent models")
    return reasons


def check_capabilities(
    method: str,
    *,
    mol: Chem.Mol | None = None,
    charge: int = 0,
    multiplicity: int = 1,
    solvent: str | None = None,
) -> None:
    """Raise ValueError if `method` cannot evaluate this molecule as specified.

    Elements, and the formal charge of methods that take their charge from the
    molecule, are checked only when `mol` is given. An unknown method is left to
    the caller (CalculatorFactory.create reports it with the available list).
    """
    spec = _FULL_REGISTRY.get(method)
    if spec is None:
        return
    elements = _molecule_elements(mol)
    formal_charge = None
    if mol is not None:
        from rdkit import Chem

        formal_charge = Chem.GetFormalCharge(mol)
    system = dict(
        elements=elements,
        formal_charge=formal_charge,
        charge=charge,
        multiplicity=multiplicity,
        solvent=solvent,
    )
    reasons = _capability_violations(spec, **system)
    if not reasons:
        return
    # Point at the installed methods that can run this system, so the error is
    # actionable rather than just a refusal.
    alternatives = sorted(
        name
        for name, other in _build_available_registry().items()
        if not _capability_violations(other, **system)
    )
    hint = (
        f" Installed methods that support it: {', '.join(alternatives)}."
        if alternatives
        else " No installed method supports it."
    )
    raise ValueError(f"Method '{method}' {'; '.join(reasons)}.{hint}")


def _ani(mol, num_threads, charge, multiplicity, solvent):
    import torchani

    return torchani.models.ANI2x().ase()


def _aimnet(model: str):
    """Registry builder for an AIMNet2 model (charge and multiplicity go to its
    constructor).

    The plain "aimnet2" model is closed-shell: AIMNet2ASE accepts `mult` but that
    model ignores it with only a warning, so its registry entry refuses open-shell
    molecules. "aimnet2nse" (the legacy alias of "aimnet2-nse", resolved by old and
    current aimnet releases) is the spin-aware model. AIMNet2ASE reads
    atoms.info["charge"/"mult"/"spin"] ahead of its constructor values; bouquet
    stamps only "charge", with the same value.
    """

    def builder(mol, num_threads, charge, multiplicity, solvent):
        from aimnet.calculators import AIMNet2ASE

        return AIMNet2ASE(model, charge=charge, mult=multiplicity)

    return builder


def _xtb(method: str):
    # xtb's ASE calculator takes neither charge nor spin in its constructor -- it
    # reads them from each Atoms it evaluates (sum of initial charges / magnetic
    # moments). So the builder ignores the charge/multiplicity args; those are
    # stamped on the Atoms instead (see structure.apply_charge_spin).
    #
    # GFN0-xTB has no fitted GBSA/ALPB solvation parameters -- passing a solvent
    # reaches xtb's Fortran layer and fails there with an opaque
    # "Cannot construct calculator for xtb" InputError, so its registry entry sets
    # supports_solvent=False (GFN2-xTB and GFN-FF do support it).
    def builder(mol, num_threads, charge, multiplicity, solvent):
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
            elements=_ANI2X_ELEMENTS,
            supports_charge=False,
            supports_open_shell=False,
            supports_solvent=False,
        ),
        "aimnet2": MethodSpec(
            builder=_aimnet("aimnet2"),
            category="ml",
            requires=("aimnet.calculators",),
            description="AIMNet2 neural network potential (closed-shell)",
            elements=_AIMNET2_ELEMENTS,
            supports_open_shell=False,
            supports_solvent=False,
        ),
        "aimnet2nse": MethodSpec(
            builder=_aimnet("aimnet2nse"),
            category="ml",
            requires=("aimnet.calculators",),
            description="AIMNet2-NSE neural network potential (open-shell, spin-aware)",
            elements=_AIMNET2_ELEMENTS,
            supports_solvent=False,
        ),
        # ---- xTB -------------------------------------------------------------
        "gfn2": MethodSpec(
            builder=_xtb("GFN2xTB"),
            category="semiempirical",
            requires=("xtb.ase.calculator",),
            description="GFN2-xTB tight-binding method",
        ),
        "gfn0": MethodSpec(
            builder=_xtb("GFN0xTB"),
            category="semiempirical",
            requires=("xtb.ase.calculator",),
            description="GFN0-xTB very fast tight-binding",
            supports_solvent=False,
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
            **_PSI4_SPEC,
            executables=("dftd4",),
            description="B3LYP with D4 dispersion",
        ),
        "wb97x": MethodSpec(
            builder=_psi4("wb97x-d3bj", basis="def2-svp"),
            category="dft",
            **_PSI4_SPEC,
            executables=("s-dftd3",),
            description="ωB97X with D3(BJ) dispersion",
        ),
        # ---- Wavefunction ----------------------------------------------------
        "mp2": MethodSpec(
            builder=_psi4("df-mp2", basis="def2-tzvp"),
            category="wavefunction",
            **_PSI4_SPEC,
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
            **_PSI4_SPEC,
            executables=("gcp", "s-dftd3"),
            description="HF-3c composite method",
        ),
        "b973c": MethodSpec(
            builder=_psi4("b973c"),
            category="qm-fast",
            **_PSI4_SPEC,
            executables=("gcp", "s-dftd3"),
            description="B97-3c composite DFT",
        ),
        "r2scan3c": MethodSpec(
            builder=_psi4("r2scan3c"),
            category="qm-fast",
            **_PSI4_SPEC,
            executables=("gcp", "dftd4"),
            description="r2SCAN-3c composite DFT",
        ),
        # ---- RDKit ----------------------------------------------------------
        "mmff": MethodSpec(
            builder=_rdkit("RDKitMMFFCalculator", "MMFF"),
            category="forcefield",
            requires=("rdkit",),
            description="MMFF94 force field",
            # Unsupported atom types are refused by RDKit's own parameter setup. The
            # force field is built from the molecule's bonds and formal charges, so it
            # has no spin input and no way to take a different net charge.
            charge_from_molecule=True,
            supports_open_shell=False,
            supports_solvent=False,
        ),
        "uff": MethodSpec(
            builder=_rdkit("RDKitUFFCalculator", "UFF"),
            category="forcefield",
            requires=("rdkit",),
            description="Universal force field",
            charge_from_molecule=True,
            supports_open_shell=False,
            supports_solvent=False,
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

        check_capabilities(
            method, mol=mol, charge=charge, multiplicity=multiplicity, solvent=solvent
        )
        return spec.builder(mol, num_threads, charge, multiplicity, solvent)

    @staticmethod
    def spec(method: str) -> MethodSpec | None:
        """The registry entry (capabilities included) for `method`, installed or not."""
        return _FULL_REGISTRY.get(method)

    @classmethod
    def available_methods(cls) -> tuple[str, ...]:
        return tuple(sorted(_build_available_registry()))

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
