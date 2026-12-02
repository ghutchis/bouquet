"""Module-boundary checks: torch-free imports and the deprecated setup shim."""

from __future__ import annotations

import subprocess
import sys

import pytest

HEAVY = ("torch", "botorch", "gpytorch", "networkx")


@pytest.mark.parametrize(
    "module",
    [
        "bouquet",
        "bouquet.cli",
        "bouquet.geometry",
        "bouquet.structure",
        "bouquet.topology",
        "bouquet.torsion_types",
        "bouquet.rings",
        "bouquet.rings.select",
        "bouquet.rings.mtd",
        "bouquet.rings.cli",
    ],
)
def test_module_imports_without_bo_stack(module):
    """These modules must not load the BO stack: --help, category assignment and the
    ring-MTD worker processes stay fast and torch-free."""
    code = f"import sys, {module}; print(sorted(m for m in {HEAVY!r} if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", f"{module} loaded {out.stdout.strip()}"


def test_setup_shim_reexports_and_warns():
    import importlib

    import bouquet.structure
    import bouquet.topology

    sys.modules.pop("bouquet.setup", None)
    with pytest.warns(DeprecationWarning, match="bouquet.setup is deprecated"):
        setup = importlib.import_module("bouquet.setup")
    assert setup.detect_dihedrals is bouquet.topology.detect_dihedrals
    assert setup.get_initial_candidates is bouquet.structure.get_initial_candidates
    assert setup.mol_to_ase_atoms is bouquet.structure.mol_to_ase_atoms
