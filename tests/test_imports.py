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
        "bouquet.rings.bias",
        "bouquet.rings.harvest",
        "bouquet.rings.seeds",
        "bouquet.rings.systems",
        "bouquet.assess",
        "bouquet.calc_openff",
        "bouquet.calc_rdkit",
        "bouquet.calculator",
        "bouquet.clash",
        "bouquet.evaluation",
        "bouquet.gradients",
        "bouquet.io",
        "bouquet.pipeline",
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


def test_setup_is_a_lazy_package_attribute():
    """``bouquet.setup`` resolves on attribute access without loading at ``import
    bouquet``, so the shim's deprecation warning still fires on first use."""
    code = (
        "import sys, warnings, bouquet\n"
        "assert 'bouquet.setup' not in sys.modules\n"
        "with warnings.catch_warnings(record=True) as w:\n"
        "    warnings.simplefilter('always')\n"
        "    bouquet.setup.detect_dihedrals\n"
        "assert any(issubclass(x.category, DeprecationWarning) for x in w)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("first", ["HarvestResult", "RingMTDConfig", "import bouquet.rings.mtd"])
def test_rings_harvest_export_survives_submodule_import(first):
    """Loading the ``harvest`` submodule (directly or via another export) must not
    rebind the package's exported ``harvest`` function to the module."""
    load = first if first.startswith("import") else f"getattr(bouquet.rings, {first!r})"
    code = (
        "import types, bouquet.rings\n"
        f"{load}\n"
        "from bouquet.rings import harvest\n"
        "assert callable(harvest) and not isinstance(harvest, types.ModuleType)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_setup_legacy_graph_api_matches_topology():
    pytest.importorskip("networkx")
    import warnings

    from rdkit import Chem

    from bouquet import topology

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from bouquet import setup

    mol = Chem.AddHs(Chem.MolFromSmiles("CC(C)CC(=O)NCc1ccccc1"))
    graph = setup.get_bonding_graph(mol)
    backbone = {i for i, d in graph.nodes(data=True) if d["z"] > 1}
    n = 0
    for bond in mol.GetSubstructMatches(Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")):
        legacy = setup.get_dihedral_info(graph, bond, backbone)
        new = topology.get_dihedral_info(mol, bond, backbone)
        assert legacy.chain == new.chain and legacy.group == new.group
        assert setup.get_dihedral_info(mol, bond, backbone).chain == new.chain
        n += 1
    assert n > 0
    ring_bond = next(b for b in mol.GetBonds() if b.IsInRing())
    ends = (ring_bond.GetBeginAtomIdx(), ring_bond.GetEndAtomIdx())
    assert setup.get_dihedral_info(graph, ends, backbone) is None
