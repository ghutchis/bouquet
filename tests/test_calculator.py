"""Unit tests for bouquet.calculator module."""

from unittest.mock import MagicMock, patch

import pytest

from bouquet.calculator import CalculatorFactory, check_capabilities
from bouquet.config import Configuration
from bouquet.structure import get_initial_structure
from tests.helpers import h2, require_method


def _mol(smiles):
    from rdkit import Chem

    return Chem.AddHs(Chem.MolFromSmiles(smiles))


class TestCalculatorFactory:
    """Tests for the CalculatorFactory class."""

    def test_create_gfn2_calculator(self):
        """Test creating a GFN2 calculator."""
        # The XTB import happens inside the create method, so we need to
        # patch it at the module level before calling create
        mock_xtb_class = MagicMock()
        mock_calc = MagicMock()
        mock_xtb_class.return_value = mock_calc

        mock_module = MagicMock()
        mock_module.XTB = mock_xtb_class

        with patch.dict("sys.modules", {"xtb.ase.calculator": mock_module, "xtb": MagicMock()}):
            calc = CalculatorFactory.create("gfn2")
            assert calc is not None
            mock_xtb_class.assert_called_once()

    def test_create_gfn0_calculator(self):
        """Test creating a GFN0 calculator."""
        mock_xtb_class = MagicMock()
        mock_calc = MagicMock()
        mock_xtb_class.return_value = mock_calc

        mock_module = MagicMock()
        mock_module.XTB = mock_xtb_class

        with patch.dict("sys.modules", {"xtb.ase.calculator": mock_module, "xtb": MagicMock()}):
            calc = CalculatorFactory.create("gfn0")
            assert calc is not None
            mock_xtb_class.assert_called_once_with(method="GFN0xTB")

    def test_create_gfnff_calculator(self):
        """Test creating a GFNFF calculator."""
        mock_xtb_class = MagicMock()
        mock_calc = MagicMock()
        mock_xtb_class.return_value = mock_calc

        mock_module = MagicMock()
        mock_module.XTB = mock_xtb_class

        with patch.dict("sys.modules", {"xtb.ase.calculator": mock_module, "xtb": MagicMock()}):
            calc = CalculatorFactory.create("gfnff")
            assert calc is not None
            mock_xtb_class.assert_called_once_with(method="gfnff")

    def test_create_gfn2_calculator_with_solvent(self):
        """Test that --solvent reaches xtb's native solvent kwarg."""
        mock_xtb_class = MagicMock()
        mock_module = MagicMock()
        mock_module.XTB = mock_xtb_class

        with patch.dict("sys.modules", {"xtb.ase.calculator": mock_module, "xtb": MagicMock()}):
            calc = CalculatorFactory.create("gfn2", solvent="water")
            assert calc is not None
            mock_xtb_class.assert_called_once_with(method="GFN2xTB", solvent="water")

    @pytest.mark.parametrize("method", ["gfn2", "gfnff"])
    def test_unknown_xtb_solvent_raises(self, method):
        """xtb-python runs an unknown solvent in the gas phase without a word."""
        mock_module = MagicMock()
        with patch.dict("sys.modules", {"xtb.ase.calculator": mock_module, "xtb": MagicMock()}):
            with pytest.raises(ValueError, match="no solvent named 'hexane'.*nhexane"):
                CalculatorFactory.create(method, solvent="hexane")
        mock_module.XTB.assert_not_called()
        with pytest.raises(ValueError, match="no solvent named 'watr'"):
            Configuration(smiles="CCCC", energy_method=method, solvent="watr")
        check_capabilities(method, solvent="Water")  # any case, as in xtb

    def test_xtb_solvent_names_match_xtb_python(self):
        utils = pytest.importorskip("xtb.utils")
        assert CalculatorFactory.spec("gfn2").solvents == set(utils._solvents)

    def test_create_gfn0_calculator_with_solvent_raises(self):
        """GFN0-xTB has no fitted GBSA parameters; requesting a solvent should
        raise a clear error here rather than reach xtb's opaque
        'Cannot construct calculator for xtb' InputError."""
        mock_module = MagicMock()
        mock_module.XTB = MagicMock()

        with patch.dict("sys.modules", {"xtb.ase.calculator": mock_module, "xtb": MagicMock()}):
            with pytest.raises(ValueError, match="does not support implicit solvent"):
                CalculatorFactory.create("gfn0", solvent="water")

    def test_create_ani_with_solvent_raises(self):
        """ANI-2x is gas-phase only; requesting a solvent should raise, not be ignored."""
        with patch.dict("sys.modules", {"torchani": MagicMock()}):
            with pytest.raises(ValueError, match="does not support implicit solvent"):
                CalculatorFactory.create("ani", solvent="water")

    def test_psi4_solvent_sets_ddx_options_on_calculate(self):
        """--solvent for psi4 methods should engage DDX continuum solvation via
        psi4.set_options; the ASE Psi4 wrapper doesn't forward unknown kwargs
        (like a plain "solvent" kwarg) into any actual psi4 call, so this must
        go through the _SolvatedPsi4 subclass's calculate() override."""
        from bouquet.calculator import _psi4_calculator

        mock_psi4 = MagicMock()
        mock_psi4.energy.return_value = -1.0

        with patch.dict("sys.modules", {"psi4": mock_psi4}):
            calc = _psi4_calculator(
                "b3lyp-d4",
                basis="def2-svp",
                num_threads=1,
                charge=0,
                multiplicity=1,
                solvent="water",
            )
            atoms = h2(0.74)
            calc.calculate(atoms=atoms, properties=["energy"])

        mock_psi4.set_options.assert_any_call({"ddx": True, "ddx_solvent": "water"})

    def test_psi4_no_solvent_skips_ddx_options(self):
        """Without --solvent, psi4 methods get the plain (unpatched) Psi4 class."""
        from bouquet.calculator import _psi4_calculator

        mock_psi4 = MagicMock()

        with patch.dict("sys.modules", {"psi4": mock_psi4}):
            calc = _psi4_calculator(
                "b3lyp-d4",
                basis="def2-svp",
                num_threads=1,
                charge=0,
                multiplicity=1,
            )

        assert type(calc).__name__ == "Psi4"

    @pytest.mark.parametrize(
        "method,expected",
        [
            ("b3lyp", False),
            ("wb97x", False),
            ("mp2", False),
            ("hf3c", False),
            ("b973c", False),
            ("r2scan3c", False),
            ("gfn2", True),
            ("gfnff", True),
            ("ani", True),
            ("mmff", True),
        ],
    )
    def test_supports_solvent_forces(self, method, expected):
        """Config rejects --solvent + --relax on an optimizer whose solvation
        gradients aren't validated (psi4's DDX)."""
        assert CalculatorFactory.spec(method).supports_solvent_forces is expected
        assert CalculatorFactory.spec("not_a_real_method") is None

    def test_psi4_methods_need_psi4_itself(self, monkeypatch):
        """ase.calculators.psi4 imports without psi4, so it can't be the only check:
        with psi4 missing, no psi4 method may be offered."""
        import bouquet.calculator as calc_mod

        real = calc_mod._module_available
        monkeypatch.setattr(calc_mod, "_module_available", lambda m: m != "psi4" and real(m))
        available = CalculatorFactory.available_methods()
        assert not any("psi4" in CalculatorFactory.spec(m).requires for m in available)
        assert "mmff" in available

    def test_blocked_module_is_unavailable(self):
        """sys.modules[name] = None blocks an import, so it must read as missing."""
        from bouquet.calculator import _module_available

        with patch.dict("sys.modules", {"psi4": None}):
            assert not _module_available("psi4")
            assert not any(
                "psi4" in CalculatorFactory.spec(m).requires
                for m in CalculatorFactory.available_methods()
            )

    def test_create_aimnet2_passes_charge(self):
        """AIMNet2 is charge-aware: charge must reach the AIMNet2ASE constructor."""
        mock_aimnet2_class = MagicMock()
        mock_module = MagicMock()
        mock_module.AIMNet2ASE = mock_aimnet2_class

        with patch.dict(
            "sys.modules",
            {"aimnet.calculators": mock_module, "aimnet": MagicMock()},
        ):
            calc = CalculatorFactory.create("aimnet2", charge=-1)
            assert calc is not None
            mock_aimnet2_class.assert_called_once_with("aimnet2", charge=-1, mult=1)

    def test_aimnet2_open_shell_raises_and_suggests_nse(self):
        """Plain AIMNet2's model ignores spin: a radical must be refused, not silently
        evaluated as closed-shell, and the error should point at the NSE model."""
        with patch.dict("sys.modules", {"aimnet.calculators": MagicMock(), "aimnet": MagicMock()}):
            with pytest.raises(ValueError, match="open-shell.*support it:.*aimnet2nse"):
                CalculatorFactory.create("aimnet2", multiplicity=2)

    def test_create_aimnet2nse_passes_charge_and_multiplicity(self):
        """AIMNet2-NSE is spin-aware: a radical is accepted and its multiplicity
        reaches the AIMNet2ASE constructor along with the charge."""
        mock_aimnet2_class = MagicMock()
        mock_module = MagicMock()
        mock_module.AIMNet2ASE = mock_aimnet2_class

        with patch.dict("sys.modules", {"aimnet.calculators": mock_module, "aimnet": MagicMock()}):
            calc = CalculatorFactory.create("aimnet2nse", charge=1, multiplicity=2)
            assert calc is not None
            mock_aimnet2_class.assert_called_once_with("aimnet2nse", charge=1, mult=2)

    def test_create_invalid_method(self):
        """Test that an unregistered/unavailable method raises ValueError."""
        with pytest.raises(ValueError, match="not available"):
            CalculatorFactory.create("invalid_method")

    def test_from_config_energy_calculator(self, tmp_path):
        """Test creating energy calculator from config."""
        config = Configuration(
            smiles="C",
            energy_method="gfn2",
            optimizer_method="gfnff",
        )

        with patch.object(CalculatorFactory, "create") as mock_create:
            mock_calc = MagicMock()
            mock_create.return_value = mock_calc

            CalculatorFactory.from_config(config, for_optimizer=False)

            mock_create.assert_called_once_with(
                method="gfn2",
                mol=None,
                num_threads=config.num_threads,
                charge=0,  # unresolved charge/multiplicity: a neutral singlet
                multiplicity=1,
                solvent=config.solvent,
            )

    def test_from_config_optimizer_calculator(self, tmp_path):
        """Test creating optimizer calculator from config."""
        config = Configuration(
            smiles="C",
            energy_method="gfn2",
            optimizer_method="gfnff",
        )

        with patch.object(CalculatorFactory, "create") as mock_create:
            mock_calc = MagicMock()
            mock_create.return_value = mock_calc

            CalculatorFactory.from_config(config, for_optimizer=True)

            mock_create.assert_called_once_with(
                method="gfnff",
                mol=None,
                num_threads=config.num_threads,
                charge=0,  # unresolved charge/multiplicity: a neutral singlet
                multiplicity=1,
                solvent=config.solvent,
            )

    def test_from_config_passes_charge_and_multiplicity(self):
        """Test that charge and multiplicity are passed correctly."""
        config = Configuration(
            smiles="C",
            energy_method="b3lyp",
            charge=1,
            multiplicity=2,
            num_threads=8,
        )

        with patch.object(CalculatorFactory, "create") as mock_create:
            CalculatorFactory.from_config(config)

            mock_create.assert_called_once_with(
                method="b3lyp",
                mol=None,
                num_threads=8,
                charge=1,
                multiplicity=2,
                solvent=None,
            )


class TestCalculatorFactoryIntegration:
    """Integration tests that actually create calculators (require dependencies)."""

    @pytest.mark.slow
    def test_create_gfn2_real(self):
        """Test creating a real GFN2 calculator."""
        require_method("gfn2")
        calc = CalculatorFactory.create("gfn2")
        assert calc is not None
        # Check it has the expected interface
        assert hasattr(calc, "get_potential_energy")

    @pytest.mark.slow
    def test_create_gfnff_real(self):
        """Test creating a real GFNFF calculator."""
        require_method("gfnff")
        calc = CalculatorFactory.create("gfnff")
        assert calc is not None
        assert hasattr(calc, "get_potential_energy")

    @pytest.mark.slow
    def test_create_ani_real(self):
        """Test creating a real ANI calculator."""
        require_method("ani")
        calc = CalculatorFactory.create("ani")
        assert calc is not None
        assert hasattr(calc, "get_potential_energy")

    @pytest.mark.slow
    def test_create_aimnet2nse_real(self):
        """A real AIMNet2-NSE calculator evaluates a doublet radical (methyl)."""
        require_method("aimnet2nse")
        from ase.build import molecule

        atoms = molecule("CH3")
        atoms.calc = CalculatorFactory.create("aimnet2nse", multiplicity=2)
        assert abs(atoms.get_potential_energy()) > 0

    @pytest.mark.slow
    def test_create_aimnet2_real(self):
        """Test creating a real AIMNet2 calculator."""
        require_method("aimnet2")
        calc = CalculatorFactory.create("aimnet2")
        assert calc is not None
        assert hasattr(calc, "get_potential_energy")


@pytest.mark.parametrize("cls_name", ["RDKitUFFCalculator", "RDKitMMFFCalculator"])
def test_cached_force_field_matches_fresh_build_after_folding(cls_name):
    """The force field is built once on the embedded conformer; its nonbonded terms
    must not depend on that build geometry. Build on an all-anti (extended) chain,
    then evaluate coiled geometries: energies and forces must match a fresh build."""
    import numpy as np
    from ase import Atoms
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem import rdMolTransforms as T

    import bouquet.calc_rdkit as cr

    mol = Chem.AddHs(Chem.MolFromSmiles("C" * 40))
    cids = list(AllChem.EmbedMultipleConfs(mol, 4, randomSeed=1))
    ext = mol.GetConformer(cids[0])
    for k in range(37):
        T.SetDihedralDeg(ext, k, k + 1, k + 2, k + 3, 180.0)
    extended = Chem.Mol(mol, confId=cids[0])
    extended.RemoveAllConformers()
    extended.AddConformer(Chem.Conformer(ext), assignId=True)
    calc = getattr(cr, cls_name)(extended)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    for c in cids[1:]:
        pos = mol.GetConformer(c).GetPositions()
        coiled = Chem.Mol(mol)
        coiled.RemoveAllConformers()
        coiled.AddConformer(Chem.Conformer(mol.GetConformer(c)), assignId=True)
        fresh = getattr(cr, cls_name)(coiled)
        a, b = Atoms(symbols, positions=pos), Atoms(symbols, positions=pos)
        a.calc, b.calc = calc, fresh
        assert a.get_potential_energy() == pytest.approx(b.get_potential_energy(), abs=1e-9)
        np.testing.assert_allclose(a.get_forces(), b.get_forces(), atol=1e-9)


@pytest.mark.parametrize("cls_name", ["RDKitUFFCalculator", "RDKitMMFFCalculator"])
def test_force_field_builds_on_nonzero_conformer_id(cls_name):
    """The force field is built on the mol's default conformer, whatever its id; a
    mol with no conformer id 0 must work (UFF used to probe confId=0)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    import bouquet.calc_rdkit as cr

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    cids = list(AllChem.EmbedMultipleConfs(mol, 3, randomSeed=1))
    mol.RemoveConformer(cids[0])
    assert all(c.GetId() != 0 for c in mol.GetConformers())
    calc = getattr(cr, cls_name)(mol)
    assert calc._conf_id == mol.GetConformer().GetId() != 0


class TestCapabilityGuard:
    """Methods refuse molecules they cannot represent instead of computing something else."""

    @pytest.fixture
    def torchani(self):
        """A stand-in torchani, so ANI reads as installed."""
        mock = MagicMock()
        with patch.dict("sys.modules", {"torchani": mock}):
            yield mock

    def test_ani_refuses_charged_molecule(self, torchani):
        """ANI-2x has no charge input: a cation would otherwise be evaluated as the
        neutral molecule with no error (the original bug)."""
        with pytest.raises(ValueError, match=r"charged molecules \(charge=\+1\)"):
            CalculatorFactory.create("ani", mol=_mol("C[NH3+]"), charge=1)
        torchani.models.ANI2x.assert_not_called()

    def test_ani_refuses_uncovered_element(self, torchani):
        with pytest.raises(ValueError, match="element.*Br"):
            CalculatorFactory.create("ani", mol=_mol("CCBr"))

    def test_ani_refuses_open_shell(self, torchani):
        with pytest.raises(ValueError, match="open-shell"):
            CalculatorFactory.create("ani", mol=_mol("CCO"), multiplicity=2)

    def test_ani_accepts_supported_molecule(self, torchani):
        assert CalculatorFactory.create("ani", mol=_mol("OCC(=O)NCl")) is not None

    def test_implicit_hydrogens_count_as_hydrogen(self):
        from rdkit import Chem

        from bouquet.calculator import _molecule_elements

        assert _molecule_elements(Chem.MolFromSmiles("CO")) == {"C", "O", "H"}

    def test_elements_skipped_without_molecule(self):
        """Without a molecule there is nothing to check elements against."""
        from bouquet.calculator import check_capabilities

        check_capabilities("ani")  # no mol, neutral singlet: nothing to refuse

    def test_all_violations_reported_with_alternatives(self):
        from bouquet.calculator import check_capabilities

        with pytest.raises(ValueError) as exc:
            check_capabilities("ani", mol=_mol("C[NH3+]"), charge=1, solvent="water")
        msg = str(exc.value)
        assert "charged" in msg and "implicit solvent" in msg
        # mmff (always installed with rdkit) cannot take a solvent, so it must not
        # be offered; the alternatives list is either a real list or says none.
        assert "mmff" not in msg.split("support it:")[-1]

    @pytest.mark.parametrize("method", ["mmff", "uff"])
    def test_rdkit_force_fields_refuse_open_shell(self, method):
        from bouquet.calculator import check_capabilities

        with pytest.raises(ValueError, match=f"'{method}' does not support open-shell"):
            check_capabilities(method, multiplicity=2)

    @pytest.mark.parametrize("method", ["mmff", "uff"])
    def test_rdkit_force_fields_charge_must_match_formal_charge(self, method):
        """RDKit force fields take their charge from the molecule, so an ion is
        accepted at its formal charge and refused at any other."""
        from bouquet.calculator import check_capabilities

        ion = _mol("C[NH3+]")
        check_capabilities(method, mol=ion, charge=1)
        with pytest.raises(ValueError, match=r"formal charges \(\+1\).*charge=\+0"):
            check_capabilities(method, mol=ion, charge=0)
        with pytest.raises(ValueError, match=r"formal charges \(\+0\).*charge=-1"):
            check_capabilities(method, mol=_mol("CCO"), charge=-1)

    def test_registry_elements_are_real_symbols(self):
        from rdkit import Chem

        from bouquet.calculator import _FULL_REGISTRY

        table = Chem.GetPeriodicTable()
        for name, spec in _FULL_REGISTRY.items():
            for symbol in spec.elements or ():
                assert table.GetAtomicNumber(symbol) > 0, (name, symbol)

    def test_pipeline_refuses_unsupported_optimizer_early(self, monkeypatch):
        """The optimizer role is checked up front, before the initial-design work."""
        import dataclasses

        from bouquet import calculator
        from bouquet.pipeline import prepare

        spec = dataclasses.replace(calculator._FULL_REGISTRY["uff"], supports_charge=False)
        monkeypatch.setitem(calculator._FULL_REGISTRY, "uff", spec)
        config = Configuration(smiles="C[NH3+]", energy_method="mmff", optimizer_method="uff")
        with pytest.raises(ValueError, match="'uff' does not support charged"):
            prepare(config)


class TestMace:
    """MACE potentials: egret1 (Egret-1) and maceoff (MACE-OFF24 medium)."""

    @pytest.fixture
    def mace_installed(self):
        """A stand-in mace-torch, so the MACE methods read as installed."""
        module = MagicMock()
        with patch.dict("sys.modules", {"mace": MagicMock(), "mace.calculators": module}):
            yield module

    @pytest.fixture
    def mace(self, mace_installed, monkeypatch):
        """Installed, with model loading stubbed out; MACECalculator records its arguments."""
        from bouquet import calculator

        monkeypatch.setattr(calculator, "_mace_model", lambda source: "loaded-model")
        monkeypatch.setattr(calculator, "float64_torch_device", lambda: "cpu")
        return mace_installed

    @pytest.mark.parametrize("method", ["egret1", "maceoff"])
    def test_registry_capabilities(self, method):
        """Neutral, closed-shell, gas-phase organic potentials with conservative forces."""
        from bouquet.calculator import _ORGANIC_ELEMENTS

        spec = CalculatorFactory.spec(method)
        assert spec.category == "ml"
        assert spec.requires == ("mace.calculators",)
        assert spec.elements == _ORGANIC_ELEMENTS
        assert not spec.supports_charge
        assert not spec.supports_open_shell
        assert not spec.supports_solvent
        assert spec.conservative_forces

    @pytest.mark.parametrize("method", ["egret1", "maceoff"])
    def test_builder_shares_cached_float64_model(self, mace, method):
        calc = CalculatorFactory.create(method, mol=_mol("CCO"))
        assert calc is mace.MACECalculator.return_value
        mace.MACECalculator.assert_called_once_with(
            models="loaded-model", device="cpu", default_dtype="float64", compute_stress=False
        )

    def test_listed_only_when_installed(self, mace_installed):
        assert {"egret1", "maceoff"} <= set(CalculatorFactory.available_methods())
        with patch.dict("sys.modules", {"mace": None, "mace.calculators": None}):
            assert not {"egret1", "maceoff"} & set(CalculatorFactory.available_methods())


class TestOpenFF:
    """OpenFF force fields: sage (2.3.0)."""

    @pytest.fixture
    def openff_installed(self):
        """Stand-in OpenFF and OpenMM packages, so sage reads as installed."""
        names = CalculatorFactory.spec("sage").requires
        with patch.dict("sys.modules", {name: MagicMock() for name in names}):
            yield

    @pytest.fixture
    def openff(self):
        """Skip unless the real packages are installed."""
        require_method("sage")

    def test_listed_only_when_installed(self, openff_installed):
        assert "sage" in CalculatorFactory.available_methods()
        with patch.dict("sys.modules", {"openmm": None}):
            assert "sage" not in CalculatorFactory.available_methods()

    @pytest.mark.parametrize(
        ("smiles", "kwargs", "match"),
        [
            ("CC[Se]C", {}, "element.*Se"),
            ("CCO", {"charge": 1}, "formal charges"),
            ("CCO", {"multiplicity": 2}, "open-shell"),
            ("CCO", {"solvent": "water"}, "solvent"),
        ],
    )
    def test_refuses_unsupported_system(self, openff_installed, smiles, kwargs, match):
        with pytest.raises(ValueError, match=match):
            CalculatorFactory.create("sage", mol=_mol(smiles), **kwargs)

    @pytest.mark.parametrize("method", ["mmff", "sage", "uff"])
    def test_requires_molecule(self, openff_installed, method):
        with pytest.raises(ValueError, match=f"{method}.*requires an RDKit molecule"):
            CalculatorFactory.create(method)

    def test_bond_to_hydrogen_costs_energy(self, openff):
        """The default OpenFF files constrain X-H bonds and drop their energy term, so a
        hydrogen could be pulled off for free; the registered file must not."""
        atoms, mol = get_initial_structure("CCO")
        atoms.calc = CalculatorFactory.create("sage", mol=mol)
        for atom in mol.GetAtoms():
            if atom.GetSymbol() != "H":
                continue
            h, heavy = atom.GetIdx(), atom.GetNeighbors()[0].GetIdx()
            stretched = atoms.copy()
            stretched.calc = atoms.calc
            stretched.set_distance(heavy, h, 1.3 * atoms.get_distance(heavy, h), fix=0)
            assert stretched.get_potential_energy() - atoms.get_potential_energy() > 0.5

    def test_refuses_constrained_force_field(self, openff):
        from bouquet.calc_openff import OpenFFCalculator

        _, mol = get_initial_structure("CCO")
        with pytest.raises(ValueError, match="constrains 6 bond"):
            OpenFFCalculator(mol, "openff-2.3.0.offxml")

    # Neutral, zwitterionic, charged, and one molecule per remaining covered element.
    @pytest.mark.parametrize(
        ("smiles", "charge"),
        [
            ("CC(=O)NCC", 0),
            ("[NH3+][C@@H](CS)C(=O)[O-]", 0),
            ("CCC(=O)[O-]", -1),
            ("COP(=O)(OC)OC", 0),
            ("FCC(Cl)C(Br)CI", 0),
        ],
    )
    def test_forces_match_finite_difference(self, openff, smiles, charge):
        import numpy as np

        atoms, mol = get_initial_structure(smiles)
        atoms.calc = CalculatorFactory.create("sage", mol=mol, charge=charge)
        forces = atoms.get_forces()
        start = atoms.get_positions()
        step = np.random.default_rng(0).normal(size=start.shape) * 1e-4
        energy = []
        for sign in (1, -1):
            atoms.set_positions(start + sign * step)
            energy.append(atoms.get_potential_energy())
        assert energy[0] - energy[1] == pytest.approx(-2 * (forces * step).sum(), abs=1e-7)

    def test_refuses_implicit_hydrogens(self, openff):
        """Unchecked, they give a system whose atom count differs from the geometry's."""
        from rdkit import Chem

        with pytest.raises(ValueError, match="explicit hydrogens"):
            CalculatorFactory.create("sage", mol=Chem.MolFromSmiles("CCO"))

    def test_missing_parameters_give_short_error(self, openff):
        """A phosphorus ylide: covered elements, but no torsion parameters."""
        _, mol = get_initial_structure("CP(C)(C)=C")
        with pytest.raises(ValueError, match="cannot describe this molecule") as err:
            CalculatorFactory.create("sage", mol=mol)
        assert len(str(err.value)) < 400

    def test_recovers_after_invalid_geometry(self, openff):
        import numpy as np

        atoms, mol = get_initial_structure("CCO")
        atoms.calc = CalculatorFactory.create("sage", mol=mol)
        energy, start = atoms.get_potential_energy(), atoms.get_positions()
        broken = start.copy()
        broken[3] = np.nan
        atoms.set_positions(broken)
        assert not np.isfinite(atoms.get_potential_energy())
        atoms.set_positions(start)
        assert atoms.get_potential_energy() == pytest.approx(energy, abs=1e-9)


class TestUMA:
    """UMA potentials: uma (UMA-S 1.2.1)."""

    @pytest.fixture
    def uma_installed(self):
        """Stand-in fairchem, so uma reads as installed."""
        with patch.dict("sys.modules", {"fairchem": MagicMock(), "fairchem.core": MagicMock()}):
            yield

    @pytest.fixture
    def small_uma(self, tmp_path, monkeypatch):
        """Real fairchem with a small random-weight model in place of the gated weights."""
        require_method("uma")
        import copy

        import hydra
        import torch
        from fairchem.core.calculate import pretrained_mlip
        from fairchem.core.models.uma.uma_nitro._checkpoints import (
            _REFERENCE_CONFIG,
            _WRAPPED_HEAD,
        )
        from fairchem.core.units.mlip_unit.api.inference import MLIPInferenceCheckpoint

        mapping = {"omol": "omol"}
        config = copy.deepcopy(_REFERENCE_CONFIG)
        config["backbone"].update(
            sphere_channels=16,
            hidden_channels=16,
            edge_channels=16,
            num_layers=2,
            num_experts=4,
            dataset_mapping=mapping,
            otf_graph=True,
            always_use_pbc=False,
            composition_dropout=0.0,
            moe_dropout=0.0,
            dataset_emb_grad=False,
            cs_emb_grad=False,
        )
        config["heads"] = {"efs": {**copy.deepcopy(_WRAPPED_HEAD), "dataset_mapping": mapping}}
        unit = "fairchem.core.units.mlip_unit.mlip_unit"
        normalizer = "fairchem.core.modules.normalization.normalizer.Normalizer"
        tasks = [
            {
                "_target_": f"{unit}.Task",
                "name": f"omol_{prop}",
                "level": level,
                "property": prop,
                "loss_fn": None,
                "out_spec": {"_target_": f"{unit}.OutputSpec", "dim": [dim], "dtype": "float32"},
                "normalizer": {"_target_": normalizer, "mean": 0.0, "rmsd": 1.0},
                "datasets": ["omol"],
                "metrics": [],
            }
            for prop, level, dim in (("energy", "system", 1), ("forces", "atom", 3))
        ]
        with torch.random.fork_rng():
            torch.manual_seed(0)
            model = hydra.utils.instantiate(config)
        averaged = torch.optim.swa_utils.AveragedModel(model).state_dict()
        path = tmp_path / "small_uma.pt"
        torch.save(MLIPInferenceCheckpoint(config, model.state_dict(), averaged, tasks), path)

        def resolve(name, cache_dir=None):
            assert name == "uma-s-1p2p1"
            return pretrained_mlip.ResolvedCheckpoint(str(path))

        monkeypatch.setattr(pretrained_mlip, "resolve_checkpoint", resolve)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def test_listed_only_when_installed(self, uma_installed):
        assert "uma" in CalculatorFactory.available_methods()
        with patch.dict("sys.modules", {"fairchem.core": None}):
            assert "uma" not in CalculatorFactory.available_methods()

    @pytest.mark.parametrize(
        ("smiles", "kwargs", "match"),
        [("[Po]", {}, "element.*Po"), ("CCO", {"solvent": "water"}, "solvent")],
    )
    def test_refuses_unsupported_system(self, uma_installed, smiles, kwargs, match):
        with pytest.raises(ValueError, match=match):
            CalculatorFactory.create("uma", mol=_mol(smiles), **kwargs)

    def test_forces_match_finite_difference(self, small_uma):
        import numpy as np

        atoms, mol = get_initial_structure("CC(=O)NCC")
        atoms.calc = CalculatorFactory.create("uma", mol=mol)
        forces = atoms.get_forces()
        start = atoms.get_positions()
        step = np.random.default_rng(0).normal(size=start.shape) * 1e-4
        energy = []
        for sign in (1, -1):
            atoms.set_positions(start + sign * step)
            energy.append(atoms.get_potential_energy())
        expected = -2 * (forces * step).sum()
        assert abs(expected) > 1e-6
        assert energy[0] - energy[1] == pytest.approx(expected, rel=1e-4)

    def test_requested_charge_and_spin_reach_model(self, small_uma):
        atoms, mol = get_initial_structure("CCO")
        energies = set()
        for charge, multiplicity in ((0, 1), (0, 3), (1, 2), (-1, 2)):
            atoms.calc = CalculatorFactory.create(
                "uma", mol=mol, charge=charge, multiplicity=multiplicity
            )
            energies.add(atoms.get_potential_energy())
        assert len(energies) == 4

    def test_energy_and_forces_take_one_evaluation(self, small_uma, monkeypatch):
        atoms, mol = get_initial_structure("CCO")
        atoms.calc = CalculatorFactory.create("uma", mol=mol)
        predict = MagicMock(wraps=atoms.calc.predictor.predict)
        monkeypatch.setattr(atoms.calc.predictor, "predict", predict)
        atoms.get_potential_energy()
        atoms.get_forces()
        assert predict.call_count == 1

    def test_non_finite_geometry_fails(self, small_uma):
        """The model itself returns an ordinary energy for one."""
        from ase.calculators.calculator import CalculationFailed

        atoms, mol = get_initial_structure("CCO")
        atoms.calc = CalculatorFactory.create("uma", mol=mol)
        energy, start = atoms.get_potential_energy(), atoms.get_positions()
        atoms.positions[3] = float("nan")
        with pytest.raises(CalculationFailed, match="non-finite"):
            atoms.get_potential_energy()
        atoms.set_positions(start)
        assert atoms.get_potential_energy() == pytest.approx(energy, abs=1e-9)

    @pytest.mark.parametrize("nitro_runs", [True, False])
    def test_gpu_uses_md_mode_when_supported(self, nitro_runs, monkeypatch):
        """Unsupported GPUs fall back to the general model, in float64."""
        require_method("uma")
        import torch

        from bouquet import calc_uma

        requested = []

        def get_predict_unit(model, settings, device):
            requested.append((model, settings, device))
            if settings == "md" and not nitro_runs:
                raise calc_uma.UMANitroNotSupportedError("unsupported GPU")
            return "unit"

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(calc_uma.pretrained_mlip, "get_predict_unit", get_predict_unit)
        assert calc_uma._predict_unit("uma-s-1p2p1") == "unit"
        assert requested[0] == ("uma-s-1p2p1", "md", "cuda")
        assert len(requested) == (1 if nitro_runs else 2)
        if not nitro_runs:
            _, settings, device = requested[1]
            assert device == "cuda"
            assert settings.merge_mole and settings.base_precision_dtype == torch.float64


class TestModelDownload:
    """Model weights are fetched once into the cache and checked against a SHA-256."""

    @pytest.fixture
    def source(self, tmp_path, monkeypatch):
        """A file:// "remote" model and an empty cache directory."""
        remote = tmp_path / "remote" / "weights.model"
        remote.parent.mkdir()
        remote.write_bytes(b"model bytes")
        monkeypatch.setenv("BOUQUET_MODEL_DIR", str(tmp_path / "cache"))
        return remote

    def test_cache_dir_env(self, monkeypatch, tmp_path):
        from bouquet.calculator import model_cache_dir

        monkeypatch.delenv("BOUQUET_MODEL_DIR", raising=False)
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        assert model_cache_dir() == tmp_path / "bouquet" / "models"
        monkeypatch.setenv("BOUQUET_MODEL_DIR", str(tmp_path / "offline"))
        assert model_cache_dir() == tmp_path / "offline"

    def test_download_verifies_checksum_and_caches(self, source, tmp_path):
        import hashlib

        from bouquet.calculator import _fetch_model, _ModelFile

        digest = hashlib.sha256(b"model bytes").hexdigest()
        path = _fetch_model(_ModelFile(source.as_uri(), digest))
        assert path == tmp_path / "cache" / "weights.model"
        assert path.read_bytes() == b"model bytes"
        source.unlink()  # a cached, verified copy needs no download
        assert _fetch_model(_ModelFile(source.as_uri(), digest)) == path

    def test_checksum_mismatch_leaves_no_file(self, source, tmp_path):
        from bouquet.calculator import _fetch_model, _ModelFile

        with pytest.raises(RuntimeError, match="SHA-256"):
            _fetch_model(_ModelFile(source.as_uri(), "0" * 64))
        assert list((tmp_path / "cache").iterdir()) == []

    def test_corrupt_cached_file_raises(self, source, tmp_path):
        from bouquet.calculator import _fetch_model, _ModelFile

        (tmp_path / "cache").mkdir()
        (tmp_path / "cache" / "weights.model").write_bytes(b"truncated")
        with pytest.raises(RuntimeError, match="delete it"):
            _fetch_model(_ModelFile(source.as_uri(), "0" * 64))

    @pytest.mark.slow
    @pytest.mark.parametrize("method", ["egret1", "maceoff"])
    def test_registry_elements_match_model(self, method):
        """The hard-coded element list equals the model's own atomic-number table."""
        require_method(method)
        from bouquet import calculator

        source = {"egret1": calculator._EGRET1, "maceoff": calculator._MACEOFF24_MEDIUM}[method]
        assert calculator._mace_elements(source) == CalculatorFactory.spec(method).elements
