"""Unit tests for bouquet.config module."""

from pathlib import Path

import pytest

from bouquet.calculator import CalculatorFactory
from bouquet.config import (
    AUTO_STEPS_CAP,
    AUTO_STEPS_FLOOR,
    DEFAULT_INIT_STEPS,
    DEFAULT_NUM_STEPS,
    Configuration,
    auto_total_budget,
)


class TestConfiguration:
    """Tests for the Configuration dataclass."""

    def test_configuration_with_smiles(self):
        """Test creating configuration with SMILES input."""
        config = Configuration(smiles="CCCC")
        assert config.smiles == "CCCC"
        assert config.input_file is None
        assert config.name == "CCCC"

    def test_configuration_with_input_file(self, tmp_path):
        """Test creating configuration with input file."""
        test_file = tmp_path / "test.xyz"
        test_file.touch()
        config = Configuration(input_file=test_file)
        assert config.input_file == test_file
        assert config.smiles is None
        assert config.name == "test"

    def test_configuration_requires_input(self):
        """Test that configuration requires either smiles or input_file."""
        with pytest.raises(ValueError, match="Must specify either smiles or input_file"):
            Configuration()

    def test_configuration_default_values(self):
        """Test default values are set correctly."""
        config = Configuration(smiles="C")
        assert config.energy_method == "gfn2"
        assert config.optimizer_method == "gfnff"
        assert config.num_steps == DEFAULT_NUM_STEPS
        assert config.init_steps is None
        assert config.resolve_init_steps(1) == DEFAULT_INIT_STEPS
        assert config.resolve_init_steps(7) == 9
        assert config.resolve_init_steps(15) == 12
        assert config.auto_steps is False
        assert config.relax is True
        assert config.num_threads == 4
        assert config.charge is None  # resolved from the molecule
        assert config.multiplicity is None
        # Gradient GP defaults to the "gradfreeze" schedule (cold-fit 20 steps,
        # then freeze); full refitting every step is the opt-out (dense=0). The
        # tuning knobs live on the nested RunOptions (config.run).
        assert config.run.grad_refit_dense_until == 20

    def test_configuration_string_path_conversion(self, tmp_path):
        """Test that string paths are converted to Path objects."""
        test_file = tmp_path / "test.xyz"
        test_file.touch()

        config = Configuration(
            smiles="C",
            input_file=str(test_file),
            conformer_file=str(test_file),
            out_dir=str(tmp_path),
        )

        assert isinstance(config.input_file, Path)
        assert isinstance(config.conformer_file, Path)
        assert isinstance(config.out_dir, Path)

    def test_configuration_custom_values(self):
        """Test setting custom configuration values."""
        config = Configuration(
            smiles="CCCC",
            energy_method="aimnet2nse",
            optimizer_method="gfn2",
            num_steps=100,
            init_steps=10,
            auto_steps=True,
            relax=False,
            seed=42,
            charge=1,
            multiplicity=2,
        )

        assert config.energy_method == "aimnet2nse"
        assert config.optimizer_method == "gfn2"
        assert config.num_steps == 100
        assert config.init_steps == 10
        assert config.auto_steps is True
        assert config.relax is False
        assert config.seed == 42
        assert config.charge == 1
        assert config.multiplicity == 2


class TestComputeAutoSteps:
    """Tests for the compute_auto_steps method."""

    def test_auto_steps_disabled(self):
        """Test that auto_steps returns num_steps when disabled."""
        config = Configuration(smiles="C", num_steps=50, auto_steps=False)
        result = config.compute_auto_steps(num_dihedrals=10, num_initial=5)
        assert result == 50

    def test_auto_steps_few_dihedrals(self):
        """Test auto_steps with few dihedrals: budget = round(1.95*d^3) minus initial."""
        config = Configuration(smiles="C", auto_steps=True)
        result = config.compute_auto_steps(num_dihedrals=4, num_initial=5)
        assert result == auto_total_budget(4) - 5  # 125 - 5

    def test_auto_steps_d1_floor(self):
        """d=1 gets the fixed floor budget, not the near-zero power law."""
        config = Configuration(smiles="C", auto_steps=True)
        result = config.compute_auto_steps(num_dihedrals=1, num_initial=5)
        assert result == AUTO_STEPS_FLOOR - 5

    def test_auto_steps_high_d_cap(self):
        """Very high d saturates at the cap."""
        config = Configuration(smiles="C", auto_steps=True)
        result = config.compute_auto_steps(num_dihedrals=15, num_initial=5)
        assert result == AUTO_STEPS_CAP - 5

    def test_auto_steps_returns_zero_minimum(self):
        """Test that auto_steps doesn't return negative values."""
        config = Configuration(smiles="C", auto_steps=True)
        result = config.compute_auto_steps(num_dihedrals=2, num_initial=100)
        # budget(2)=16, so max(0, 16 - 100) = 0
        assert result == 0


class TestConstants:
    """Tests for module-level constants."""

    def test_available_methods(self):
        """available_methods() is the installed subset of the registry."""
        from bouquet.calculator import _FULL_REGISTRY

        avail = CalculatorFactory.available_methods()
        assert isinstance(avail, tuple)
        assert list(avail) == sorted(avail)  # stable, sorted
        # every available method must be a registered one
        assert set(avail) <= set(_FULL_REGISTRY)
        # rdkit force fields have no optional deps, so they're always available
        assert {"mmff", "uff"} <= set(avail)

    def test_auto_steps_budget_monotonic_floor_cap(self):
        """The budget is non-decreasing in d, floored at d=1 and capped at high d."""
        vals = [auto_total_budget(d) for d in range(0, 16)]
        assert vals == sorted(vals)  # non-decreasing
        assert auto_total_budget(0) == AUTO_STEPS_FLOOR  # floor
        assert auto_total_budget(1) == AUTO_STEPS_FLOOR
        assert auto_total_budget(4) == 125  # round(1.95*64)
        assert max(vals) <= AUTO_STEPS_CAP
        assert auto_total_budget(20) == AUTO_STEPS_CAP  # saturates

    def test_default_values(self):
        """Test default constants are reasonable."""
        assert DEFAULT_NUM_STEPS > 0
        assert DEFAULT_INIT_STEPS > 0
        assert AUTO_STEPS_CAP > AUTO_STEPS_FLOOR


class TestCliAndAutoResolution:
    """Tests for CLI defaults and auto-resolution under --no-relax."""

    def test_cli_relax_defaults_true_and_supports_no_relax(self):
        from bouquet.cli import build_parser

        parser = build_parser()
        assert parser.parse_args(["--smiles", "CCCC"]).relax is True
        assert parser.parse_args(["--smiles", "CCCC", "--no-relax"]).relax is False
        assert parser.parse_args(["--smiles", "CCCC", "--relax"]).relax is True

    def test_auto_collective_moves_disable_when_relax_false(self):
        from bouquet.config import RunOptions

        opts = RunOptions()
        assert opts.resolve_lowmode_prob(15, relax=True) > 0.0
        assert opts.resolve_lowmode_prob(15, relax=False) == 0.0
        groups = [list(range(6))] + [[i] for i in range(6, 16)]
        assert opts.resolve_category_prob(16, groups, relax=True) > 0.0
        assert opts.resolve_category_prob(16, groups, relax=False) == 0.0
        # Explicit user value still passes through (so solver raises clearly).
        explicit = RunOptions(lowmode_prob=0.3)
        assert explicit.resolve_lowmode_prob(15, relax=False) == 0.3


class TestValidation:
    """Run-option validation and the cross-field checks in Configuration."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"gradient_keep": "nope"},
            {"lowmode_kick_dir": "nope"},
            {"lengthscale_prior": "nope"},
            {"kernel_arm": "nope"},
            {"lowmode_prob": 1.5},
            {"category_prob": -0.1},
            {"clash_threshold": 0.0},
            {"ensemble_steps": -2},
        ],
    )
    def test_run_options_reject_bad_values(self, kwargs):
        from bouquet.config import RunOptions

        with pytest.raises(ValueError, match=next(iter(kwargs))):
            RunOptions(**kwargs)

    @pytest.mark.parametrize("field", ["gradient_window", "acq_num_restarts", "ring_grafts"])
    def test_none_is_only_auto_where_documented(self, field):
        from bouquet.config import RunOptions

        with pytest.raises(ValueError, match=field):
            RunOptions(**{field: None})

    def test_raw_samples_must_cover_the_restarts(self):
        from bouquet.config import RunOptions

        with pytest.raises(ValueError, match="acq_raw_samples"):
            RunOptions(acq_num_restarts=8, acq_raw_samples=4)
        RunOptions(acq_num_restarts=8, acq_raw_samples=8)

    def test_run_options_accept_auto_sentinels(self):
        from bouquet.config import RunOptions

        opts = RunOptions(
            lowmode_prob=None, category_prob=None, gc_every=None, cert_log_path="c.csv"
        )
        assert opts.cert_log_path == Path("c.csv")

    def test_mismatched_gradient_surfaces_rejected(self):
        from bouquet.config import RunOptions

        with pytest.raises(ValueError, match="--use-gradients with --relax"):
            Configuration(
                smiles="CCCC",
                energy_method="gfn2",
                optimizer_method="gfnff",
                run=RunOptions(use_gradients=True),
            )
        # A rigid scan is always consistent.
        Configuration(
            smiles="CCCC",
            energy_method="gfn2",
            optimizer_method="gfnff",
            relax=False,
            run=RunOptions(use_gradients=True),
        )

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"energy_method": "ani", "solvent": "water"}, "implicit solvent"),
            ({"optimizer_method": "mmff", "solvent": "water"}, "'mmff'.*implicit solvent"),
            ({"energy_method": "ani", "charge": 1}, "charged"),
            ({"energy_method": "aimnet2", "multiplicity": 3}, "open-shell"),
        ],
    )
    def test_capabilities_refused_at_config_time(self, kwargs, match):
        """What needs no molecule (solvent, an explicit charge/spin) is refused when
        the configuration is built, for both the energy and optimizer methods."""
        with pytest.raises(ValueError, match=match):
            Configuration(smiles="CCCC", **kwargs)

    def test_solvent_relax_refused_without_validated_solvent_forces(self):
        """psi4's DDX solvation gradients are unvalidated: no --solvent + --relax."""
        with pytest.raises(ValueError, match="solvation gradients are not validated"):
            Configuration(
                smiles="CCCC", energy_method="b3lyp", optimizer_method="b3lyp", solvent="water"
            )
        # Single points (no relaxation) are fine.
        Configuration(
            smiles="CCCC",
            energy_method="b3lyp",
            optimizer_method="b3lyp",
            solvent="water",
            relax=False,
        )

    def test_solvent_gradients_refused_without_validated_solvent_forces(self):
        """Gradient labels are the energy calculator's forces even without relaxation."""
        from bouquet.config import RunOptions

        with pytest.raises(ValueError, match="--solvent with --use-gradients"):
            Configuration(
                smiles="CCCC",
                energy_method="b3lyp",
                optimizer_method="b3lyp",
                solvent="water",
                relax=False,
                run=RunOptions(use_gradients=True),
            )

    def test_non_conservative_forces_rejected_with_gradients(self, monkeypatch):
        """A direct-force method's projected gradients would not match its energies."""
        import dataclasses

        from bouquet import calculator
        from bouquet.config import RunOptions

        spec = dataclasses.replace(calculator._FULL_REGISTRY["mmff"], conservative_forces=False)
        monkeypatch.setitem(calculator._FULL_REGISTRY, "mmff", spec)
        with pytest.raises(ValueError, match="non-conservative"):
            Configuration(
                smiles="CCCC",
                energy_method="mmff",
                optimizer_method="mmff",
                run=RunOptions(use_gradients=True),
            )
        # Without gradients the same method is fine.
        Configuration(smiles="CCCC", energy_method="mmff", optimizer_method="mmff")

    def test_cli_reports_cross_field_errors_as_usage_errors(self, capsys):
        from bouquet.cli import main

        with pytest.raises(SystemExit) as exc:
            main(["--smiles", "CCCC", "--use-gradients", "--energy", "mmff", "--optimizer", "uff"])
        assert exc.value.code == 2
        assert "--use-gradients with --relax" in capsys.readouterr().err

    def test_cli_flags_set_run_option_fields(self):
        from bouquet.cli import build_parser, run_options_from_args
        from bouquet.config import RunOptions

        parser = build_parser()
        argv = ["--smiles", "C", "--kernel", "ard", "--prior-exponent", "0.3"]
        opts = run_options_from_args(
            parser, parser.parse_args([*argv, "--certificate-betas", "1,2"])
        )
        assert (opts.kernel_arm, opts.initial_prior_exponent, opts.cert_betas) == (
            "ard",
            0.3,
            (1.0, 2.0),
        )
        assert run_options_from_args(parser, parser.parse_args(["--smiles", "C"])) == RunOptions()
