"""The CLI: argv -> Configuration mapping, validation errors, and the hand-off to
the pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from bouquet.calculator import CalculatorFactory
from bouquet.cli import build_parser, config_from_args, main
from bouquet.config import Configuration, RunOptions


@pytest.fixture(autouse=True)
def _fixed_methods(monkeypatch):
    """Offer the same --energy/--optimizer choices whether or not xTB is installed."""
    monkeypatch.setattr(
        CalculatorFactory,
        "available_methods",
        classmethod(lambda cls: ("gfn2", "gfnff", "mmff", "uff")),
    )


def _config(*argv: str) -> Configuration:
    parser = build_parser()
    return config_from_args(parser, parser.parse_args(["--smiles", "CCCC", "--seed", "7", *argv]))


def test_defaults_map_to_default_configuration():
    config = _config()
    assert config == Configuration(smiles="CCCC", seed=7)
    assert config.run == RunOptions()


def test_omitted_seed_and_methods_are_filled_in():
    parser = build_parser()
    args = parser.parse_args(["--smiles", "CCCC", "--method", "gfnff"])
    config = config_from_args(parser, args)
    assert isinstance(config.seed, int) and args.seed == config.seed
    assert (args.energy, args.optimizer) == ("gfnff", "gfnff")


def test_flags_map_to_configuration_fields(tmp_path):
    seeds = tmp_path / "seeds.json"
    config = _config(
        "--name",
        "butane",
        "--out-dir",
        str(tmp_path),
        "--conformer-file",
        str(seeds),
        "--max-conformers",
        "3",
        "--select-rule",
        "coverage",
        "--auto",
        "--num-steps",
        "5",
        "--init-steps",
        "4",
        "--init-method",
        "random",
        "--init-conformers",
        "2",
        "--no-relax",
        "--no-drop-h-rotors",
        "--solvent",
        "water",
        "--bivariate-priors",
        "biv.json",
        "--prior-max-concentration",
        "10",
        "--prior-background-weight",
        "0.1",
        "--ensemble",
    )
    assert config.name == "butane"
    assert config.out_dir == tmp_path
    assert config.conformer_file == seeds
    assert (config.max_conformers, config.max_conformer_rule) == (3, "coverage")
    assert (config.auto_steps, config.num_steps, config.init_steps) == (True, 5, 4)
    assert (config.init_method, config.init_conformer_cap) == ("random", 2)
    assert (config.relax, config.drop_h_c3, config.solvent) == (False, False, "water")
    assert config.bivariate_priors_file == Path("biv.json")
    assert (config.prior_max_concentration, config.prior_background_weight) == (10.0, 0.1)
    assert config.ensemble is True


def test_bare_priors_flag_selects_the_bundled_priors():
    from bouquet.torsion_types import default_priors_path

    assert _config().priors_file is None
    assert _config("--priors").priors_file == default_priors_path()
    assert _config("--priors", "mine.json").priors_file == Path("mine.json")


def test_file_input_names_the_run(tmp_path):
    parser = build_parser()
    config = config_from_args(parser, parser.parse_args(["--file", str(tmp_path / "mol.xyz")]))
    assert config.input_file == tmp_path / "mol.xyz"
    assert config.name == "mol"


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--spin", "0"], "multiplicity"),
        (["--num-steps", "-1"], "num_steps"),
        (["--clash-threshold", "0"], "clash_threshold"),
        (["--lowmode-prob", "2"], "lowmode_prob"),
        (["--select-rule", "bogus"], "invalid choice"),
        (["--init-method", "bogus"], "invalid choice"),
        (["--use-gradients", "--energy", "gfnff", "--optimizer", "mmff"], "--use-gradients"),
    ],
)
def test_invalid_settings_are_usage_errors(argv, message, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--smiles", "CCCC", *argv])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"init_method": "bogus"}, "init_method"),
        ({"max_conformer_rule": "bogus"}, "max_conformer_rule"),
        ({"num_steps": -1}, "num_steps"),
        ({"multiplicity": 0}, "multiplicity"),
    ],
)
def test_configuration_validates_library_callers_too(kwargs, field):
    with pytest.raises(ValueError, match=field):
        Configuration(smiles="CCCC", **kwargs)


def test_main_hands_the_configuration_to_the_pipeline(tmp_path, monkeypatch):
    from bouquet import pipeline

    seen = {}

    def fake_run(config):
        seen["config"] = config

    monkeypatch.setattr(pipeline, "run", fake_run)
    # Keep main() from reconfiguring the shared "bouquet" logger for later tests.
    monkeypatch.setattr(
        "bouquet.io.setup_logging", lambda out_dir: logging.getLogger("bouquet.test")
    )
    main(
        ["--smiles", "CCCC", "--method", "gfnff", "--energy", "gfn2", "--charge", "1"]
        + ["--spin", "2", "--seed", "3", "--out-dir", str(tmp_path)]
    )
    config = seen["config"]
    # --method sets both roles; an explicit --energy wins for its role.
    assert (config.energy_method, config.optimizer_method) == ("gfn2", "gfnff")
    assert (config.charge, config.multiplicity) == (1, 2)
    assert config.seed == 3 and config.out_dir == tmp_path
    assert (tmp_path / "run_params.json").exists()


def test_empty_path_arguments_mean_not_given():
    config = _config("--out-dir", "", "--conformer-file", "")
    assert config.out_dir is None and config.conformer_file is None
    assert _config("--out-dir", ".").out_dir == Path(".")
