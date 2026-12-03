"""The sweep harness in scripts/_bench: resume/retry bookkeeping and budget prediction."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _bench import manifest, runner  # noqa: E402


def _write(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _keys(path: Path) -> list[tuple]:
    with open(path, newline="") as f:
        return [(r["config"], r["name"], r["seed"]) for r in csv.DictReader(f)]


@pytest.fixture
def sweep(tmp_path):
    out, traj = tmp_path / "s.csv", tmp_path / "s_traj.csv"
    _write(
        out,
        ["config", "name", "seed", "success"],
        [
            {"config": "a", "name": "m1", "seed": 1, "success": 1},
            {"config": "a", "name": "m2", "seed": 1, "success": 0},
        ],
    )
    # m3 has trajectory rows but no summary row: an attempt killed mid-write.
    _write(
        traj,
        ["config", "name", "seed"],
        [{"config": "a", "name": n, "seed": 1} for n in ("m1", "m2", "m3")],
    )
    return out, traj


def test_retry_dry_run_reports_without_rewriting(sweep):
    out, traj = sweep
    before = (out.read_text(), traj.read_text())
    assert runner.drop_failed(out, traj, apply=False) == {("a", "m2", "1")}
    assert (out.read_text(), traj.read_text()) == before


def test_retry_drops_failed_rows_everywhere(sweep):
    out, traj = sweep
    runner.drop_failed(out, traj)
    assert _keys(out) == [("a", "m1", "1")]
    assert ("a", "m2", "1") not in _keys(traj)


def test_resume_drops_rows_of_incomplete_trials(sweep):
    out, traj = sweep
    assert runner.drop_orphan_rows(out, traj) == 1
    assert _keys(traj) == [("a", "m1", "1"), ("a", "m2", "1")]


def test_budget_prediction_matches_the_cli_filtering():
    pytest.importorskip("rdkit")
    # Butane under --relax: the two methyl rotors are dropped, leaving one dihedral.
    assert manifest.dihedral_count("CCCC") == 1
    assert manifest.dihedral_count("CCCC", drop_h_c3=False) == 3
    assert isinstance(manifest.predict_bo_budget("CCCC"), int)


def test_trajectory_parser_reads_every_initial_guess_label():
    from _bench.logparse import parse_trajectory

    log = "\n".join(
        [
            "x - INFO - Evaluated planned initial guess   1/3. Energy-E0:    -0.100000",
            "x - INFO - Evaluated prior-peak guess   2/3. Energy-E0:    -0.200000",
            "x - INFO - Evaluated random initial guess   3/3. Energy-E0:     0.300000",
            "x - INFO - Evaluated provided conformer   1/1. Energy-E0:    -0.400000",
            "x - INFO - Evaluated energy in step   1/2. Energy-E0:    -0.500000",
            "x - INFO - Performed final relaxation with dihedral constraints. E: 1. E-E0: -9.0",
        ]
    )
    assert parse_trajectory(log) == [
        ("init", -0.1),
        ("init", -0.2),
        ("init", 0.3),
        ("init", -0.4),
        ("bo", -0.5),
    ]
