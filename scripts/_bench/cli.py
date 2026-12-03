"""The run / analyze / traj command line shared by the sweep scripts."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path

from _bench.analysis import analyze, trajectory
from _bench.runner import require_single_surface, run_sweep
from bouquet.calculator import CalculatorFactory

# Energy/optimizer choices come from the calculator registry (installed subset),
# so they track new methods automatically and never offer an unavailable one.
ENERGY_CHOICES = list(CalculatorFactory.available_methods())


PRIORS_FILE_DEFAULT = "bouquet/data/gfn2_priors.json"


def add_run_args(
    parser, config_names, priors_default=PRIORS_FILE_DEFAULT, gradients_default=None
) -> None:
    """Shared 'run' arguments. ``gradients_default``: if not None, add a
    --use-gradients/--no-use-gradients flag with that default; when set, every arm
    gets --use-gradients appended (single-surface check enforced). Sweeps that vary
    gradients per-arm (sweep_gradient) leave it None and manage their own arms."""
    parser.add_argument("--input", required=True, type=Path, help="CSV with smiles,name")
    parser.add_argument("--output", required=True, type=Path, help="Tidy output CSV")
    parser.add_argument(
        "--traj-output",
        type=Path,
        default=None,
        help="Per-evaluation trajectory CSV (default: <output>_traj.csv)",
    )
    parser.add_argument("--seeds", default="1234,12345,3141,314159,42")
    parser.add_argument(
        "--configs", default=None, help=f"Comma-separated subset of: {', '.join(config_names)}"
    )
    parser.add_argument("--priors-file", default=priors_default)
    # Default both methods to gfnff: it is fast and, being a single surface, satisfies
    # the gradient single-surface requirement (energy == optimizer under --relax), so
    # gradients can be enabled across every arm.
    parser.add_argument("--energy", default="gfnff", choices=ENERGY_CHOICES)
    parser.add_argument("--optimizer", default="gfnff", choices=ENERGY_CHOICES)
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--name-column", default="name")
    parser.add_argument("--workers", "-w", type=int, default=1)
    parser.add_argument(
        "--timeout",
        type=float,
        default=1800.0,
        help="Per-trial wall-clock limit in seconds; a trial that "
        "exceeds it is killed and recorded as a failure (some large, "
        "flexible molecules never converge). 0 disables (default 1800).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (config, molecule, seed) trials already in the "
        "output CSV, successes and failures alike",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Re-run only the trials previously recorded as failures: "
        "drop their rows from the summary + trajectory CSVs, then "
        "resume (successful trials are still skipped). Use after a "
        "sweep where some trials timed out or crashed.",
    )
    parser.add_argument(
        "--fail-log-dir",
        type=Path,
        default=None,
        help="Directory for captured logs of FAILED trials "
        "(default: <output stem>_failed/). One file per trial; "
        "returncode 124 means it hit --timeout.",
    )
    parser.add_argument(
        "--no-fail-logs", action="store_true", help="Do not save logs for failed trials"
    )
    parser.add_argument(
        "--single-thread",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pin BLAS/OpenMP to 1 thread per trial so each run is "
        "bit-reproducible from its seed (DEFAULT: on). Multi-threaded "
        "BLAS is non-deterministic and the chaotic BO search amplifies "
        "it (~0.02 eV run-to-run), which breaks the paired (CRN) "
        "comparison and inflates the noise floor. Pass "
        "--no-single-thread for raw speed when reproducibility isn't "
        "needed; recover throughput with more --workers.",
    )
    parser.add_argument(
        "--skip-grad-above-steps",
        type=int,
        default=0,
        help="Predictively skip any --use-gradients arm whose "
        "gradient-GP phase would run more than this many BO steps "
        "for a molecule (estimated from its dihedral count and the "
        "--auto budget), instead of grinding to a timeout. The "
        "gradient GP's per-step cost grows steeply, so large "
        "molecules can run for hours. "
        "0 (default) disables.",
    )
    if gradients_default is not None:
        parser.add_argument(
            "--use-gradients",
            action=argparse.BooleanOptionalAction,
            default=gradients_default,
            help="Append --use-gradients to every arm (gradient-enhanced "
            f"GP; freeze schedule by bouquet default). Default: "
            f"{'on' if gradients_default else 'off'}. Requires "
            "--energy == --optimizer (single surface); --no-use-gradients "
            "runs the value-only GP everywhere.",
        )
    parser.add_argument(
        "--certificate",
        action="store_true",
        help="Log the per-BO-step stopping-rule certificate "
        "(mu_min/alpha_max/lb-grid + e_eval/e_best/n_calls/wall_s) "
        "for every trial and aggregate it into a master CSV "
        "(--certificate-output). Used by the stopping-rule "
        "calibration benchmark.",
    )
    parser.add_argument(
        "--certificate-betas",
        default=None,
        help="Comma-separated beta grid for the certificate lower "
        "bound (default: bouquet's DEFAULT_CERTIFICATE_BETAS). One "
        "lb_b<beta> column is logged per value.",
    )
    parser.add_argument(
        "--certificate-output",
        type=Path,
        default=None,
        help="Master certificate CSV (default <output stem>_cert.csv).",
    )
    parser.add_argument(
        "--certificate-dir",
        type=Path,
        default=None,
        help="Directory for per-trial certificate CSVs (default <output stem>_certfiles/).",
    )
    parser.add_argument(
        "--geometry",
        action="store_true",
        help="Also save, per trial, the geometry at each best-so-far "
        "improvement plus the final relaxed best (multi-frame XYZ "
        "under --geometry-dir), for the RMSD-identity / "
        "distinct-conformer analysis.",
    )
    parser.add_argument(
        "--geometry-dir",
        type=Path,
        default=None,
        help="Directory for per-trial geometry XYZs (default <output stem>_geom/).",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the plan and trial count, then exit"
    )


def accept_multi_input(parser) -> None:
    """Let the single-file ``input`` positional added by ``add_analyze_args`` /
    ``add_traj_args`` accept many files, so an ``analyze <stem>_s*.csv`` glob over a
    distributed SLURM array's per-(seed, arm) output works. Pair with
    ``concat_sweep_csvs`` in the subcommand handler."""
    for action in parser._actions:
        if action.dest == "input":
            action.nargs = "+"
            action.help = "per-(seed, arm) sweep CSV(s); concatenated"


def concat_sweep_csvs(paths, drop_traj: bool = True) -> Path:
    """Concatenate the per-(seed, arm) CSVs a distributed array writes into one tidy CSV
    (``analyze``/``trajectory`` each read a single file). ``drop_traj`` filters out
    ``*_traj.csv`` so an ``analyze <stem>_s*.csv`` glob that also matched the trajectory
    files still works."""
    import tempfile

    import pandas as pd

    files = [p for p in paths if not (drop_traj and str(p).endswith("_traj.csv"))]
    if not files:
        sys.exit("no input CSVs (after dropping _traj files)")
    if len(files) == 1:
        return Path(files[0])  # nothing to concatenate: read it as written
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    fd, tmp_name = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    tmp = Path(tmp_name)
    df.to_csv(tmp, index=False)
    return tmp


def add_analyze_args(parser) -> None:
    parser.add_argument("input", type=Path, help="Tidy sweep CSV from 'run'")
    parser.add_argument(
        "--baseline", default=None, help="Override the baseline config label for paired comparisons"
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-3,
        help="Energy tolerance (eV) for win/improvement (default 1e-3)",
    )
    parser.add_argument(
        "--max-abs-e",
        type=float,
        default=5.0,
        help="Exclude trials with |E-E0| above this many eV from energy "
        "stats as broken geometries (default 5.0)",
    )
    parser.add_argument(
        "--dihedral-bins",
        default="3,6",
        help="Comma-separated upper edges for num_dihedrals strata; "
        "'3,6' => bins (0,3], (3,6], (6,inf) (default '3,6')",
    )
    parser.add_argument(
        "--suitability",
        type=Path,
        default=None,
        help="Optional manifest CSV (name,max_spec,...) from "
        "scripts/cat_suitability.py. When given, the paired gain is also "
        "stratified by max_spec (repeat structure) with a parallel "
        "Spearman rho(gain, max_spec) per config -- the axis that "
        "predicts the category move's win (vs raw num_dihedrals).",
    )
    parser.add_argument(
        "--maxspec-bins",
        default="4,7",
        help="Comma-separated upper edges for max_spec strata (with "
        "--suitability); '4,7' => (0,4], (4,7], (7,inf) (default '4,7')",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional path to write the per-config summary CSV",
    )


def add_traj_args(parser) -> None:
    parser.add_argument("input", type=Path, help="Trajectory CSV from 'run' (..._traj.csv)")
    parser.add_argument(
        "--baseline", default=None, help="Override the baseline config label for paired comparisons"
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-3,
        help="Energy tolerance (eV) for a paired win (default 1e-3)",
    )
    parser.add_argument(
        "--max-abs-e",
        type=float,
        default=5.0,
        help="Drop trials whose final best_so_far < -this (eV) as broken geometries (default 5.0)",
    )
    parser.add_argument(
        "--checkpoints",
        default="0.25,0.5,0.75,1.0",
        help="Comma-separated budget fractions for the table (default '0.25,0.5,0.75,1.0')",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("."),
        help="Directory for output PDFs: traj_aggregate.pdf plus "
        "per_molecule/traj_<name>.pdf (default '.')",
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="Skip the PDFs; print the checkpoint table only"
    )


def run_sweep_cli(
    config_names: list[str],
    build_configurations: Callable[[], dict[str, list[str]]] | None,
    baseline_label: str,
    description: str | None = None,
    single_surface: bool = False,
    *,
    run: Callable[[argparse.Namespace], None] | None = None,
    configure_run: Callable[[argparse.ArgumentParser], None] | None = None,
    gradients_default: bool | None = None,
    run_help: str = "Run the sweep",
) -> None:
    """Full run/analyze/traj command-line front-end for a sweep script.

    The run/analyze/traj subcommand wiring is identical across the sweep scripts, so it
    lives here: a script collapses to its ``CONFIG_NAMES``, ``build_configurations``
    (arm -> extra CLI args) and baseline label. ``single_surface=True`` runs the
    energy==optimizer check before the sweep (needed by gradient arms). A script whose
    ``run`` needs more adds its flags with ``configure_run(parser)`` and/or replaces the
    default sweep with ``run(args)``; ``gradients_default`` is passed to
    :func:`add_run_args`. The distributed SLURM array writes one CSV per (seed, arm);
    ``analyze``/``traj`` accept the glob and concatenate (dropping ``*_traj.csv`` for
    ``analyze``). Usage::

        if __name__ == "__main__":
            run_sweep_cli(CONFIG_NAMES, build_configurations, BASELINE_LABEL,
                          description=__doc__, single_surface=True)
    """

    def _run(args: argparse.Namespace) -> None:
        if single_surface:
            require_single_surface(args.energy, args.optimizer)
        run_sweep(args, build_configurations())

    def _analyze(args: argparse.Namespace) -> None:
        args.input = concat_sweep_csvs(args.input, drop_traj=True)
        analyze(args, baseline_label)

    def _traj(args: argparse.Namespace) -> None:
        args.input = concat_sweep_csvs(args.input, drop_traj=False)
        trajectory(args, baseline_label)

    p = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help=run_help)
    add_run_args(r, config_names, gradients_default=gradients_default)
    if configure_run is not None:
        configure_run(r)
    r.set_defaults(func=run if run is not None else _run)

    a = sub.add_parser("analyze", help="Summarize sweep CSV(s) from the array")
    add_analyze_args(a)
    accept_multi_input(a)
    a.set_defaults(func=_analyze)

    t = sub.add_parser("traj", help="Anytime best-energy-vs-budget curves + plots")
    add_traj_args(t)
    accept_multi_input(t)
    t.set_defaults(func=_traj)

    args = p.parse_args()
    args.func(args)
