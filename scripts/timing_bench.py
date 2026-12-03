#!/usr/bin/env python
"""Timing benchmark: wall-clock cost vs molecular size, broken down by phase.

Runs a fixed BO budget (default 300 steps) on the polyalanine oligomer size ladder
(polyalanine_n2..n8, d=11..35) with per-step certificate logging ON, so the cost of
each phase is recorded for every step:

  t_eval    -- GFN2 energy + relaxation      (the "GFN2" bucket)
  t_gp_fit  -- GP construction + fit/condition (the "GP" bucket)
  t_acq     -- acquisition build + optimize_acqf (the "acquisition" bucket)
  t_select  -- t_gp_fit + t_acq + certificate overhead (the residual = "other")
  wall_s    -- cumulative loop wall-time (gives the 50/100/.../300-step checkpoints)

Two arms are profiled (a subset of high_d_phaseC.py's, to keep the comparison to the
reference vs the production collective-move arm):

  base    -- Phase A only: dim_scaled prior + grad_s50 (the reference).
  cat_pca -- base + category-tied + PCA low-mode collective moves (production arm).

Unlike the phase-C sweep this forces a FIXED --num-steps (via num_steps_fn) instead of
the tiered --auto budget, so every molecule runs the same number of BO steps and the
wall-time-vs-size curves are directly comparable. Certificate output is always on.

  python scripts/timing_bench.py run --input smiles/timing-ala.csv \
      --output timing/timing.csv --seeds 1,2,3 --configs base,cat_pca \
      --energy gfn2 --optimizer gfn2 --num-steps 300 --workers 6 --timeout 0
  python scripts/timing_bench.py analyze timing/timing_s*.csv
"""

import argparse

from _bench import cli, runner
from high_d_phaseC import build_configurations  # noqa: E402

CONFIG_NAMES = ["base", "cat_pca"]
BASELINE_LABEL = "base"
DEFAULT_STEPS = 300


def _run(args: argparse.Namespace) -> None:
    runner.require_single_surface(args.energy, args.optimizer)
    configs = {k: v for k, v in build_configurations().items() if k in CONFIG_NAMES}
    # base is a PURE gradient-BO reference: pin the collective moves OFF so every
    # step is a standard logged step (bouquet otherwise auto-enables low-mode moves
    # at prob 0.5 for d >= 12 -- see config.HIGH_D_DIHEDRAL_THRESHOLD -- whose time
    # would then land only in the separate t_collective bucket). cat_pca keeps its
    # own explicit --lowmode-prob/--category-prob, so it still exercises (and now
    # logs) the collective moves.
    configs["base"] = configs["base"] + ["--lowmode-prob", "0", "--category-prob", "0"]
    # Certificate logging is the whole point of this benchmark -- force it on.
    args.certificate = True
    n = args.num_steps
    runner.run_sweep(args, configs, num_steps_fn=lambda _smiles: n)


def _configure_run(r) -> None:
    r.add_argument(
        "--num-steps",
        type=int,
        default=DEFAULT_STEPS,
        help=f"Fixed BO steps per molecule (default {DEFAULT_STEPS}); "
        "overrides --auto so every size runs the same budget.",
    )


if __name__ == "__main__":
    cli.run_sweep_cli(
        CONFIG_NAMES,
        None,
        BASELINE_LABEL,
        description=__doc__,
        configure_run=_configure_run,
        run=_run,
        run_help="Run the timing benchmark",
    )
