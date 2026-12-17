#!/usr/bin/env python
"""End-to-end A/B of GP covariance arms: does a kernel change find better conformers?

Compares the shipped product kernel (one shared lengthscale) against two
per-torsion variants, paired on the same code, molecules and seeds:

    product        the shipped kernel
    ard            per-torsion lengthscales
    hierarchical   per-torsion log-deviations shrunk toward a shared baseline

Every arm uses the gradient GP by default; --no-use-gradients runs the value-only
GP everywhere, and --core-first runs every arm through the two-stage search.

WHY NOT ADDITIVE OR PAIRWISE. A first-order additive component and two pairwise ("trellis")
variants were also built and run through this harness. The additive term won
held-out prediction decisively -- +0.25 to +0.30 nats on 93% of 509 trials,
uniform across d=5-12 and n=50-200 -- and then LOST end-to-end, finishing +0.41
kcal/mol above product on 63% of paired trials, with the deficit growing from
+0.51 at step 25 to +0.88 at step 400. That growth is the over-exploitation
signature: a sharper posterior has smaller sigma, so expected improvement stops
exploring. Predictive accuracy and search utility are anti-correlated for this
surrogate, which is exactly why this end-to-end harness exists and why a
cross-validation win is not sufficient grounds to change the default.
ARD was the only arm never worse than product (54-59% of cells better at every
budget) but was not significant at the endpoint (p=0.94), so it stays a flag.

Running one arm and diffing against the stored stop_bench_gfn2 results would be
wrong: those predate the clash constraint, the bond-formation species guard, the
collective-move guards and the calculator reset, all of which hit the d>=8 regime
under test.

Budget is a FIXED matched number of BO steps rather than the production --auto
table. --auto reaches 2000 steps by d=11, which measures out at ~8400 CPU-hours
for 2 arms x 3 seeds (~4200 per arm). A matched budget also isolates the kernel
at equal cost, and because the certificate logs e_best every step, one run yields
the whole anytime curve, so the arms can be compared at every smaller budget too.

Usage (mirrors stop_benchmark.py; shared machinery in scripts/_bench):

  python scripts/kernel_bench.py run --input smiles/stopbench-500.smi \\
      --output ab.csv --seeds 1 --num-steps 400 --workers 16
  python scripts/kernel_bench.py analyze ab.csv
  python scripts/kernel_bench.py traj ab_traj.csv
"""

import argparse

from _bench import cli, runner

CONFIG_NAMES = ["product", "ard", "hierarchical"]
BASELINE_LABEL = "product"

# The arms differ by exactly one flag (--kernel). Everything else -- surface,
# gradients (appended by the harness unless --no-use-gradients), priors, collective-move autodefaults, clash constraint, species guard --
# is held identical, which is the entire point of the paired design.
ARMS = {
    # the shipped kernel: product of per-torsion periodic kernels, ONE lengthscale
    "product": ["--priors", "--kernel", "product"],
    # per-torsion lengthscales; identical to product at initialization, so the
    # differentiation has to be learned -- the arm most exposed to overfitting at
    # small budgets.
    "ard": ["--priors", "--kernel", "ard"],
    # partially-pooled ARD: shared baseline l_0 + Normal(0, 0.75) shrunk per-torsion
    # log-deviations; behaves like product when data is sparse and splits where supported.
    "hierarchical": ["--priors", "--kernel", "hierarchical"],
}


def run(args: argparse.Namespace) -> None:
    # The certificate is what makes the anytime comparison possible (e_best per
    # step); the geometry trail is what lets the RMSD-identity criterion score
    # against the CREST reference. Both are the point of the run, so force them on.
    args.certificate = True
    args.geometry = True

    extra = ["--core-first"] if args.core_first else []
    arms = {k: v + extra for k, v in ARMS.items()}
    steps = args.num_steps
    runner.run_sweep(args, arms, num_steps_fn=lambda smiles: steps)


def _configure_run(r) -> None:
    # Score on the same surface as the CREST reference, as the stopping-rule work does.
    r.set_defaults(energy="gfn2", optimizer="gfn2")
    r.add_argument(
        "--num-steps",
        type=int,
        default=400,
        help="Fixed BO-step budget for EVERY arm (default 400). Matched "
        "budget is the comparison; the certificate still yields the "
        "anytime curve below it.",
    )
    r.add_argument(
        "--core-first",
        action="store_true",
        help="Pass --core-first to every arm (two-stage core/external search).",
    )


if __name__ == "__main__":
    cli.run_sweep_cli(
        CONFIG_NAMES,
        BASELINE_LABEL,
        description=__doc__,
        configure_run=_configure_run,
        run=run,
        run_help="Run kernel arms, paired",
        gradients_default=True,
    )
