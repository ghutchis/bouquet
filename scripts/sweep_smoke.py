#!/usr/bin/env python
"""
Smoke test: does an *obvious, correct* dihedral prior beat no-prior on molecules
where the prior is almost entirely right?

Molecule class: straight-chain alkane diols/diamines/amino-alcohols. Their global
minimum folds the H-bonding ends together, so it is NOT fully extended -- but every
interior C-C-C-C backbone torsion is a predictable staggered/anti minimum. A correct
backbone prior should therefore give an obvious head start.

Three arms (paired by molecule+seed against noprior):
  - noprior : baseline, no PiBO steering.
  - gfn2    : the fitted gfn2_priors.json (whose generic sp3-sp3 entry actually puts
              ~83% of its weight near 0 deg / eclipsed -- backwards for an alkane).
  - ideal   : smoke_priors/ideal_prior.json, a hand-crafted anti-dominant staggered
              backbone prior (the "obvious" prior).

Reuses all the scripts/_bench machinery (run/analyze/traj), so:
  python scripts/sweep_smoke.py run --input smoke_priors/mols.csv \
      --output smoke_priors/smoke.csv --seeds 1234,42,7 --workers 8
  python scripts/sweep_smoke.py analyze smoke_priors/smoke.csv
  python scripts/sweep_smoke.py traj    smoke_priors/smoke_traj.csv --plot-dir smoke_priors
"""

from pathlib import Path

from _bench import cli

REPO = Path(__file__).resolve().parent.parent
GFN2 = str(REPO / "bouquet" / "data" / "gfn2_priors.json")
IDEAL = str(REPO / "smoke_priors" / "ideal_prior.json")

CONFIGURATIONS = {
    "noprior": [],
    "gfn2": ["--priors", GFN2],
    "ideal": ["--priors", IDEAL],
}
BASELINE_LABEL = "noprior"


if __name__ == "__main__":
    cli.run_sweep_cli(
        list(CONFIGURATIONS),
        BASELINE_LABEL,
        build_configurations=lambda: CONFIGURATIONS,
        description=__doc__,
        gradients_default=False,
        run_help="Run the smoke sweep",
    )
