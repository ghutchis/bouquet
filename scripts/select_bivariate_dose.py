#!/usr/bin/env python
"""
Select molecules for a dose-response test of the bivariate priors.

The question is not only whether the correlated priors help on average, but
whether any gain grows with the share of a molecule's dihedrals they model.
So the set spans that share instead of selecting for a high one: molecules are
drawn in equal numbers from every (dihedral count, number of assigned pairs)
cell in a coverage census (``correlated_coverage.py census``). Holding the
dihedral count fixed while the pair count varies separates "more correlated"
from "larger molecule".

A few zero-pair molecules are added as controls. Their bivariate and univariate
runs should be identical, which checks the harness; they carry no dose-response
information and are excluded from the regression.

    python scripts/select_bivariate_dose.py coverage_zinc_fitted.csv \
        --out bench_bivariate_dose.csv --per-cell 12 --controls 2

The census is in seeded-shuffled order, so taking the first molecules of each
cell is a random draw. Scaffolds are deduplicated, first one kept.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("census", type=Path, help="census CSV from correlated_coverage.py")
    p.add_argument("--out", type=Path, required=True, help="smiles,name CSV for the sweep")
    p.add_argument("--min-dihedrals", type=int, default=4)
    p.add_argument("--max-dihedrals", type=int, default=8)
    p.add_argument("--per-cell", type=int, default=12, help="molecules per (d, pairs) cell")
    p.add_argument("--controls", type=int, default=2, help="zero-pair molecules per d")
    p.add_argument(
        "--max-heavy",
        type=int,
        default=45,
        help="heavy-atom cap, a cost limit applied to every cell alike",
    )
    a = p.parse_args()

    cells: dict[tuple[int, int], list[dict]] = defaultdict(list)
    seen: set[str] = set()
    for r in csv.DictReader(a.census.open()):
        if r["status"] != "ok" or not r["n_dihedrals"]:
            continue
        d, k = int(r["n_dihedrals"]), int(r["n_pairs"])
        if not (a.min_dihedrals <= d <= a.max_dihedrals) or int(r["heavy_atoms"]) > a.max_heavy:
            continue
        if r["scaffold"] in seen:
            continue
        want = a.controls if k == 0 else a.per_cell
        if len(cells[(d, k)]) < want:
            seen.add(r["scaffold"])
            cells[(d, k)].append(r)

    rows = [r for key in sorted(cells) for r in cells[key]]
    with a.out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["smiles", "name", "num_dihedrals", "n_pairs", "frac_assigned", "heavy_atoms"])
        for r in rows:
            w.writerow(
                [
                    r["smiles"],
                    r["name"],
                    r["n_dihedrals"],
                    r["n_pairs"],
                    r["frac_assigned"],
                    r["heavy_atoms"],
                ]
            )

    print(f"{len(rows)} molecules -> {a.out}")
    print("  d  pairs  frac  n")
    for (d, k), rs in sorted(cells.items()):
        print(f"  {d}  {k:5d}  {2 * k / d:.2f}  {len(rs)}")


if __name__ == "__main__":
    main()
