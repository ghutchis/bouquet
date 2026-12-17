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
cell is a random draw. Each Murcko scaffold is used at most once in the whole
set. A greedy pass in census order picks the molecules; if that leaves a cell
short, scaffolds are re-assigned between cells (augmenting paths) so a quota is
always filled when any distinct-scaffold assignment can fill it. Quotas that no
assignment can fill are reported as shortfalls -- the set is then best-effort,
not balanced.

Names are made unique within the output (the sweep keys trials on name), with
the census name kept in ``source_name``.
"""

import argparse
import csv
import sys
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

    # Every eligible molecule per (d, pairs) cell, in census (random) order.
    eligible: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row_no, r in enumerate(csv.DictReader(a.census.open())):
        r["_row"] = row_no
        if r["status"] != "ok" or not r["n_dihedrals"]:
            continue
        d, k = int(r["n_dihedrals"]), int(r["n_pairs"])
        # d = 0 has no dose (the fraction is undefined), so it is never eligible.
        if d == 0 or not (a.min_dihedrals <= d <= a.max_dihedrals):
            continue
        if int(r["heavy_atoms"]) > a.max_heavy:
            continue
        eligible[(d, k)].append(r)

    def quota(cell: tuple[int, int]) -> int:
        return a.controls if cell[1] == 0 else a.per_cell

    # First molecule of each scaffold, per cell: a scaffold is the shared resource.
    first: dict[tuple[int, int], dict[str, dict]] = {}
    for cell, rs in eligible.items():
        first[cell] = {}
        for r in rs:
            first[cell].setdefault(r["scaffold"], r)

    owner: dict[str, tuple[int, int]] = {}  # scaffold -> cell that uses it
    chosen: dict[tuple[int, int], list[str]] = defaultdict(list)  # cell -> scaffolds

    # Greedy pass in census order (the original selection, kept when it suffices).
    in_order = sorted(
        ((r, cell) for cell, rs in eligible.items() for r in rs), key=lambda t: t[0]["_row"]
    )
    for r, cell in in_order:
        sc = r["scaffold"]
        if sc not in owner and len(chosen[cell]) < quota(cell):
            owner[sc] = cell
            chosen[cell].append(sc)

    def augment(cell: tuple[int, int], seen: set[str]) -> bool:
        """Give ``cell`` one more scaffold, moving others between cells if needed."""
        for sc in first[cell]:
            if sc in seen or sc in chosen[cell]:
                continue
            seen.add(sc)
            other = owner.get(sc)
            if other is None or augment(other, seen):
                if other is not None:
                    chosen[other].remove(sc)
                owner[sc] = cell
                chosen[cell].append(sc)
                return True
        return False

    for cell in sorted(eligible):
        while len(chosen[cell]) < quota(cell) and augment(cell, set()):
            pass

    rows = [
        first[cell][sc]
        for cell in sorted(eligible)
        for sc in sorted(chosen[cell], key=lambda sc: first[cell][sc]["_row"])
    ]

    used: set[str] = set()
    with a.out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "smiles",
                "name",
                "num_dihedrals",
                "n_pairs",
                "frac_assigned",
                "heavy_atoms",
                "source_name",
            ]
        )
        for r in rows:
            name, i = r["name"], 2
            while name in used:
                name, i = f"{r['name']}_{i}", i + 1
            used.add(name)
            w.writerow(
                [
                    r["smiles"],
                    name,
                    r["n_dihedrals"],
                    r["n_pairs"],
                    r["frac_assigned"],
                    r["heavy_atoms"],
                    r["name"],
                ]
            )

    print(f"{len(rows)} molecules -> {a.out}")
    print("  d  pairs  frac  n  quota  eligible(scaffolds)")
    short = []
    for cell in sorted(eligible):
        d, k = cell
        n, q = len(chosen[cell]), quota(cell)
        print(f"  {d}  {k:5d}  {2 * k / d:.2f}  {n:2d}  {q:5d}  {len(first[cell])}")
        if n < q:
            short.append((cell, n, q, len(first[cell])))
    if short:
        print("SHORTFALL: the set is best-effort, not balanced:", file=sys.stderr)
        for (d, k), n, q, ns in short:
            print(
                f"  d={d} pairs={k}: {n}/{q} ({ns} distinct scaffolds eligible, "
                "no assignment fills the quota)",
                file=sys.stderr,
            )
    else:
        print("every populated cell is at quota")


if __name__ == "__main__":
    main()
