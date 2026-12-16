#!/usr/bin/env python
"""
How many of a molecule's rotatable dihedrals are correlated with a neighbour?

Conformer searches usually treat every rotatable bond as an independent rotor.
This script measures how often that assumption is broken, using the fitted
bivariate priors: each prior pattern is a pair of adjacent dihedrals whose joint
distribution beats the product of its marginals on held-out data, so a match is
a demonstrated correlation, not just a pattern that happens to fit.

Two fractions are recorded per molecule, both over the dihedrals bouquet itself
searches (``detect_dihedrals`` with trivial CH3/NH3+ tops dropped, as in the
production pipeline):

  frac_matched   dihedrals in at least one correlated pair -- the chemistry.
  frac_assigned  dihedrals bouquet's prior actually models jointly. The matcher
                 gives each dihedral to at most one pair, so this is capped by
                 a disjoint pairing and is always <= frac_matched.

  # 1. Census of a SMILES library (shuffled with a fixed seed, so a partial run
  #    with --limit is a random sample):
  python scripts/correlated_coverage.py census --smiles smiles/zinc.smi \
      --out coverage_zinc.csv --workers 8

  # 2. Histogram for the manuscript (one panel per census CSV):
  python scripts/correlated_coverage.py plot coverage_zinc.csv --out coverage.pdf

The census CSV also carries what the bivariate benchmark selection needs
(dihedral count, assigned fraction, Murcko scaffold), so the benchmark set can
be drawn from it directly.
"""

import argparse
import csv
import os
import random
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

# numpy before torch: on some macOS pixi envs a bare `import torch` aborts with
# a duplicate-libomp error, and spawned pool workers re-import this module first.
import numpy  # noqa: E402, F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_PRIORS = (
    Path(__file__).resolve().parents[1] / "bouquet" / "data" / "gfn2_bivariate_priors.json"
)

FIELDS = [
    "name",
    "smiles",
    "status",
    "charge",
    "heavy_atoms",
    "n_dihedrals",
    "n_matched",
    "n_assigned",
    "n_pairs",
    "frac_matched",
    "frac_assigned",
    "scaffold",
]

_MATCHER = None
_SEED = 0xF00D


def _load_patterns(priors_path: Path) -> list:
    """The bivariate SMARTS patterns, validated: fail before any output is touched."""
    from bouquet.priors import load_bivariate_priors_from_json

    if not priors_path.is_file():
        sys.exit(f"priors file not found: {priors_path}")
    try:
        patterns = load_bivariate_priors_from_json(priors_path)["smarts"]
    except (ValueError, KeyError) as exc:
        sys.exit(f"could not load bivariate priors from {priors_path}: {exc}")
    if not patterns:
        sys.exit(f"no bivariate SMARTS patterns in {priors_path}")
    return patterns


def _init_worker(patterns: list, seed: int) -> None:
    global _MATCHER, _SEED
    from rdkit import RDLogger

    from bouquet.torsion_types import DihedralPriorMatcher

    RDLogger.DisableLog("rdApp.*")
    _MATCHER = DihedralPriorMatcher([], patterns)
    _SEED = seed


def _matched_dims(matcher, mol, dihedrals) -> set:
    """Every dihedral in at least one correlated pair (no one-pair-per-dihedral rule).

    Mirrors ``DihedralPriorMatcher.match_bivariate`` -- same central-bond
    matching and terminal-offset check -- minus the disjoint claiming.
    """
    from bouquet.torsion_types import TOPOLOGY_DEFINITIONS

    conf = mol.GetConformer() if mol.GetNumConformers() else None
    dims = set()
    for pattern in matcher.bivariate_patterns:
        q = matcher._compiled_bi.get(pattern.smarts)
        if q is None:
            continue
        min_atoms, i1, i2 = TOPOLOGY_DEFINITIONS[pattern.topology]
        for match in mol.GetSubstructMatches(q):
            if len(match) < min_atoms:
                continue
            d1 = tuple(match[i] for i in i1)
            d2 = tuple(match[i] for i in i2)
            k1 = matcher._dihedral_on_bond(dihedrals, d1)
            k2 = matcher._dihedral_on_bond(dihedrals, d2)
            if k1 is None or k2 is None or k1 == k2:
                continue
            if (
                matcher._terminal_offset(conf, d1, dihedrals[k1]) is None
                or matcher._terminal_offset(conf, d2, dihedrals[k2]) is None
            ):
                continue
            dims.update((k1, k2))
    return dims


def _census_one(item):
    name, smi = item
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    from bouquet.topology import detect_dihedrals

    row = dict.fromkeys(FIELDS, "")
    row.update(name=name, smiles=smi)
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        row["status"] = "parse_fail"
        return row
    row["charge"] = Chem.GetFormalCharge(mol)
    row["heavy_atoms"] = mol.GetNumHeavyAtoms()
    try:
        row["scaffold"] = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        row["scaffold"] = smi
    mh = Chem.AddHs(mol)
    # Production counting: relax is on by default, so trivial H-only C3 tops
    # are not searched (pipeline.py: drop_h_c3=config.drop_h_c3 and config.relax).
    dihedrals = [tuple(d.chain) for d in detect_dihedrals(mh, drop_h_c3=True)]
    nd = len(dihedrals)
    row["n_dihedrals"] = nd

    any_hit = nd >= 2 and any(
        mh.HasSubstructMatch(q) for q in _MATCHER._compiled_bi.values() if q is not None
    )
    if any_hit:
        # Terminal offsets are measured off a geometry, so pairs that differ
        # from bouquet's canonical quartet need a conformer to resolve.
        if AllChem.EmbedMolecule(mh, randomSeed=_SEED) != 0:
            row["status"] = "embed_fail"
            return row
        assigned = _MATCHER.match_bivariate(mh, dihedrals)
        matched = _matched_dims(_MATCHER, mh, dihedrals)
        n_assigned = len({d for pair in assigned for d in pair})
        n_pairs = len(assigned)
        n_matched = len(matched)
    else:
        n_assigned = n_pairs = n_matched = 0

    row.update(
        status="ok",
        n_matched=n_matched,
        n_assigned=n_assigned,
        n_pairs=n_pairs,
        frac_matched=f"{n_matched / nd:.4f}" if nd else "",
        frac_assigned=f"{n_assigned / nd:.4f}" if nd else "",
    )
    return row


def census(a) -> None:
    from multiprocessing import Pool

    items = []
    with a.smiles.open() as fh:
        for i, line in enumerate(fh):
            parts = line.split()
            if parts:
                items.append((parts[1] if len(parts) > 1 else f"mol{i:06d}", parts[0]))
    random.Random(a.seed).shuffle(items)
    if a.limit:
        items = items[: a.limit]
    print(f"{len(items)} molecules from {a.smiles} (shuffle seed {a.seed})", flush=True)

    patterns = _load_patterns(a.priors)
    print(f"{len(patterns)} bivariate patterns from {a.priors}", flush=True)

    n = 0
    with (
        a.out.open("w", newline="") as fh,
        Pool(a.workers, initializer=_init_worker, initargs=(patterns, a.seed)) as pool,
    ):
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        # imap keeps the shuffled order, so a truncated file is still a random sample.
        for row in pool.imap(_census_one, items, chunksize=16):
            w.writerow(row)
            n += 1
            if n % 2000 == 0:
                fh.flush()
                print(f"  {n}/{len(items)}", flush=True)
    print(f"wrote {a.out}")


def _load_fractions(path: Path, column: str, min_dihedrals: int):
    import numpy as np

    rows = [r for r in csv.DictReader(path.open()) if r["status"] == "ok"]
    rows = [r for r in rows if int(r["n_dihedrals"]) >= min_dihedrals]
    # A molecule with no rotors has no fraction (blank); 0.0 is a real value.
    x = np.array([float(r[column]) for r in rows if r[column].strip()])
    if len(x) == 0:
        sys.exit(
            f"{path}: no molecules with status ok, n_dihedrals >= {min_dihedrals} "
            f"and a defined {column}"
        )
    return x


def plot(a) -> None:
    """One histogram panel per census CSV, stacked on a shared x-axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = a.labels or [p.stem for p in a.csv]
    if len(labels) != len(a.csv):
        sys.exit("--labels needs one label per CSV")

    ink, ink2, base, grid = "#1f1f1f", "#666666", "#c2c2c2", "#e7e7e7"
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.edgecolor": base,
            "axes.labelcolor": ink,
            "xtick.color": ink2,
            "ytick.color": ink2,
            "pdf.fonttype": 42,
        }
    )
    n_panels = len(a.csv)
    fig, axes = plt.subplots(
        n_panels, 1, figsize=(3.4, 1.0 + 1.45 * n_panels), sharex=True, squeeze=False
    )
    # Fractions are k/d with small d, so centre one bin on each tenth: an exact
    # 0.5 then sits mid-bin instead of on an edge.
    edges = np.linspace(-0.05, 1.05, 12)
    centres = 0.5 * (edges[:-1] + edges[1:])
    ymax = 0.0
    stats = []
    for path in a.csv:
        x = _load_fractions(path, a.column, a.min_dihedrals)
        pct = 100.0 * np.histogram(x, bins=edges)[0] / len(x)
        stats.append((x, pct))
        ymax = max(ymax, pct.max())

    for ax, label, (x, pct) in zip(axes[:, 0], labels, stats):
        med = float(np.median(x))
        ax.bar(centres, pct, width=0.1, color="#257de0", edgecolor="white", linewidth=1.0)
        ax.axvline(med, color=ink, linewidth=0.8, linestyle=(0, (3, 2)))
        ax.set_title(label, loc="left", fontsize=8, color=ink, pad=3)
        # Stats in the corner away from the median, so neither the line nor the
        # tall bars run through the text.
        left = med > 0.5
        ax.text(
            -0.05 if left else 1.05,
            ymax * 1.06,
            f"n = {len(x):,} molecules\n"
            f"{100 * (x > 0).mean():.0f}% with a correlated pair\n"
            f"median {med:.2f} (dashed)",
            color=ink2,
            ha="left" if left else "right",
            va="top",
            linespacing=1.3,
        )
        ax.set_ylim(0, ymax * 1.1)
        ax.set_ylabel("Molecules (%)")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.yaxis.grid(True, color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        print(
            f"{label}: n={len(x)} (n_dihedrals >= {a.min_dihedrals}), median {med:.3f}, "
            f"mean {x.mean():.3f}, >0 {100 * (x > 0).mean():.1f}%, "
            f">=0.5 {100 * (x >= 0.5).mean():.1f}%"
        )

    ax = axes[-1, 0]
    ax.set_xlim(-0.08, 1.08)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel(
        {
            "frac_matched": "Fraction of rotatable dihedrals in a correlated pair",
            "frac_assigned": "Fraction of dihedrals modelled jointly",
        }[a.column]
    )
    fig.tight_layout(h_pad=0.6)
    fig.savefig(a.out)
    print(f"wrote {a.out}")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("census", help="Per-molecule correlated-dihedral coverage")
    c.add_argument("--smiles", required=True, type=Path, help="SMILES [name] per line")
    c.add_argument("--out", required=True, type=Path)
    c.add_argument("--priors", type=Path, default=DEFAULT_PRIORS)
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--limit", type=int, default=0, help="first N after shuffling (0 = all)")
    c.add_argument("--seed", type=int, default=20261216, help="shuffle + embedding seed")
    c.set_defaults(func=census)

    q = sub.add_parser("plot", help="Histogram of the coverage fraction")
    q.add_argument("csv", type=Path, nargs="+", help="census CSV(s); one panel each")
    q.add_argument("--labels", nargs="+", default=None, help="panel labels, one per CSV")
    q.add_argument("--out", type=Path, default=Path("correlated_coverage.pdf"))
    q.add_argument("--column", choices=["frac_matched", "frac_assigned"], default="frac_matched")
    q.add_argument(
        "--min-dihedrals",
        type=int,
        default=2,
        help="a pair needs two dihedrals; smaller molecules are left out",
    )
    q.set_defaults(func=plot)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
