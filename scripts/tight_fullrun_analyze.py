#!/usr/bin/env python
"""Paired statistics for full bouquet runs, L-BFGS vs TRIC tight relaxations.

Reads ``<out>/results.csv`` and ``<out>/geom/`` from scripts/tight_fullrun.py and
reports, over (molecule, seed) pairs where both arms finished:

* integrity: the two geometry trails must agree frame for frame up to the final
  frame (the tight optimizer acts only after the search), else the pair is excluded;
* timing: paired Wilcoxon and median speedup on total wall time and on ``tight_s``;
* outcome: final energy difference and the hit rate against the CREST GFN2
  references (final energy within ``--eps`` kcal/mol of E*, as in stop_rules.py).

Promotion rule (plans/ml_methods_plan.md, 6.9): wall time improves significantly and
the hit rate does not drop.

Usage (repo root):
    pixi run python scripts/tight_fullrun_analyze.py --reference-dir \\
        ~/Devel/bouquet/stop_bench_gfn2/reference_gfn2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from _bench.analysis import paired_speedup
from _bench.refset import ReferenceSet
from _bench.units import EV_TO_KCAL

ROOT = Path(__file__).resolve().parents[1]


def _pre_final(path: Path) -> str:
    text = path.read_text()
    cut = text.find("kind=final")
    return text[: text.rfind("\n", 0, cut) + 1] if cut >= 0 else text


def _paired(lb: pd.Series, tr: pd.Series, label: str) -> str:
    r = paired_speedup(lb, tr)
    return (
        f"{label:<22s} n={r['n']:2d}  lbfgs {r['base_median']:8.1f}s  "
        f"tric {r['arm_median']:8.1f}s  speedup {r['speedup_median']:+6.1%} "
        f"[{r['ci_lo']:+6.1%}, {r['ci_hi']:+6.1%}]  faster {r['arm_faster']}/{r['n']}  "
        f"p={r['p']:.2g}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "tight_fullrun")
    ap.add_argument("--reference-dir", type=Path, default=None, help="reference_gfn2/<name>.json")
    ap.add_argument("--eps", type=float, default=0.5, help="hit tolerance, kcal/mol")
    a = ap.parse_args()

    df = pd.read_csv(a.out / "results.csv")
    ok = df[(df["returncode"] == 0) & df["final_energy_eV"].notna()]
    failed = df[~df.index.isin(ok.index)]
    if len(failed):
        print(f"failed runs: {len(failed)}\n{failed[['name', 'seed', 'arm', 'returncode']]}\n")
    wide = ok.pivot(index=["name", "d", "seed"], columns="arm",
                    values=["wall_s", "tight_s", "tight_count", "tight_fallbacks",
                            "final_energy_eV", "start_energy_eV"]).dropna()  # fmt: skip
    wide.columns = [f"{v}_{arm}" for v, arm in wide.columns]
    wide = wide.reset_index()

    same = []
    for r in wide.itertuples():
        trails = [a.out / "geom" / f"{arm}_{r.name}_seed{r.seed}.xyz" for arm in ("lbfgs", "tric")]
        same.append(_pre_final(trails[0]) == _pre_final(trails[1]))
    wide["search_identical"] = same
    diverged = wide[~wide["search_identical"]]
    print(f"{len(wide)} complete pairs; search diverged before the final frame on "
          f"{len(diverged)}: {list(diverged['name'])}")  # fmt: skip
    wide = wide[wide["search_identical"]]
    fb = int(wide["tight_fallbacks_tric"].sum())
    print(f"TRIC tight relaxations that fell back to L-BFGS: {fb}\n")

    print("== Timing (per run; speedup = 1 - t_tric/t_lbfgs)")
    print(_paired(wide["wall_s_lbfgs"], wide["wall_s_tric"], "total wall time"))
    print(_paired(wide["tight_s_lbfgs"], wide["tight_s_tric"], "tight relaxations"))
    share = (wide["tight_s_lbfgs"] / wide["wall_s_lbfgs"]).median()
    print(f"tight relaxations' share of an L-BFGS run: median {share:.0%}")
    print("\n-- by dihedral count (total wall time)")
    for d, g in wide.groupby("d"):
        print(_paired(g["wall_s_lbfgs"], g["wall_s_tric"], f"d={d}"))

    print("\n== Outcome")
    de = (wide["final_energy_eV_tric"] - wide["final_energy_eV_lbfgs"]) * EV_TO_KCAL
    print(f"final energy, TRIC - L-BFGS: median {de.median():+.4f} kcal/mol, "
          f"range [{de.min():+.3f}, {de.max():+.3f}]; TRIC higher by > 0.01 on "
          f"{(de > 0.01).sum()}, lower by > 0.01 on {(de < -0.01).sum()}")  # fmt: skip
    worse = wide.assign(dE_kcal=de)[de > 0.01][["name", "seed", "dE_kcal"]]
    if len(worse):
        print(worse.round(3).to_string(index=False))
    summary = {"pairs": len(wide), "diverged": len(diverged), "fallbacks": fb}

    if a.reference_dir is not None:
        e_star_abs = ReferenceSet.load(a.reference_dir.expanduser()).e_star_abs_ev()
        hits = {"lbfgs": 0, "tric": 0}
        n_ref = 0
        for r in wide.itertuples():
            e_star = e_star_abs.get(r.name)
            if e_star is None:
                continue
            n_ref += 1
            for arm in hits:
                gap = (getattr(r, f"final_energy_eV_{arm}") - e_star) * EV_TO_KCAL
                hits[arm] += gap <= a.eps
        print(f"hit rate vs CREST (within {a.eps} kcal/mol), {n_ref} pairs with a reference: "
              f"L-BFGS {hits['lbfgs']}/{n_ref}, TRIC {hits['tric']}/{n_ref}")  # fmt: skip
        summary["hits"] = {**hits, "n": n_ref}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
