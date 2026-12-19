#!/usr/bin/env python
"""Statistics and go/no-go table for the tight-optimizer final-relaxation replay.

Reads ``<out>/results.csv``, ``<out>/meta.json`` and ``<out>/geoms/`` written by
scripts/tight_replay.py and reports, for an arm under test (default ``tric``)
against a baseline arm (default ``lbfgs``):

* timing: paired Wilcoxon signed-rank on total wall time (primary) and on force
  calls, the median speedup (1 - t_arm / t_base) with a bootstrap 95% CI, per
  stage and per dihedral count;
* basin losses: a molecule where the arm ends > 0.01 kcal/mol above the baseline,
  more than the ensemble dedup RMSD away (heavy atoms), or with a changed bond set;
* sanity: the baseline's stage energy drops against the original run's summary CSV.

Only molecules where both stages of both arms finished with status ok enter the
statistics; the rest are listed as failed pairs.

Go criterion (plans/ml_methods_plan.md, 6.9): Wilcoxon p < 0.05 on wall time with a
median speedup >= 20%, no basin losses and no failures of the arm under test. Baseline
failures do not block it, but the verdict says how many pairs they removed.

Usage (repo root):
    pixi run python scripts/tight_replay_analyze.py [--out tight_replay] [--arm tric]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import ase.io
import numpy as np
import pandas as pd
from _bench.units import EV_TO_KCAL
from scipy.stats import wilcoxon

from bouquet.config import ENSEMBLE_RMSD_THRESHOLD
from bouquet.geometry import kabsch_rmsd

ROOT = Path(__file__).resolve().parents[1]
LOSS_KCAL = 0.01  # arm above the baseline by more than this is a basin loss
SANITY_KCAL = 0.01  # baseline vs the original run
GO_P, GO_SPEEDUP = 0.05, 0.20
STAGES = ("pinned", "released")


def _boot_median_ci(x: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, size=(n, len(x)), replace=True), axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def _paired(base: pd.Series, arm: pd.Series) -> dict:
    """Wilcoxon + median speedup for paired per-molecule totals."""
    speedup = 1.0 - arm / base
    lo, hi = _boot_median_ci(speedup.to_numpy())
    p = wilcoxon(base, arm).pvalue if len(base) > 1 and (base != arm).any() else float("nan")
    return {
        "n": len(base),
        "base_median": float(base.median()),
        "arm_median": float(arm.median()),
        "speedup_median": float(speedup.median()),
        "ci_lo": lo,
        "ci_hi": hi,
        "arm_faster": int((arm < base).sum()),
        "p": float(p),
    }


def _fmt(label: str, r: dict, unit: str) -> str:
    return (
        f"{label:<26s} n={r['n']:2d}  base {r['base_median']:8.2f}{unit}  "
        f"arm {r['arm_median']:8.2f}{unit}  speedup {r['speedup_median']:+6.1%} "
        f"[{r['ci_lo']:+6.1%}, {r['ci_hi']:+6.1%}]  faster {r['arm_faster']}/{r['n']}  "
        f"p={r['p']:.2g}"
    )


def _heavy_rmsd(a, b) -> float:
    heavy = a.numbers > 1
    return kabsch_rmsd(a.positions[heavy], b.positions[heavy])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "tight_replay")
    ap.add_argument("--arm", default="tric", help="arm under test")
    ap.add_argument("--baseline", default="lbfgs", help="arm it is compared against")
    a = ap.parse_args()
    arm, base = a.arm, a.baseline

    df = pd.read_csv(a.out / "results.csv")
    df = df[df["arm"].isin([base, arm])]
    meta = json.loads((a.out / "meta.json").read_text())
    print("status counts:")
    print(df.groupby(["arm", "status"]).size().to_string(), "\n")
    # An arm succeeded on a molecule when both of its stages are status ok.
    ok_arm = df.groupby(["name", "arm"])["status"].agg(
        lambda s: len(s) == len(STAGES) and (s == "ok").all()
    )
    ok_arm = ok_arm.unstack("arm").reindex(columns=[base, arm]).fillna(False).astype(bool)
    complete = ok_arm.index[ok_arm.all(axis=1)]
    failed = ok_arm[~ok_arm.all(axis=1)]
    arm_failed, base_failed = int((~failed[arm]).sum()), int((~failed[base]).sum())
    print(
        f"{arm} (arm) vs {base} (base): {len(complete)} molecules with every stage ok  "
        f"({meta.get('host')}, {meta['versions']})"
    )
    if len(failed):
        print(f"failed pairs (excluded from the statistics): {len(failed)} "
              f"({arm} failed {arm_failed}, {base} failed {base_failed})")  # fmt: skip
        rows = df[df["name"].isin(failed.index) & (df["status"] != "ok")]
        print(rows[["name", "arm", "stage", "status", "error"]].to_string(index=False), "\n")
    df = df[df["name"].isin(complete)]

    tot = df.pivot_table(index=["name", "d"], columns="arm", values=["wall_s", "force_calls"],
                         aggfunc="sum").reset_index()  # fmt: skip
    stage = df.pivot_table(index=["name", "stage"], columns="arm", values="wall_s").reset_index()
    out: dict = {"failed_pairs": len(failed), "arm_failed": arm_failed, "base_failed": base_failed}

    print(f"== Timing (per-molecule totals of both stages; speedup = 1 - t_{arm}/t_{base})")
    out["wall"] = _paired(tot[("wall_s", base)], tot[("wall_s", arm)])
    out["calls"] = _paired(tot[("force_calls", base)], tot[("force_calls", arm)])
    print(_fmt("wall time", out["wall"], "s"))
    print(_fmt("force calls", out["calls"], " "))
    for st in ("pinned", "released"):
        s = stage[stage["stage"] == st]
        out[f"wall_{st}"] = _paired(s[base], s[arm])
        print(_fmt(f"wall, {st} stage", out[f"wall_{st}"], "s"))
    print("\n-- by dihedral count (wall time)")
    for d, g in tot.groupby("d"):
        print(_fmt(f"d={d}", _paired(g[("wall_s", base)], g[("wall_s", arm)]), "s"))
    caps = df[df["hit_cap"] == 1].groupby(["arm", "stage"]).size()
    print("\n-- stages that hit TIGHT_MAX_STEPS:", caps.to_dict() or "none")
    drift = df.loc[(df["arm"] == arm) & (df["stage"] == "pinned"), "pin_drift_deg"]
    print(f"-- {arm} pinned-stage dihedral drift: max {drift.max():.2e} deg (pre-check < 1e-4)")
    out["max_pin_drift_deg"] = float(drift.max())

    print(f"\n== Basin check (released stage, {arm} vs {base})")
    rel = df[df["stage"] == "released"].pivot(index="name", columns="arm",
                                              values=["energy_eV", "bonds_changed"])  # fmt: skip
    lb_rows = df[df["arm"] == base]
    capped = lb_rows.groupby("name")["hit_cap"].max().astype(bool)
    rows = []
    for name in rel.index:
        geoms = {arm_: ase.io.read(a.out / "geoms" / f"{name}_{arm_}.xyz") for arm_ in (base, arm)}
        de = (rel.loc[name, ("energy_eV", arm)] - rel.loc[name, ("energy_eV", base)]) * EV_TO_KCAL
        rmsd = _heavy_rmsd(geoms[base], geoms[arm])
        bonds = int(rel.loc[name, ("bonds_changed", arm)])
        # A loss is the arm ending worse: higher in energy, in another basin at no lower
        # energy, or with a changed bond set. Another basin at LOWER energy (typically
        # the baseline stopped by the step cap short of the minimum the arm reached) is
        # listed separately for inspection but is not a loss.
        moved = rmsd > ENSEMBLE_RMSD_THRESHOLD
        loss = []
        if de > LOSS_KCAL:
            loss.append(f"higher by {de:.3f} kcal/mol")
        if moved and de >= -LOSS_KCAL:
            loss.append(f"RMSD {rmsd:.3f} A")
        if bonds:
            loss.append("bond set changed")
        rows.append({
            "name": name, "dE_kcal": de, "rmsd_A": rmsd,
            "base_capped": bool(capped.get(name, False)),
            "loss": "; ".join(loss), "lower_elsewhere": moved and de < -LOSS_KCAL,
        })  # fmt: skip
    basin = pd.DataFrame(rows).set_index("name")
    losses = basin[basin["loss"] != ""]
    elsewhere = basin[basin["lower_elsewhere"]]
    out["basin_losses"] = len(losses)
    out["arm_lower_other_basin"] = len(elsewhere)
    out["arm_lower"] = int((basin["dE_kcal"] < -LOSS_KCAL).sum())
    print(f"{arm} - {base} final energy: median {basin['dE_kcal'].median():+.4f} kcal/mol, "
          f"range [{basin['dE_kcal'].min():+.3f}, {basin['dE_kcal'].max():+.3f}]; "
          f"{arm} lower by > {LOSS_KCAL} on {out['arm_lower']}")  # fmt: skip
    print(
        f"heavy-atom RMSD between arms: median {basin['rmsd_A'].median():.3f} A, "
        f"max {basin['rmsd_A'].max():.3f} A (dedup threshold {ENSEMBLE_RMSD_THRESHOLD})"
    )
    lb_bonds = int(rel[("bonds_changed", base)].sum())
    print(f"{base} bond-set changes: {lb_bonds}")
    print(f"basin losses: {len(losses)}")
    if len(losses):
        print(losses.drop(columns="lower_elsewhere").to_string())
    print(f"{arm} lower AND in another basin (inspect; not a loss): {len(elsewhere)}")
    if len(elsewhere):
        print(elsewhere[["dE_kcal", "rmsd_A", "base_capped"]].to_string())

    print(f"\n== Sanity: {base} stage drops vs the original run's summary CSV")
    A = df[df["arm"] == base].pivot(index="name", columns="stage", values="energy_eV")
    ref = df[df["arm"] == base].groupby("name").first()
    ok = ref["csv_e_e0_constrained"].notna()
    d_pin = (A["pinned"] - ref["e_incumbent_eV"]) - (
        ref["csv_e_e0_constrained"] - ref["csv_e_e0_incumbent"]
    )
    d_rel = (A["released"] - A["pinned"]) - (
        ref["csv_e_e0_unconstrained"] - ref["csv_e_e0_constrained"]
    )
    san = pd.DataFrame({
        "pinned_kcal": d_pin * EV_TO_KCAL, "released_kcal": d_rel * EV_TO_KCAL,
        "capped": capped,
    })[ok]  # fmt: skip
    bad = san[(san[["pinned_kcal", "released_kcal"]].abs() > SANITY_KCAL).any(axis=1)]
    print(
        f"{ok.sum()} molecules with original values; |diff| > {SANITY_KCAL} kcal/mol: "
        f"{len(bad)} ({int(bad['capped'].sum())} of them hit the step cap in this replay)"
    )
    if len(bad):
        print(bad.round(4).to_string())
    out["sanity_mismatches"] = len(bad)

    w = out["wall"]
    go = w["p"] < GO_P and w["speedup_median"] >= GO_SPEEDUP and not len(losses) and not arm_failed
    verdict = "GO" if go else "NO GO"
    if go and base_failed:
        verdict += f" (conditional: {base_failed} pairs with a failed {base} excluded)"
    print(f"\n== GO criterion: p={w['p']:.2g} (< {GO_P}), median speedup "
          f"{w['speedup_median']:.1%} (>= {GO_SPEEDUP:.0%}), basin losses {len(losses)} (0), "
          f"{arm} failures {arm_failed} (0) -> {verdict}")  # fmt: skip
    out["go"] = bool(go)
    (a.out / f"summary_{arm}_vs_{base}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
