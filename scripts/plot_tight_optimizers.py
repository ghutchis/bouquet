#!/usr/bin/env python
"""Manuscript figures for the tight-relaxation optimizer replay (scripts/tight_replay.py).

Reads ``<out>/results.csv`` and writes, into ``<out>/figures/``:

* ``tight_timing.{pdf,png}`` -- per-molecule histograms of the final relaxation's
  wall time (left) and force calls (right), pinned + released stages summed, one row
  per optimizer on a shared log axis. The baseline's distribution is outlined in
  gray on every other row for reference.
* ``tight_speedup.{pdf,png}`` -- per-molecule speedup over the baseline
  (baseline wall / optimizer wall), one row per optimizer.
* ``tight_summary.csv`` -- the numbers behind the figures (medians, quartiles,
  paired Wilcoxon p against the baseline).

Only molecules every plotted arm finished (status ok, both stages) are used, so the
comparison is paired. Labels for the Sella and geomeTRIC arms are kept so the
archived manuscript data (4 arms) can be replotted with ``--arms
lbfgs,sella,geometric,tric``; for those, Sella's one-off JAX setup
(``sella_first_use_s`` in meta.json, paid once per process) is not in the
per-molecule times and the figure notes it.

Usage::

    python scripts/plot_tight_optimizers.py --out tight_replay
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

LABELS = {
    "lbfgs": "L-BFGS (ASE)",
    "sella": "Sella (internal)",
    "geometric": "geomeTRIC",
    "tric": "TRIC (bouquet)",
    "sella_cart": "Sella (Cartesian)",
}
# One series hue (identity is carried by each row's label, so color never has to);
# the baseline reference is context gray. Text in text inks, never series color.
SERIES = "#257de0"
CONTEXT = "#8c8c8c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,  # editable text in the PDF
    "savefig.dpi": 300,
})  # fmt: skip


def load(out: Path, arms: list[str], aliases: dict[str, str]):
    """Per-molecule totals {arm: {name: (wall_s, force_calls)}} over both stages."""
    stages: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    with (out / "results.csv").open() as fh:
        for r in csv.DictReader(fh):
            arm = aliases.get(r["arm"], r["arm"])
            if arm in arms:
                stages[(arm, r["name"])][r["stage"]] = r
    totals: dict[str, dict[str, tuple[float, int]]] = {a: {} for a in arms}
    for (arm, name), by_stage in stages.items():
        if set(by_stage) != {"pinned", "released"}:
            continue
        if any(r["status"] != "ok" for r in by_stage.values()):
            continue
        totals[arm][name] = (
            sum(float(r["wall_s"]) for r in by_stage.values()),
            sum(int(r["force_calls"]) for r in by_stage.values()),
        )
    names = sorted(set.intersection(*(set(t) for t in totals.values())))
    return names, totals


def _log_bins(values: np.ndarray, n: int = 32) -> np.ndarray:
    lo, hi = float(values.min()), float(values.max())
    return np.logspace(np.log10(lo) - 0.02, np.log10(hi) + 0.02, n + 1)


def _fmt(v: float, unit: str) -> str:
    if unit == "s":
        return f"{v:.2f} s" if v < 10 else f"{v:.1f} s"
    if unit == "x":
        return f"{v:.1f}×"
    return f"{v:.0f}"


def _hist_row(ax, values, bins, title: tuple[str, str], reference=None):
    """One optimizer's histogram, its median line, and (optionally) the baseline
    outline. All text goes in the title, above the plot, so nothing collides."""
    ax.hist(values, bins=bins, color=SERIES, edgecolor="white", linewidth=0.6, zorder=2)
    if reference is not None:
        ax.hist(reference, bins=bins, histtype="step", color=CONTEXT, linewidth=1.0, zorder=3)
    ax.axvline(float(np.median(values)), color=TEXT, linewidth=0.8, zorder=4)
    ax.set_title(title[0], loc="left", color=TEXT, fontsize=7.5, fontweight="bold", pad=3)
    ax.set_title(title[1], loc="right", color=TEXT_2, fontsize=7, pad=3)
    ax.set_xscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=4))
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylabel("molecules")


def _title(arm: str, median: str, note: str = "") -> tuple[str, str]:
    return LABELS[arm], f"median {median}{note}"


def _legend(fig, base: str) -> None:
    handles = [
        matplotlib.patches.Patch(facecolor=SERIES, label="optimizer"),
        matplotlib.patches.Patch(
            facecolor="none", edgecolor=CONTEXT, linewidth=1.0, label=f"{LABELS[base]} (reference)"
        ),
        matplotlib.lines.Line2D([], [], color=TEXT, linewidth=0.8, label="median"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7,
        bbox_to_anchor=(0.5, 0.0), handlelength=1.4, columnspacing=1.2,
    )  # fmt: skip


def plot_timing(names, totals, arms, base, out_dir: Path, first_use_s: float | None):
    wall = {a: np.array([totals[a][n][0] for n in names]) for a in arms}
    calls = {a: np.array([totals[a][n][1] for n in names]) for a in arms}
    wall_bins = _log_bins(np.concatenate(list(wall.values())))
    call_bins = _log_bins(np.concatenate(list(calls.values())))

    fig, axes = plt.subplots(len(arms), 2, figsize=(7.0, 1.4 * len(arms) + 1.0), sharex="col")
    for i, arm in enumerate(arms):
        ref_w = None if arm == base else wall[base]
        ref_c = None if arm == base else calls[base]
        note = ""
        if arm == "sella" and first_use_s:
            note = f" (+{first_use_s:.1f} s JAX setup)"
        _hist_row(
            axes[i, 0], wall[arm], wall_bins,
            _title(arm, _fmt(np.median(wall[arm]), "s"), note), ref_w,
        )  # fmt: skip
        _hist_row(
            axes[i, 1], calls[arm], call_bins, _title(arm, _fmt(np.median(calls[arm]), "n")), ref_c
        )
        axes[i, 1].set_ylabel("")
    axes[-1, 0].set_xlabel("wall time, pinned + released stages (s)")
    axes[-1, 1].set_xlabel("energy + gradient evaluations")
    for ax in axes[-1]:
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(h_pad=0.9, rect=(0, 0.035, 1, 0.955))
    for ax, text in (
        (axes[0, 0], "(a) Wall time per molecule"),
        (axes[0, 1], "(b) Force calls per molecule"),
    ):
        x = ax.get_position().x0
        fig.text(x, 0.985, text, color=TEXT, fontsize=8.5, fontweight="bold", va="top")
    _legend(fig, base)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"tight_timing.{ext}")
    plt.close(fig)
    return wall, calls


def plot_speedup(names, wall, arms, base, out_dir: Path):
    others = [a for a in arms if a != base]
    ratio = {a: wall[base] / wall[a] for a in others}
    bins = _log_bins(np.concatenate(list(ratio.values()) + [np.array([0.9])]))
    fig, axes = plt.subplots(len(others), 1, figsize=(3.4, 1.3 * len(others) + 0.7), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, arm in zip(axes, others):
        faster = int(np.sum(ratio[arm] > 1.0))
        note = f", faster on {faster}/{len(names)}"
        _hist_row(ax, ratio[arm], bins, _title(arm, _fmt(np.median(ratio[arm]), "x"), note))
        ax.axvline(1.0, color=CONTEXT, linewidth=0.8, linestyle=(0, (3, 2)), zorder=4)
    axes[-1].set_xlabel(f"speedup over {LABELS[base]} (per molecule)")
    axes[-1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    fig.tight_layout(h_pad=0.9, rect=(0, 0, 1, 0.95))
    fig.text(
        axes[0].get_position().x0, 0.985, f"Speedup over {LABELS[base]}",
        color=TEXT, fontsize=8.5, fontweight="bold", va="top",
    )  # fmt: skip
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"tight_speedup.{ext}")
    plt.close(fig)
    return ratio


def write_summary(names, wall, calls, ratio, arms, base, out_dir: Path) -> None:
    rows = []
    for arm in arms:
        w, c = wall[arm], calls[arm]
        row = {
            "arm": arm,
            "n": len(names),
            "wall_median_s": np.median(w),
            "wall_q1_s": np.percentile(w, 25),
            "wall_q3_s": np.percentile(w, 75),
            "wall_total_s": w.sum(),
            "calls_median": np.median(c),
            "calls_q1": np.percentile(c, 25),
            "calls_q3": np.percentile(c, 75),
        }
        if arm != base:
            row["speedup_median"] = np.median(ratio[arm])
            row["faster_count"] = int(np.sum(ratio[arm] > 1.0))
            row["wilcoxon_p_wall"] = wilcoxon(wall[base], w).pvalue
        rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out_dir / "tight_summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({
                k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()
            })  # fmt: skip
    for r in rows:
        extra = (
            f"  speedup {r['speedup_median']:.2f}x, faster {r['faster_count']}/{r['n']},"
            f" p={r['wilcoxon_p_wall']:.1e}"
            if r["arm"] != base
            else ""
        )
        print(
            f"{LABELS[r['arm']]:18s} wall {r['wall_median_s']:.2f} s "
            f"[{r['wall_q1_s']:.2f}, {r['wall_q3_s']:.2f}]  calls {r['calls_median']:.0f} "
            f"[{r['calls_q1']:.0f}, {r['calls_q3']:.0f}]{extra}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, required=True, help="replay output directory")
    p.add_argument("--arms", default="lbfgs,tric")
    p.add_argument("--baseline", default="lbfgs")
    p.add_argument(
        "--alias",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help="rename an arm read from results.csv (e.g. internal_tric=tric)",
    )
    a = p.parse_args()
    arms = a.arms.split(",")
    if a.baseline not in arms:
        p.error("--baseline must be one of --arms")
    aliases = dict(s.split("=", 1) for s in a.alias)
    names, totals = load(a.out, arms, aliases)
    if not names:
        raise SystemExit("no molecule has finished every arm")
    meta_path = a.out / "meta.json"
    first_use = (
        json.loads(meta_path.read_text()).get("sella_first_use_s") if meta_path.exists() else None
    )
    out_dir = a.out / "figures"
    out_dir.mkdir(exist_ok=True)
    wall, calls = plot_timing(names, totals, arms, a.baseline, out_dir, first_use)
    ratio = plot_speedup(names, wall, arms, a.baseline, out_dir)
    write_summary(names, wall, calls, ratio, arms, a.baseline, out_dir)
    print(f"{len(names)} molecules -> {out_dir}")


if __name__ == "__main__":
    main()
