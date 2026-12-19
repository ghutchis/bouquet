"""Paired-by-seed analysis of sweep CSVs and anytime best-energy curves."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _bench.runner import safe_filename


def _wilcoxon_p(delta) -> float:
    """Wilcoxon signed-rank p-value for paired deltas (NaN if undefined)."""
    import numpy as np
    from scipy.stats import wilcoxon

    nz = delta[np.abs(delta) > 0]
    if len(nz) < 6:  # too few non-zero pairs for a meaningful test
        return float("nan")
    try:
        return float(wilcoxon(nz).pvalue)
    except ValueError:
        return float("nan")


def paired_speedup(base, arm, n_boot: int = 10000, seed: int = 0) -> dict:
    """Paired timing comparison of two per-item series (pandas, aligned).

    speedup = 1 - arm/base per item; reports its median with a bootstrap 95% CI, the
    medians of both series, how often ``arm`` is faster, and the Wilcoxon signed-rank
    p (NaN when there is nothing to test). Unlike ``_wilcoxon_p`` it keeps p for
    small groups, so per-d breakdowns still show one.
    """
    import numpy as np
    from scipy.stats import wilcoxon

    speedup = (1.0 - arm / base).to_numpy()
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(speedup, size=(n_boot, len(speedup)), replace=True), axis=1)
    p = wilcoxon(base, arm).pvalue if len(base) > 1 and (base != arm).any() else float("nan")
    return {
        "n": len(base),
        "base_median": float(base.median()),
        "arm_median": float(arm.median()),
        "speedup_median": float(np.median(speedup)),
        "ci_lo": float(np.percentile(meds, 2.5)),
        "ci_hi": float(np.percentile(meds, 97.5)),
        "arm_faster": int((arm < base).sum()),
        "p": float(p),
    }


def analyze(args: argparse.Namespace, baseline: str) -> None:
    """Per-config summaries + a paired-by-(molecule, seed) comparison vs baseline."""
    import pandas as pd

    baseline = getattr(args, "baseline", None) or baseline
    df = pd.read_csv(args.input)
    df = df[df["success"] == 1].copy()
    for c in ["best_step", "e_e0_unconstrained", "e_e0_constrained", "num_dihedrals"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    tol = args.tol

    # A conformational E-E0 can't be hugely negative; a |E-E0| above max_abs_e means
    # the final (unconstrained) relaxation left the starting species (bond broke,
    # proton transfer, collapse). Such trials are physically meaningless and would
    # dominate any mean, so they are excluded from the *energy* aggregates (step/
    # trapping metrics are independent of energy magnitude and use all trials).
    df["physical"] = df["e_e0_unconstrained"].abs() <= args.max_abs_e
    n_out = int((~df["physical"]).sum())
    if n_out:
        print(
            f"\n=== Outliers (|E-E0| > {args.max_abs_e} eV; excluded from energy "
            f"stats): {n_out} of {len(df)} trials ==="
        )
        print(df.loc[~df["physical"], "config"].value_counts().to_string())
        worst = df.nsmallest(min(10, n_out), "e_e0_unconstrained")
        print("worst trials (likely broken geometries -- check solutions/):")
        print(
            worst[["config", "name", "seed", "best_step", "e_e0_unconstrained"]].to_string(
                index=False
            )
        )

    df["improved_init"] = df["e_e0_unconstrained"] < -tol  # better than start geom
    # result.json reports best_step as the 1-based BO step of the last improvement and
    # leaves it blank when no BO step improved. Rows parsed from runtime.log (before
    # result.json) report 1 for BOTH "no improvement" and "improved at step 1", and are
    # never blank -- so a config with no blank best_step is treated as log-parsed and
    # its 1s are read as "no BO improvement".
    log_parsed = df.groupby("config")["best_step"].transform(lambda s: s.notna().all())
    bo_step = df["best_step"].mask(log_parsed & (df["best_step"] == 1))
    df["bo_improved"] = bo_step.notna()  # some BO step beat the initial guesses
    df["stuck_step1"] = bo_step.isna()  # no BO step improved on them

    # Step/trapping summary over ALL successful trials (energy magnitude irrelevant).
    print("\n=== Per-config step/trapping summary (all successful trials) ===")
    steps = df.groupby("config").agg(
        n_trials=("best_step", "size"),
        n_outlier=("physical", lambda s: int((~s).sum())),
        pct_bo_improved=("bo_improved", lambda s: 100 * s.mean()),
        pct_stuck_step1=("stuck_step1", lambda s: 100 * s.mean()),
        median_best_step=("best_step", "median"),
    )
    print(steps.round(4).to_string())

    # Energy summary over physical trials only (robust to the outliers above).
    dfp = df[df["physical"]]
    print("\n=== Per-config energy summary (physical trials only) ===")
    per_trial = dfp.groupby("config").agg(
        n_physical=("e_e0_unconstrained", "size"),
        e_e0_mean=("e_e0_unconstrained", "mean"),
        e_e0_median=("e_e0_unconstrained", "median"),
        pct_improved_init=("improved_init", lambda s: 100 * s.mean()),
    )
    print(per_trial.round(4).to_string())

    # Best-of-seeds per molecule (what you actually keep from a multi-seed run),
    # over physical trials only. Restrict the across-molecule summaries to molecules
    # present (physically) in EVERY config -- otherwise a molecule that breaks under
    # one config but not another makes the per-config medians compare different sets.
    best = dfp.groupby(["config", "name"])["e_e0_unconstrained"].min().reset_index()
    # Count configs before the physical filter: a config whose trials all broke must
    # still exclude its molecules from the common set, not silently drop out of it.
    n_cfg = df["config"].nunique()
    counts = best.groupby("name")["config"].nunique()
    common = set(counts[counts == n_cfg].index)
    dropped = sorted(set(best["name"]) - common)
    best = best[best["name"].isin(common)]
    print(
        f"\n=== Best-of-seeds per molecule (common set: {len(common)} molecules "
        f"present in all {n_cfg} configs) ==="
    )
    if dropped:
        print(f"dropped (missing/all-broken in some config): {', '.join(dropped)}")
    per_mol = best.groupby("config").agg(
        n_mols=("e_e0_unconstrained", "size"),
        bestofseed_mean=("e_e0_unconstrained", "mean"),
        bestofseed_median=("e_e0_unconstrained", "median"),
    )
    print(per_mol.round(4).to_string())

    # ---- Paired comparison vs the baseline, paired by (molecule, seed) ----
    # Every RNG is seeded from --seed (torch included), so arms sharing a seed share
    # their randomness. Differencing per (name, seed) cancels the shared BO noise
    # (common random numbers) and isolates the config effect -- far lower variance
    # than pairing on best-of-seeds. NOTE: CRN is only exact when runs are
    # deterministic; under default multi-threaded BLAS there is a ~0.02 eV
    # run-to-run noise floor (see the module docstring), so treat per-(name, seed)
    # deltas below that as noise unless the sweep was run with --single-thread.
    if args.summary_out:
        per_trial.to_csv(args.summary_out)
        print(f"\nWrote per-config summary to {args.summary_out}")

    if baseline not in dfp["config"].unique():
        print(f"\n(No '{baseline}' rows; skipping paired comparison.)")
        return

    # One column per arm; rows are (name, seed). dropna keeps only pairs where both
    # arms ran and were physical for that exact seed.
    wide = dfp.pivot_table(index=["name", "seed"], columns="config", values="e_e0_unconstrained")
    ndih = dfp.dropna(subset=["num_dihedrals"]).groupby("name")["num_dihedrals"].median()

    def paired_deltas(config: str) -> pd.DataFrame:
        """Per-(name, seed) delta = baseline - config (>0 => config lower/better)."""
        if config not in wide:
            return pd.DataFrame(columns=["name", "seed", "delta", "num_dihedrals"])
        pair = wide[[baseline, config]].dropna()
        d = (pair[baseline] - pair[config]).rename("delta").reset_index()
        d["num_dihedrals"] = d["name"].map(ndih)
        return d

    print(
        f"\n=== Paired vs '{baseline}', paired by (molecule, seed) (win = lower by > {tol} eV) ==="
    )
    rows = []
    deltas_by_config = {}
    for config in sorted(c for c in wide.columns if c != baseline):
        d = paired_deltas(config)
        deltas_by_config[config] = d
        delta = d["delta"]
        # Significance test is on the per-MOLECULE mean delta (n = molecules): the
        # several seeds of one molecule are correlated, so testing every pair would
        # pseudo-replicate. CRN keeps each molecule's mean delta low-variance.
        per_mol = d.groupby("name")["delta"].mean()
        rows.append(
            {
                "config": config,
                "n_pairs": len(delta),
                "n_mols": int(per_mol.size),
                "wins": int((delta > tol).sum()),
                "ties": int((delta.abs() <= tol).sum()),
                "losses": int((delta < -tol).sum()),
                "median_gain_eV": float(delta.median()) if len(delta) else float("nan"),
                "mean_gain_eV": float(delta.mean()) if len(delta) else float("nan"),
                "wilcoxon_p_permol": _wilcoxon_p(per_mol.to_numpy()),
            }
        )
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(
        "(wins/ties/losses count all (molecule, seed) pairs; wilcoxon_p_permol "
        "tests the per-molecule mean paired Δ vs 0 with n=molecules. "
        "p > ~0.05 => not distinguishable from noise.)"
    )

    # Stratify the per-(molecule, seed) paired gain by a molecule-level covariate and
    # report a per-config Spearman rho(gain, covariate): positive => the config helps more
    # as that covariate grows. Done for num_dihedrals (search difficulty) and, when a
    # --suitability manifest is given, for max_spec (repeat structure) -- the axis that
    # predicts the category move's win, where raw num_dihedrals is confounded (large
    # molecules are usually repeat-rich).
    from scipy.stats import spearmanr

    def _strat_rho(strat: pd.DataFrame, col: str, mid_edges: list, positive_msg: str) -> None:
        strat = strat.dropna(subset=[col])
        if strat.empty:
            return
        edges = [0.0] + mid_edges + [float("inf")]
        strat = strat.assign(bin=pd.cut(strat[col], bins=edges, right=True))
        print(f"\n=== Paired gain vs '{baseline}', stratified by {col} ===")
        by_bin = strat.groupby(["config", "bin"], observed=True).agg(
            n=("delta", "size"),
            wins=("delta", lambda s: int((s > tol).sum())),
            losses=("delta", lambda s: int((s < -tol).sum())),
            median_gain_eV=("delta", "median"),
        )
        print(by_bin.round(4).to_string())
        print(f"\nSpearman rho(gain, {col}) per config ({positive_msg}):")
        for config, g in strat.groupby("config"):
            if g[col].nunique() < 3 or len(g) < 6:
                print(f"  {config:<24} rho=  n/a (too few points)")
                continue
            rho, p = spearmanr(g[col], g["delta"])
            print(f"  {config:<24} rho={rho:+.3f}  p={p:.3f}  (n={len(g)})")

    strat_dfs = [d.assign(config=c) for c, d in deltas_by_config.items() if not d.empty]
    strat = pd.concat(strat_dfs, ignore_index=True) if strat_dfs else pd.DataFrame()
    if not strat.empty:
        _strat_rho(
            strat,
            "num_dihedrals",
            [float(x) for x in args.dihedral_bins.split(",")],
            "positive => the config helps more on larger molecules",
        )
        # max_spec (repeat structure) from the optional suitability manifest.
        if getattr(args, "suitability", None) is not None:
            man = (
                pd.read_csv(args.suitability).drop_duplicates("name").set_index("name")["max_spec"]
            )
            _strat_rho(
                strat.assign(max_spec=strat["name"].map(man)),
                "max_spec",
                [float(x) for x in args.maxspec_bins.split(",")],
                "positive => the config helps more where there is real repeat structure",
            )

    # Noise floor: how much does a single molecule's best E-E0 move between seeds?
    # If this dwarfs the config gains above, the comparison is seed-noise-limited and
    # needs more molecules/seeds rather than more tuning.
    seed_spread = dfp.groupby(["config", "name"])["e_e0_unconstrained"].std().dropna()
    if len(seed_spread):
        print(
            f"\nNoise floor: median seed-to-seed std of best E-E0 = "
            f"{seed_spread.median():.4f} eV "
            f"(compare to |median_gain_eV| above)."
        )


def _config_order(present, baseline: str) -> list[str]:
    """Baseline first, then the remaining configs sorted alphabetically."""
    others = sorted(c for c in present if c != baseline)
    return ([baseline] if baseline in present else []) + others


def trajectory(args: argparse.Namespace, baseline: str) -> None:
    """Anytime-performance analysis: best-energy-seen vs fraction of search budget.

    A good configuration should win EARLY -- at 25-50% of the budget -- even when
    the final energy is a wash. This builds the running best-so-far curve per trial,
    normalizes the x-axis to the fraction of that trial's init+BO budget (so
    molecules of different sizes are comparable), prints a paired-by-(molecule, seed)
    checkpoint table, and plots the configs (median over seeds).
    """
    import numpy as np
    import pandas as pd

    baseline = getattr(args, "baseline", None) or baseline
    trial_keys = ["config", "name", "seed"]
    df = pd.read_csv(args.input)
    for c in ["eval_index", "e_e0", "best_so_far", "n_search_evals", "num_dihedrals", "seed"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["n_search_evals"] > 0].copy()
    if df.empty:
        sys.exit("No usable trajectory rows (n_search_evals == 0 everywhere).")

    # Fraction of this trial's budget consumed at each evaluation (0 = start point).
    df["frac"] = df["eval_index"] / df["n_search_evals"]

    # Drop broken trials (final best_so_far below -max_abs_e == dissociation etc.),
    # mirroring analyze's outlier gate so one blown-up geometry can't dominate.
    final_best = df.sort_values("eval_index").groupby(trial_keys)["best_so_far"].last()
    bad = set(final_best[final_best < -args.max_abs_e].index)
    if bad:
        print(
            f"Dropping {len(bad)} broken trial(s) (final best_so_far < "
            f"-{args.max_abs_e} eV): {', '.join(sorted({n for _, n, _ in bad}))}"
        )
        df = df[~df.set_index(trial_keys).index.isin(bad)].copy()

    checkpoints = [float(x) for x in args.checkpoints.split(",")]
    configs = _config_order(df["config"].unique(), baseline)

    def interp_trial(g: pd.DataFrame, fracs) -> np.ndarray:
        """best_so_far at the given budget fractions for one trial (monotone)."""
        g = g.sort_values("frac")
        return np.interp(fracs, g["frac"].to_numpy(), g["best_so_far"].to_numpy())

    # Per-trial best_so_far at each checkpoint.
    rows = []
    for (cfg, name, seed), g in df.groupby(trial_keys):
        for f, v in zip(checkpoints, interp_trial(g, checkpoints)):
            rows.append({"config": cfg, "name": name, "seed": seed, "frac": f, "best_so_far": v})
    chk = pd.DataFrame(rows)

    # Per-molecule reference = lowest energy seen by ANY arm/seed (common target).
    best_known = df.groupby("name")["best_so_far"].min()  # most negative
    chk["captured"] = chk.apply(
        lambda r: r["best_so_far"] / best_known[r["name"]] if best_known[r["name"]] < 0 else np.nan,
        axis=1,
    )

    tol = args.tol
    print(
        f"\n=== Anytime performance vs budget fraction "
        f"({len(best_known)} molecules, paired by (molecule, seed) vs '{baseline}') ==="
    )
    print(
        "E = median best_so_far over trials; cap = median captured = "
        "best_so_far / best_known (1.00 = matches the best conformer found by "
        "any arm/seed); paired Δ = baseline - cfg (>0 => cfg lower/better); "
        "p = two-sided Wilcoxon signed-rank on per-molecule mean Δ."
    )
    for f in checkpoints:
        sub = chk[chk["frac"] == f]
        base_pairs = sub[sub["config"] == baseline].set_index(["name", "seed"])["best_so_far"]
        print(f"  budget {f * 100:4.0f}%:")
        for cfg in configs:
            g = sub[sub["config"] == cfg]
            if g.empty:
                continue
            med_e = g["best_so_far"].median()
            med_cap = g["captured"].median()
            tag = "  (baseline)"
            if cfg != baseline and not base_pairs.empty:
                cur = g.set_index(["name", "seed"])["best_so_far"]
                d = (base_pairs - cur).dropna()  # >0 => cfg lower (better)
                tag = f"  vs {baseline}: {_paired_summary(d, tol)}"
            print(f"      {cfg:<24} E={med_e:+.4f} cap={med_cap:.2f}{tag}")
    print(
        "(a config should lead the baseline at low budget if it helps; parity at "
        "100% is expected -- full budget tends to converge.)"
    )

    # Threshold-free integrated anytime metric: per-trial mean best_so_far over
    # frac in [0, 1] (area under best-so-far curve; lower is faster/better).
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    auc_grid = np.linspace(0.0, 1.0, 101)
    auc_rows = []
    for (cfg, name, seed), g in df.groupby(trial_keys):
        auc_val = float(_trapz(interp_trial(g, auc_grid), auc_grid))
        auc_rows.append({"config": cfg, "name": name, "seed": seed, "auc_eV": auc_val})
    auc_df = pd.DataFrame(auc_rows)
    base_auc = auc_df[auc_df["config"] == baseline].set_index(["name", "seed"])["auc_eV"]
    if not base_auc.empty:
        print(
            f"\n=== Integrated anytime AUC (mean best_so_far over budget [0, 1], "
            f"paired vs '{baseline}') ==="
        )
        for cfg in configs:
            g = auc_df[auc_df["config"] == cfg]
            if g.empty:
                continue
            med_auc = g["auc_eV"].median()
            if cfg == baseline:
                print(f"      {cfg:<24} medAUC={med_auc:+.4f} eV  (baseline)")
                continue
            cur = g.set_index(["name", "seed"])["auc_eV"]
            d = (base_auc - cur).dropna()  # >0 => cfg lower/faster on average
            print(
                f"      {cfg:<24} medAUC={med_auc:+.4f} eV  vs {baseline}: "
                f"{_paired_summary(d, tol, with_mean=True)}"
            )

    if not args.no_plot:
        _plot_trajectories(df, best_known, configs, baseline, args.plot_dir)


def _paired_summary(d, tol: float, with_mean: bool = False) -> str:
    import numpy as np

    """One-line paired comparison of baseline-minus-config deltas ``d``.

    ``d`` is a Series indexed by (name, seed), > 0 where the config is lower
    (better). Reports wins/ties/losses at ``tol``, the median (and optionally mean)
    delta, and the Wilcoxon p on the per-molecule mean delta.
    """
    w = int((d > tol).sum())
    t = int((d.abs() <= tol).sum())
    ls = int((d < -tol).sum())
    per_mol = d.groupby(level="name").mean()
    p_w = _wilcoxon_p(per_mol.to_numpy())
    med_g = float(d.median()) if len(d) else float("nan")
    p_str = f"{p_w:.4f}" if not np.isnan(p_w) else "n/a"
    mean_str = ""
    if with_mean:
        mean_g = float(d.mean()) if len(d) else float("nan")
        mean_str = f" meanΔ={mean_g:+.4f}"
    return f"+{w}/={t}/-{ls} medΔ={med_g:+.4f}{mean_str} p={p_str} (n={len(d)}, m={len(per_mol)})"


def _plot_trajectories(df, best_known, configs, baseline, plot_dir) -> None:
    """Write two PNGs: an aggregate normalized anytime curve and a per-molecule grid."""
    import numpy as np

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping plots (pass --no-plot to silence).")
        return

    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Baseline drawn black; the rest cycle through the default color list.
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors, ci = {}, 0
    for cfg in configs:
        if cfg == baseline:
            colors[cfg] = "black"
        else:
            colors[cfg] = cycle[ci % len(cycle)]
            ci += 1
    trial_keys = ["config", "name", "seed"]

    # ---- Aggregate: median fraction-of-best captured vs budget fraction ----
    grid = np.linspace(0.0, 1.0, 51)
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for cfg in configs:
        sub = df[df["config"] == cfg]
        curves = []
        for (_, name, _), g in sub.groupby(trial_keys):
            bk = best_known[name]
            if not (bk < 0):
                continue
            g = g.sort_values("frac")
            curves.append(np.interp(grid, g["frac"], g["best_so_far"]) / bk)
        if not curves:
            continue
        C = np.vstack(curves)
        med = np.median(C, axis=0)
        lo, hi = np.percentile(C, 25, axis=0), np.percentile(C, 75, axis=0)
        ls = "--" if cfg == baseline else "-"
        ax.plot(grid, med, color=colors[cfg], ls=ls, label=f"{cfg} (n={len(curves)})")
        ax.fill_between(grid, lo, hi, color=colors[cfg], alpha=0.12)
    ax.axhline(1.0, color="k", lw=0.6, ls=":")
    ax.set_xlabel("fraction of search budget (init + BO evaluations)")
    ax.set_ylabel("fraction of best conformer captured\n(best_so_far / best_known)")
    ax.set_title("Anytime performance (median over trials, IQR band)")
    ax.legend(fontsize=8)
    p1 = plot_dir / "traj_aggregate.pdf"
    fig.tight_layout()
    fig.savefig(p1)
    plt.close(fig)
    print(f"Wrote {p1}")

    # ---- Per-molecule: one PDF each, median best_so_far over seeds + IQR band ----
    # Individual files are easier to scan than one large grid. Within a
    # (molecule, config) every seed shares the same eval_index range (the init+BO
    # budget is deterministic per molecule), so aggregating across seeds at each
    # eval_index gives an aligned median and 25-75% band.
    mol_dir = plot_dir / "per_molecule"
    mol_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(df["name"].unique())
    for name in names:
        fig, ax = plt.subplots(figsize=(6.0, 4.5))
        drew = False
        for cfg in configs:
            g = df[(df["name"] == name) & (df["config"] == cfg)]
            if g.empty:
                continue
            stats = g.groupby("eval_index")["best_so_far"].agg(
                med="median",
                lo=lambda s: s.quantile(0.25),
                hi=lambda s: s.quantile(0.75),
            )
            n_seeds = g["seed"].nunique()
            ls = "--" if cfg == baseline else "-"
            ax.plot(
                stats.index, stats["med"], color=colors[cfg], ls=ls, label=f"{cfg} (n={n_seeds})"
            )
            ax.fill_between(stats.index, stats["lo"], stats["hi"], color=colors[cfg], alpha=0.15)
            drew = True
        if not drew:
            plt.close(fig)
            continue
        ax.set_title(name)
        ax.set_xlabel("evaluation index (init + BO)")
        ax.set_ylabel("best E-E0 seen (eV)  [median over seeds, IQR band]")
        ax.legend(fontsize=8)
        out = mol_dir / f"traj_{safe_filename(name)}.pdf"
        fig.tight_layout()
        fig.savefig(out)
        plt.close(fig)
    print(f"Wrote {len(names)} per-molecule plots to {mol_dir}/")
