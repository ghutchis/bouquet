#!/usr/bin/env python
"""Replay saved final relaxations with each tight optimizer.

bouquet's final relaxation (solver._perform_final_relaxation) is two tight stages:
a relaxation with every searched dihedral pinned, then one with the pins released,
each to TIGHT_FMAX capped at TIGHT_MAX_STEPS. Its input is the search's best
observation, which the benchmark geometry trail records as the last frame before
``kind=final``. So the final relaxation can be replayed offline, without rerunning
any search, from the trails of earlier GFN2 benchmark runs.

Arms (same calculator settings, same convergence target):

* ``tric`` -- bouquet's default: its internal-coordinate minimizer (bouquet/tric.py),
  which takes the FixInternals pins as its own constraints.
* ``lbfgs`` -- ASE L-BFGS, pins held by ase FixInternals.

The manuscript comparison also ran Sella and geomeTRIC arms; that version of this
script is archived with its data in the bouquet-manuscript repository.

Each arm gets a fresh calculator (no inherited SCF state), shared across its two
stages as in production. Arm order is randomized per molecule.

Two subcommands:

``select`` writes ``<out>/subset.csv``: a fixed-seed draw of ``--per-d`` molecules
    per dihedral count from seed-1 runs whose trail reaches a final frame.
``run`` replays every molecule in the subset (resuming: molecules already in
    ``<out>/results.csv`` are skipped) and writes one row per arm and stage, plus the
    final geometry of each arm under ``<out>/geoms/``. ``<out>/meta.json`` records the
    host and library versions.

Usage (repo root; the trails live in the main checkout):
    pixi run python scripts/tight_replay.py select --data-root ~/Devel/bouquet
    pixi run python scripts/tight_replay.py run --data-root ~/Devel/bouquet
    pixi run python scripts/tight_replay_analyze.py
    pixi run python scripts/plot_tight_optimizers.py --out tight_replay
"""

from __future__ import annotations

import os

# Serial timing: pin every thread pool BEFORE numpy / xtb load.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import platform
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Where each dihedral count's trails come from: (summary CSV glob, trail dir, config).
# d1-7 are the GFN2 stop benchmark; it timed out above d=7, so d=8 and d=12 come
# from the window benchmarks, which ran the same stopbench molecules on the same
# surface (w250 / w150_a24 are their production-like arms). Nothing local covers
# d=9-11.
SOURCES = {
    **{
        d: (f"stop_bench_gfn2/sb_s1_d{d:02d}.csv", "stop_bench_gfn2/geom", "grad")
        for d in range(1, 8)
    },
    8: ("window_bench/wb_m*_d08.csv", "window_bench/geom", "w250"),
    12: ("acq_sweep_d12/acq_m*_d12.csv", "acq_sweep_d12/geom", "w150_a24"),
}
ARMS = ("lbfgs", "tric")
STAGES = ("pinned", "released")
FIELDS = [
    "name", "d", "arm", "stage", "order", "status", "wall_s", "force_calls", "steps",
    "hit_cap", "energy_eV", "e_incumbent_eV", "pin_drift_deg", "bonds_changed",
    "csv_e_e0_incumbent", "csv_e_e0_constrained", "csv_e_e0_unconstrained", "error",
]  # fmt: skip


# --------------------------------------------------------------------------- #
# select
# --------------------------------------------------------------------------- #
_KIND = re.compile(r"e_e0_eV=(\S+) kind=(\S+)")


def _trail_kinds(path: Path) -> list[tuple[float, str]]:
    """(e_e0, kind) of each frame, read from the comment lines."""
    return [
        (float(m.group(1)), m.group(2))
        for line in path.read_text().splitlines()
        if (m := _KIND.search(line))
    ]


def select(a) -> None:
    import numpy as np

    rng = np.random.default_rng(a.seed)
    rows = []
    for d, (csv_glob, geom_dir, config) in sorted(SOURCES.items()):
        pool = []
        for summary in sorted(a.data_root.glob(csv_glob)):
            for r in csv.DictReader(summary.open()):
                # Selected on the trail, not on `success`: at d=7 most runs wrote their
                # final frame but timed out before the summary row was completed (their
                # csv_e_e0_* columns are blank, so the sanity check skips them).
                if r["config"] != config or r["seed"] != "1":
                    continue
                trail = a.data_root / geom_dir / f"{config}_{r['name']}_seed1.xyz"
                kinds = _trail_kinds(trail) if trail.exists() else []
                if len(kinds) < 2 or kinds[-1][1] != "final":
                    continue
                pool.append({
                    "name": r["name"], "d": d, "smiles": r["smiles"],
                    "trail": str(trail.relative_to(a.data_root)),
                    "csv_e_e0_incumbent": kinds[-2][0],
                    "csv_e_e0_constrained": r["e_e0_constrained"],
                    "csv_e_e0_unconstrained": r["e_e0_unconstrained"],
                })  # fmt: skip
        take = sorted(rng.choice(len(pool), size=min(a.per_d, len(pool)), replace=False))
        rows += [pool[i] for i in take]
        print(f"d={d:2d}: {len(pool):3d} eligible, took {len(take)}")
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "subset.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} molecules to {a.out / 'subset.csv'}")


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def _counting_xtb():
    from xtb.ase.calculator import XTB

    class CountingXTB(XTB):
        """xtb calculator that counts the evaluations it actually performs (ASE
        serves repeat requests at the same geometry from its cache)."""

        calls = 0

        def calculate(self, *args, **kwargs):
            self.calls += 1
            return super().calculate(*args, **kwargs)

    return CountingXTB


def _make_optimizer(arm: str, atoms):
    if arm == "tric":
        from bouquet.tric import TRICOptimizer

        return TRICOptimizer(atoms)
    from ase.optimize import LBFGS

    return LBFGS(atoms, logfile=os.devnull)


def replay_arm(arm: str, mol_row: dict, frame, dihedrals, charge: int, mult: int):
    """Both stages of one arm; returns (one row per stage, final geometry)."""
    import numpy as np
    from ase.constraints import FixInternals

    from bouquet.config import TIGHT_FMAX, TIGHT_MAX_STEPS
    from bouquet.structure import apply_charge_spin
    from bouquet.topology import dihedral_angles, geometry_bond_set

    calc_cls = _counting_xtb()
    calc = calc_cls(method="GFN2-xTB")
    atoms = frame.copy()
    atoms.info = {}
    apply_charge_spin(atoms, charge, mult)
    bonds0 = geometry_bond_set(atoms)
    # The search relaxed this frame under FixInternals at these values (to the
    # 10-step search tolerance), so they are the pin targets.
    targets = dihedral_angles(atoms, dihedrals)

    # Incumbent energy for the sanity check, on its own calculator so neither arm
    # starts from a converged wavefunction.
    probe = atoms.copy()
    probe.calc = calc_cls(method="GFN2-xTB")
    e_inc = probe.get_potential_energy()

    atoms.calc = calc
    rows = []
    for stage in STAGES:
        atoms.set_constraint()
        if stage == "pinned":
            pins = [(t, di.chain) for t, di in zip(targets, dihedrals)]
            atoms.set_constraint(FixInternals(dihedrals_deg=pins))
        calls0 = calc.calls
        status, error, opt = "ok", "", None
        t0 = time.perf_counter()
        try:
            opt = _make_optimizer(arm, atoms)
            opt.run(fmax=TIGHT_FMAX, steps=TIGHT_MAX_STEPS)
        except Exception as exc:  # production evaluates the partial geometry too
            status, error = "raised", f"{type(exc).__name__}: {exc}"[:200]
        wall = time.perf_counter() - t0
        steps = opt.nsteps if opt is not None else 0
        try:
            energy = atoms.get_potential_energy(apply_constraint=False)
        except Exception as exc:
            status, error, energy = "energy_failed", f"{type(exc).__name__}: {exc}"[:200], np.nan
        drift = np.abs((dihedral_angles(atoms, dihedrals) - targets + 180.0) % 360.0 - 180.0)
        rows.append({
            "name": mol_row["name"], "d": mol_row["d"], "arm": arm, "stage": stage,
            "status": status, "wall_s": f"{wall:.4f}", "force_calls": calc.calls - calls0,
            "steps": steps, "hit_cap": int(steps >= TIGHT_MAX_STEPS),
            "energy_eV": f"{energy:.8f}", "e_incumbent_eV": f"{e_inc:.8f}",
            "pin_drift_deg": f"{drift.max():.3e}" if stage == "pinned" else "",
            "bonds_changed": int(geometry_bond_set(atoms) != bonds0),
            "csv_e_e0_incumbent": mol_row["csv_e_e0_incumbent"],
            "csv_e_e0_constrained": mol_row["csv_e_e0_constrained"],
            "csv_e_e0_unconstrained": mol_row["csv_e_e0_unconstrained"],
            "error": error,
        })  # fmt: skip
    atoms.set_constraint()
    return rows, atoms


def _completed_arms(out: Path, results: Path) -> set[tuple[str, str]]:
    """(name, arm) pairs with both stage rows and a readable final geometry.

    Rows of any other (name, arm) -- an arm interrupted part-way -- are removed from
    ``results`` so its retry does not duplicate them.
    """
    import ase.io

    if not results.exists():
        return set()
    with results.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    stages: dict[tuple[str, str], set[str]] = {}
    for r in rows:
        stages.setdefault((r["name"], r["arm"]), set()).add(r["stage"])

    def complete(name: str, arm: str) -> bool:
        if stages[name, arm] != set(STAGES):
            return False
        try:
            ase.io.read(out / "geoms" / f"{name}_{arm}.xyz")
        except Exception:
            return False
        return True

    done = {key for key in stages if complete(*key)}
    keep = [r for r in rows if (r["name"], r["arm"]) in done]
    if len(keep) != len(rows):
        print(f"dropping {len(rows) - len(keep)} rows of incomplete arms from {results}")
        with results.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(keep)
    return done


def run(a) -> None:
    import ase.io
    import numpy as np
    from rdkit import Chem

    from bouquet.structure import default_multiplicity
    from bouquet.topology import detect_dihedrals

    subset = list(csv.DictReader((a.out / "subset.csv").open()))
    if a.names:
        subset = [r for r in subset if r["name"] in set(a.names.split(","))]
    results = a.out / "results.csv"
    arms = a.arms.split(",")
    unknown = set(arms) - set(ARMS)
    if unknown:
        raise SystemExit(f"unknown arm(s) {sorted(unknown)}; choose from {ARMS}")
    (a.out / "geoms").mkdir(parents=True, exist_ok=True)
    done = _completed_arms(a.out, results)

    meta_path = a.out / "meta.json"
    if not meta_path.exists():
        from importlib.metadata import version

        meta = {
            "host": platform.node(),
            "machine": platform.machine(),
            "threads": {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")},
            "versions": {pkg: version(pkg) for pkg in ("ase", "xtb", "numpy", "scipy")},
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    rng = np.random.default_rng(a.order_seed)
    new_file = not results.exists()
    with results.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i, row in enumerate(subset):
            name = row["name"]
            # Draw every molecule's order (even skipped ones) so a resumed run
            # keeps the same per-molecule arm order.
            order = [arm for arm in rng.permutation(arms) if (name, arm) not in done]
            if not order:
                continue
            mol = Chem.AddHs(Chem.MolFromSmiles(row["smiles"]))
            frame = ase.io.read(a.data_root / row["trail"], index=-2)
            if [x.GetSymbol() for x in mol.GetAtoms()] != frame.get_chemical_symbols():
                print(f"{name}: atom order differs from the SMILES molecule; skipped")
                continue
            # Every trail predates drop_h_c3 (2026-11-27), so the runs searched and
            # pinned H-only C3 tops too; replay their dihedral set, not today's.
            dihedrals = detect_dihedrals(mol)
            if len(dihedrals) != int(row["d"]):
                print(f"{name}: {len(dihedrals)} dihedrals, run had {row['d']}; skipped")
                continue
            charge = Chem.GetFormalCharge(mol)
            mult = default_multiplicity(frame, charge)
            summary = []
            for k, arm in enumerate(order):
                rows, final = replay_arm(arm, row, frame, dihedrals, charge, mult)
                ase.io.write(a.out / "geoms" / f"{name}_{arm}.xyz", final)
                for r in rows:
                    r["order"] = k
                    w.writerow(r)
                summary.append(
                    f"{arm} {sum(float(r['wall_s']) for r in rows):6.2f}s "
                    f"{sum(r['force_calls'] for r in rows):4d} calls"
                )
            fh.flush()
            print(f"[{i + 1}/{len(subset)}] {name}: " + " | ".join(summary), flush=True)


def main() -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", type=Path, default=ROOT, help="directory holding the trails")
    common.add_argument("--out", type=Path, default=ROOT / "tight_replay")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", parents=[common], help="draw the stratified subset")
    s.add_argument("--per-d", type=int, default=5)
    s.add_argument("--seed", type=int, default=20261218)
    r = sub.add_parser("run", parents=[common], help="replay the subset with both arms")
    r.add_argument("--order-seed", type=int, default=1, help="seed for per-molecule arm order")
    r.add_argument("--names", help="comma-separated subset names to run (default: all)")
    r.add_argument("--arms", default=",".join(ARMS), help=f"arms to run (default: {ARMS})")
    a = p.parse_args()
    a.data_root = a.data_root.expanduser()
    {"select": select, "run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
