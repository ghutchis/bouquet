#!/usr/bin/env python
"""Full bouquet runs, L-BFGS vs TRIC tight relaxations.

Runs the production arm (GFN2/GFN2, ``--use-gradients --priors``, ``--auto``) on the
replay subset (``tight_replay/subset.csv``, from scripts/tight_replay.py), once per
arm with the same seed, each run in its own process as in production. The arms
differ only by ``--tight-optimizer``, which acts on tight relaxations alone, so each
pair must be identical up to the final relaxation; tight_fullrun_analyze.py checks
that from the geometry trails.

Per run it records the subprocess wall time and result.json's outcome, including
``tight_relax`` (count and seconds of tight relaxations). Resumable: trials already
in ``<out>/results.csv`` are skipped.

Usage (repo root):
    pixi run python scripts/tight_fullrun.py --max-d 6 --workers 2
    pixi run python scripts/tight_fullrun_analyze.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {arm: ["--tight-optimizer", arm] for arm in ("lbfgs", "tric")}
PRODUCTION = ["--relax", "--auto", "--use-gradients", "--priors"]
FIELDS = [
    "name", "d", "seed", "arm", "returncode", "proc_wall_s", "wall_s", "n_calls",
    "e_e0_final_eV", "final_energy_eV", "start_energy_eV", "tight_count", "tight_s",
    "tight_fallbacks",
]  # fmt: skip


def _env() -> dict:
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[v] = "1"
    return env


def run_trial(a, row: dict, seed: int, arm: str) -> dict:
    tag = f"{arm}_{row['name']}_seed{seed}"
    out_dir = a.out / "runs" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    # bouquet appends to the geometry trail: drop one left by an interrupted run.
    trail = a.out / "geom" / f"{tag}.xyz"
    trail.unlink(missing_ok=True)
    cmd = [
        sys.executable, "-m", "bouquet.cli", "--smiles", row["smiles"], "--name", row["name"],
        "--seed", str(seed), "--energy", "gfn2", "--optimizer", "gfn2", *PRODUCTION,
        "--out-dir", str(out_dir), "--geometry-log", str(trail),
        *ARMS[arm],
    ]  # fmt: skip
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, env=_env(), timeout=a.timeout or None
        )
        rc, log = proc.returncode, proc.stdout + proc.stderr
    except subprocess.TimeoutExpired as exc:
        rc, log = 124, str(exc.stdout or "") + str(exc.stderr or "")
    wall = time.perf_counter() - t0
    (out_dir / "console.log").write_text(log)
    rec = {"name": row["name"], "d": row["d"], "seed": seed, "arm": arm, "returncode": rc,
           "proc_wall_s": f"{wall:.2f}"}  # fmt: skip
    result = out_dir / "result.json"
    if rc == 0 and result.exists():
        res = json.loads(result.read_text())
        tight = res.get("tight_relax", {})
        rec.update({
            "wall_s": f"{res['wall_s']:.2f}", "n_calls": res["n_calls"],
            "e_e0_final_eV": res["e_e0_final_eV"], "final_energy_eV": res["final_energy_eV"],
            "start_energy_eV": res["start_energy_eV"], "tight_count": tight.get("count"),
            "tight_s": f"{tight.get('seconds', float('nan')):.2f}",
            "tight_fallbacks": tight.get("fallbacks"),
        })  # fmt: skip
    return rec


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--subset", type=Path, default=ROOT / "tight_replay" / "subset.csv")
    p.add_argument("--out", type=Path, default=ROOT / "tight_fullrun")
    p.add_argument("--seeds", default="1", help="comma-separated run seeds (paired across arms)")
    p.add_argument("--max-d", type=int, default=None, help="only molecules with d <= this")
    p.add_argument("--names", help="comma-separated subset names (default: all)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--timeout", type=float, default=0, help="per-run limit in s (0 = none)")
    p.add_argument("--order-seed", type=int, default=1, help="seed for per-pair arm order")
    a = p.parse_args()

    rows = list(csv.DictReader(a.subset.open()))
    if a.max_d is not None:
        rows = [r for r in rows if int(r["d"]) <= a.max_d]
    if a.names:
        rows = [r for r in rows if r["name"] in set(a.names.split(","))]
    (a.out / "geom").mkdir(parents=True, exist_ok=True)
    results = a.out / "results.csv"
    done = set()
    if results.exists():
        done = {(r["name"], r["seed"], r["arm"]) for r in csv.DictReader(results.open())}

    # Pairs in subset order; within a pair the two arms run back to back in a random
    # order, so slow drift (thermal, background load) hits both arms alike.
    rng = random.Random(a.order_seed)
    tasks = []
    for row in rows:
        for seed in (int(s) for s in a.seeds.split(",")):
            arms = list(ARMS)
            rng.shuffle(arms)
            tasks += [(row, seed, arm) for arm in arms if (row["name"], str(seed), arm) not in done]
    print(f"{len(tasks)} runs to do ({len(done)} already done)", flush=True)

    lock = threading.Lock()
    new_file = not results.exists()
    with results.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()

        def work(task):
            row, seed, arm = task
            rec = run_trial(a, row, seed, arm)
            with lock:
                w.writerow(rec)
                fh.flush()
                print(
                    f"{rec['name']} s{seed} {arm:5s} rc={rec['returncode']} "
                    f"wall={rec.get('wall_s', rec['proc_wall_s'])}s "
                    f"tight={rec.get('tight_s', '-')}s n={rec.get('tight_count', '-')}",
                    flush=True,
                )

        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(work, tasks))


if __name__ == "__main__":
    main()
