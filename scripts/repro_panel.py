#!/usr/bin/env python
"""Fixed-seed reproducibility panel for refactors.

A refactor that is meant to be behavior-preserving must reproduce the panel
bit-for-bit. Every panel run uses a fixed seed, so any change to the search path
(an RNG draw moved, a comparison edge flipped, a default that drifted) shows up
as a byte difference in the outputs.

    # 1. freeze outputs from the reference commit
    python scripts/repro_panel.py run repro_panel/baseline
    # 2. after the change
    python scripts/repro_panel.py run repro_panel/current
    python scripts/repro_panel.py compare repro_panel/baseline repro_panel/current

The panel covers d = 0, 2, 3, 5, 8 and 12 plus a flexible-ring molecule (ring
grafts), each in two arms. The "value" arm runs the defaults: value-only GP and
the single-best finish (final relaxation, ring grafts, rotamer polish). The
"full" arm turns on gradients, uni- and bivariate priors, forced low-mode,
category and graph-crossover moves, and the --ensemble finish. Budgets are small,
so the panel finishes in minutes on GFN-FF. It checks coverage of code paths,
not search quality.

Wall-clock fields (``structures.csv:time``, ``cert.csv:wall_s`` and ``t_*``,
``result.json:wall_s`` and ``tight_relax.seconds``) are excluded from the comparison. An output file that
only the current tree has is reported as a note, not a failure, and so are
``run_params.json`` changes, because removing or renaming a flag changes it
legitimately.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from _bench.runner import single_thread_env, subprocess_run

PANEL = [
    # (name, smiles); dihedral counts are from the stop-benchmark set.
    ("m000_d00", "O=C1CCCCC1"),
    ("m027_d02", "S1(=O)(=O)O[C@@H](C2CCCCC2)C[C@H](N1)C=C"),
    ("m072_d03", "Brc1ccc(CN2CCN(C3CCCCCC3)CC2)cc1"),
    # flexible ring with alternate puckers -> post-BO ring grafting (tests/test_ring_grafting.py)
    ("flexring", "O[C@@H]1CCCC[C@H]1CCC(=O)Nc1ccccc1"),
    ("m109_d05", "COc1ccc(cc1O[C@H]2C[C@@H]3CC[C@H]2C3)C4CNC(=O)NC4"),
    ("m199_d08", "Cc1cc2c(cc1Cl)[C@H](NC(=O)C(=O)NC[C@@H]1CCN(c3ccccc3)C1)CO2"),
    ("m297_d12", "CC(=O)OCC(=O)N1CC[C@H](C)[C@H](NC(=O)[C@@H](C)OC2CCCC2)C1"),
]

COMMON = [
    "--method",
    "gfnff",
    "--seed",
    "1",
    "--num-steps",
    "30",
]
ARMS = {
    "value": [],
    "full": [
        "--ensemble",
        "--ensemble-steps",
        "8",
        "--use-gradients",
        "--priors",
        "--lowmode-prob",
        "0.3",
        "--lowmode-warmup",
        "10",
        "--category-prob",  # hidden flag; auto only fires at d > 14 with repeats
        "0.3",
        "--category-warmup",
        "10",
        "--gc-every",
        "5",
    ],
}
BIVARIATE_ENV = "BOUQUET_PANEL_BIVARIATE"  # optional bivariate prior JSON for "full"

RUN_TIMEOUT_S = 1800  # a panel run takes minutes; anything longer is hung

# Columns/keys that carry wall-clock time and so differ run to run.
_TIMING_COLS = {"time", "wall_s"}
# The child's exit status, written by `run`; `compare` requires 0 on both sides.
_RETURNCODE_FILE = "returncode"
# Outputs that legitimately differ run to run (timestamps, paths) and are not compared.
_UNCOMPARED_FILES = {"stdout.txt", "runtime.log", _RETURNCODE_FILE}
_RUN_PARAMS_PATH_KEYS = {"out_dir", "certificate_log", "cert_log_path"}


def _run_one(out_root: Path, name: str, smiles: str, arm: str) -> tuple[str, int]:
    out = out_root / f"{name}_{arm}"
    # Start empty: a stale output left by an earlier run could otherwise pass as
    # this run's (e.g. if this run crashes before rewriting it).
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cmd = [
        sys.executable,
        "-m",
        "bouquet.cli",
        "--smiles",
        smiles,
        "--name",
        name,
        "--out-dir",
        str(out),
        "--certificate-log",
        str(out / "cert.csv"),
        *COMMON,
        *ARMS[arm],
    ]
    biv = os.environ.get(BIVARIATE_ENV)
    if arm == "full" and biv:
        cmd += ["--bivariate-priors", biv]
    output, rc = subprocess_run(cmd, timeout=RUN_TIMEOUT_S, env=single_thread_env())
    (out / "stdout.txt").write_text(output)
    (out / _RETURNCODE_FILE).write_text(f"{rc}\n")
    return f"{name}_{arm}", rc


def cmd_run(args: argparse.Namespace) -> int:
    out_root = Path(args.out_dir)
    # Longest runs first (PANEL is ordered by size; "full" costs more than "value"),
    # so the slowest jobs do not start last and set the wall time.
    jobs = [
        (n, s, a)
        for n, s in reversed(PANEL)
        for a in reversed(ARMS)
        if (not args.only or n in args.only) and (not args.arms or a in args.arms)
    ]
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run_one, out_root, *job) for job in jobs]
        for future in as_completed(futures):
            key, rc = future.result()
            print(f"{'ok  ' if rc == 0 else 'FAIL'} {key} (rc={rc})", flush=True)
            failed += rc != 0
    return 1 if failed else 0


def _is_timing(col: str) -> bool:
    return col in _TIMING_COLS or col.startswith("t_")


def _csv_rows(path: Path) -> list[dict]:
    with path.open(newline="") as fp:
        return [{k: v for k, v in row.items() if not _is_timing(k)} for row in csv.DictReader(fp)]


def _json_changed_keys(fa: Path, fb: Path, ignore, normalize=lambda j: j) -> list[str]:
    ja, jb = normalize(json.loads(fa.read_text())), normalize(json.loads(fb.read_text()))
    return sorted(k for k in ja.keys() | jb.keys() if not ignore(k) and ja.get(k) != jb.get(k))


def _drop_tight_seconds(result: dict) -> dict:
    """result.json with ``tight_relax.seconds`` (wall clock) removed; the tight
    optimizer, count and fallbacks are still compared."""
    tight = result.get("tight_relax")
    if isinstance(tight, dict):
        result["tight_relax"] = {k: v for k, v in tight.items() if k != "seconds"}
    return result


def _compare_run(a: Path, b: Path) -> list[str]:
    problems = []
    files_a = {p.name for p in a.iterdir()} - _UNCOMPARED_FILES
    files_b = {p.name for p in b.iterdir()} - _UNCOMPARED_FILES
    for missing in sorted(files_a - files_b):
        problems.append(f"only in baseline: {missing}")
    for added in sorted(files_b - files_a):  # a new output is not a regression
        print(f"    note {a.name}: new output {added}")
    for fname in sorted(files_a & files_b):
        fa, fb = a / fname, b / fname
        if fname == "run_params.json":
            changed = _json_changed_keys(fa, fb, _RUN_PARAMS_PATH_KEYS.__contains__)
            if changed:
                print(f"    note {a.name}: run_params keys changed: {changed}")
        elif fname == "result.json":
            changed = _json_changed_keys(fa, fb, _is_timing, _drop_tight_seconds)
            if changed:
                problems.append(f"result.json: differs in {changed}")
        elif fname.endswith(".csv"):
            ra, rb = _csv_rows(fa), _csv_rows(fb)
            if ra != rb:
                first = next(
                    (i for i, (x, y) in enumerate(zip(ra, rb)) if x != y), min(len(ra), len(rb))
                )
                problems.append(
                    f"{fname}: differs (rows {len(ra)} vs {len(rb)}, first diff row {first})"
                )
        elif fa.read_bytes() != fb.read_bytes():
            problems.append(f"{fname}: bytes differ")
    return problems


def _run_failed(run: Path) -> str | None:
    """Why ``run`` cannot be compared (missing or non-zero exit status), or None."""
    rc_file = run / _RETURNCODE_FILE
    if not rc_file.is_file():
        return f"no {_RETURNCODE_FILE} file (run incomplete?)"
    rc = rc_file.read_text().strip()
    return None if rc == "0" else f"run exited with code {rc}"


def cmd_compare(args: argparse.Namespace) -> int:
    base, cur = Path(args.baseline), Path(args.current)
    for root in (base, cur):
        if not root.is_dir():
            print(f"panel directory not found: {root}")
            return 2
    runs = sorted(p for p in base.iterdir() if p.is_dir())
    if not runs:
        print(f"baseline {base} contains no runs")
        return 2
    n_bad = 0
    for run in runs:
        other = cur / run.name
        if not other.is_dir():
            print(f"MISSING {run.name}")
            n_bad += 1
            continue
        failures = [
            f"{side}: {why}"
            for side, path in (("baseline", run), ("current", other))
            if (why := _run_failed(path))
        ]
        if failures:
            print(f"FAIL {run.name}")
            for f in failures:
                print(f"    {f}")
            n_bad += 1
            continue
        problems = _compare_run(run, other)
        print(f"{'same' if not problems else 'DIFF'} {run.name}")
        for p in problems:
            print(f"    {p}")
        n_bad += bool(problems)
    print(f"\n{n_bad} run(s) differ or failed" if n_bad else "\npanel bit-identical")
    return 1 if n_bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="run the panel into OUT_DIR")
    p_run.add_argument("out_dir")
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--only", nargs="*", help="restrict to these molecule names")
    p_run.add_argument("--arms", nargs="*", choices=list(ARMS), help="restrict to these arms")
    p_cmp = sub.add_parser("compare", help="compare two panel output trees")
    p_cmp.add_argument("baseline")
    p_cmp.add_argument("current")
    args = parser.parse_args()
    return cmd_run(args) if args.cmd == "run" else cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
