"""Run a sweep: one bouquet subprocess per (arm, molecule, seed), with resume,
retry and thread pinning. See :mod:`_bench` for the sweep design."""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from _bench.logparse import parse_run_output, parse_trajectory
from _bench.manifest import load_molecules, predict_bo_budget

# Tidy summary-CSV columns.
FIELDNAMES = [
    "config",
    "name",
    "smiles",
    "num_dihedrals",
    "seed",
    "success",
    "best_step",
    "low_step",
    "good_step",
    "e_e0_constrained",
    "e_e0_unconstrained",
]


# Per-evaluation trajectory CSV columns (one row per search evaluation).
TRAJ_FIELDNAMES = [
    "config",
    "name",
    "seed",
    "num_dihedrals",
    "eval_index",  # 0 = start point, then 1..K in evaluation order
    "phase",  # start | init | bo
    "e_e0",  # this evaluation's relative energy (eV)
    "best_so_far",  # running min of e_e0 up to and including this evaluation
    "n_search_evals",  # K: total init+BO evaluations in this trial
]


def subprocess_run(
    cmd: list[str], timeout: float | None = None, env: dict | None = None
) -> tuple[str, int]:
    """Run a command, returning (combined stdout+stderr, returncode).

    Logging may go to either stream, so both are combined for parsing. If
    ``timeout`` (seconds) is given and exceeded, the child is killed and a
    non-zero return code (124, matching coreutils ``timeout``) is returned along
    with whatever output was captured before the kill -- some molecules (large,
    very flexible) can run effectively forever, so the sweep must not block on
    one trial. ``env`` overrides the child environment (e.g. pinning BLAS threads
    for run-to-run determinism); None inherits the parent's.
    """

    def _text(x) -> str:  # TimeoutExpired output is sometimes bytes even w/ text=True
        if x is None:
            return ""
        return x.decode("utf-8", "replace") if isinstance(x, bytes) else x

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            env=env,
        )
        return result.stdout + "\n" + result.stderr, result.returncode
    except subprocess.TimeoutExpired as e:
        out = _text(e.stdout) + "\n" + _text(e.stderr)
        return out + f"\n[sweep] trial killed after {timeout:g}s timeout\n", 124


def single_thread_env() -> dict:
    """Parent environment with BLAS/OpenMP thread counts pinned to 1.

    The gradient-GP fit and the acquisition optimizer use multi-threaded BLAS,
    whose reduction order is not deterministic run-to-run; the chaotic BO search
    amplifies the resulting ~1e-6 noise into different basins (two identical runs
    can finish ~0.02 eV apart). Pinning to one thread makes a run bit-reproducible
    from its seed, which is what the paired (common-random-number) comparison needs
    to actually cancel noise between arms. The trade-off is slower per-trial fits.
    """

    return dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )


def require_single_surface(energy: str | None, optimizer: str | None) -> None:
    """Exit unless ``energy == optimizer``. ``--use-gradients`` with ``--relax``
    needs a single surface so the projected torsion gradient equals dE*/dtheta at the
    constrained minimum of the energy calculator (see bouquet.cli)."""
    if energy != optimizer:
        sys.exit(
            f"--use-gradients with --relax requires --energy == --optimizer "
            f"(got {energy} / {optimizer}); the torsion gradient is only "
            "dE*/dtheta at a constrained minimum of the energy calculator."
        )


def build_traj_rows(config: str, name: str, seed: int, num_dihedrals, log_text: str) -> list[dict]:
    """Build trajectory rows (running best-so-far) for one trial's log."""
    traj = parse_trajectory(log_text)
    k = len(traj)
    nd = num_dihedrals if num_dihedrals is not None else ""
    # eval 0: the start point, which is evaluated with E-E0 = 0 by definition.
    rows = [
        {
            "config": config,
            "name": name,
            "seed": seed,
            "num_dihedrals": nd,
            "eval_index": 0,
            "phase": "start",
            "e_e0": 0.0,
            "best_so_far": 0.0,
            "n_search_evals": k,
        }
    ]
    best = 0.0
    for i, (phase, e) in enumerate(traj, start=1):
        best = min(best, e)
        rows.append(
            {
                "config": config,
                "name": name,
                "seed": seed,
                "num_dihedrals": nd,
                "eval_index": i,
                "phase": phase,
                "e_e0": e,
                "best_so_far": best,
                "n_search_evals": k,
            }
        )
    return rows


def safe_filename(name: str) -> str:
    """Make a molecule name safe to use as a filename component."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_") or "mol"


def trial_path(directory: Path, config: str, name: str, seed, suffix: str) -> Path:
    """Per-trial output file (certificate, geometry trail, failure log) in ``directory``."""
    return directory / f"{config}_{safe_filename(name)}_seed{seed}{suffix}"


def run_one(
    config: str,
    extra_args: list[str],
    smiles: str,
    name: str,
    seed: int,
    energy_method: str | None,
    optimizer_method: str | None,
    timeout: float | None = None,
    fail_log_dir: Path | None = None,
    env: dict | None = None,
    num_steps: int | None = None,
    cert_dir: Path | None = None,
    cert_betas: str | None = None,
    geom_dir: Path | None = None,
) -> tuple[dict, list[dict], list[dict]]:
    """Run a single (config, molecule, seed) trial.

    Returns ``(summary_row, traj_rows, cert_rows)``: the tidy summary dict, the
    per-evaluation trajectory rows (running best-so-far), and the per-BO-step
    stopping-rule certificate rows (empty unless ``cert_dir`` is given).
    ``extra_args`` fully specifies the arm (including ``--priors`` if needed).
    A trial exceeding ``timeout`` seconds is killed and recorded as a failure.
    On any failure, the captured stdout+stderr is written under ``fail_log_dir``
    (if given) so crashes can be told apart from timeouts after the fact.

    ``num_steps`` overrides the budget: None uses ``--auto`` (the tiered table),
    an int passes ``--num-steps`` instead (e.g. the stopping-rule benchmark's
    per-molecule ceiling C(d), which must exceed the auto cap). ``cert_dir``
    enables per-step certificate logging: bouquet writes a per-trial CSV there
    (``--certificate-log``), which is read back and returned with id columns;
    ``cert_betas`` is the comma-separated beta grid passed to ``--certificate-betas``.
    """
    cmd = [
        sys.executable,
        "-m",
        "bouquet.cli",
        "--smiles",
        smiles,
        "--name",
        name,
        "--seed",
        str(seed),
        "--relax",
    ]
    # Budget: --auto (tiered table) by default, or an explicit per-molecule cap.
    cmd += ["--num-steps", str(num_steps)] if num_steps is not None else ["--auto"]
    # Per-step certificate logging (stopping-rule benchmark): bouquet writes the
    # CSV to cert_file; one file per trial key so concurrent workers never collide.
    cert_file = None
    if cert_dir is not None:
        cert_dir.mkdir(parents=True, exist_ok=True)
        cert_file = trial_path(cert_dir, config, name, seed, ".csv")
        cmd += ["--certificate-log", str(cert_file)]
        if cert_betas:
            cmd += ["--certificate-betas", cert_betas]
    # Per-trial geometry trail (best-improvement + final relaxed XYZ). Written
    # incrementally by the solver, so a timed-out trial keeps its improvements.
    if geom_dir is not None:
        geom_dir.mkdir(parents=True, exist_ok=True)
        geom_file = trial_path(geom_dir, config, name, seed, ".xyz")
        cmd += ["--geometry-log", str(geom_file)]
    cmd += extra_args
    if energy_method:
        cmd += ["--energy", energy_method]
    if optimizer_method:
        cmd += ["--optimizer", optimizer_method]

    proc, returncode = subprocess_run(cmd, timeout=timeout, env=env)
    parsed = parse_run_output(proc)
    # Mirror batch.py: a trial only counts as successful when the process exited
    # cleanly AND it completed (result.json, or the legacy best-step log line).
    ok = returncode == 0 and parsed["completed"]
    row = {
        "config": config,
        "name": name,
        "smiles": smiles,
        "num_dihedrals": parsed["num_dihedrals"] if parsed["num_dihedrals"] is not None else "",
        "seed": seed,
        "success": int(ok),
        "best_step": parsed["best_step"] if ok else "",
        "low_step": parsed["low_step"] if ok else "",
        "good_step": parsed["good_step"] if ok else "",
        "e_e0_constrained": parsed["e_e0_constrained"] if ok else "",
        "e_e0_unconstrained": parsed["e_e0_unconstrained"] if ok else "",
    }
    # Persist the log of a failed trial for diagnosis (timeout vs. crash vs. a
    # ValueError like the gradient single-surface check). Unique filename per
    # trial key, so concurrent workers never collide -- no lock needed.
    if not ok and fail_log_dir is not None:
        fail_log_dir.mkdir(parents=True, exist_ok=True)
        log_path = trial_path(fail_log_dir, config, name, seed, ".log")
        with open(log_path, "w") as f:
            f.write(
                f"# cmd: {' '.join(cmd)}\n# returncode: {returncode}"
                f"{'  (124 = timeout)' if returncode == 124 else ''}\n\n"
            )
            f.write(proc)

    # Only emit trajectory rows for cleanly-exited runs; a crashed process may
    # have produced a partial/misleading log.
    traj_rows = (
        build_traj_rows(config, name, seed, parsed["num_dihedrals"], proc)
        if returncode == 0
        else []
    )

    # Certificate rows: read bouquet's per-trial CSV and prepend trial-identifying
    # columns. Kept for clean exits AND timeouts (returncode 124): a timed-out
    # high-d trial is a *right-censored* observation, and its partial trajectory is
    # exactly what the survival analysis needs -- discarding it would bias the
    # budget. Each row is stamped ``censored`` so the replay treats it correctly.
    # A crash (other returncodes) may leave a truncated line, so guard the read and
    # drop a trailing partial row defensively.
    cert_rows: list[dict] = []
    if cert_file is not None and returncode in (0, 124) and cert_file.exists():
        nd = parsed["num_dihedrals"] if parsed["num_dihedrals"] is not None else ""
        censored = int(returncode == 124)
        with open(cert_file, newline="") as f:
            raw = list(csv.DictReader(f))
        if censored and raw and any(v in (None, "") for v in raw[-1].values()):
            raw = raw[:-1]  # drop a half-written final row from the kill
        for crow in raw:
            cert_rows.append(
                {
                    "config": config,
                    "name": name,
                    "seed": seed,
                    "num_dihedrals": nd,
                    "censored": censored,
                    **crow,
                }
            )
    return row, traj_rows, cert_rows


def _flag_int(extra_args: list[str], flag: str) -> int | None:
    """The int value following ``flag`` in a CLI-arg list, or None if the flag is
    absent or its value can't be parsed."""
    if flag in extra_args:
        try:
            return int(extra_args[extra_args.index(flag) + 1])
        except (IndexError, ValueError):
            return None
    return None


def arm_freezes_hypers(extra_args: list[str]) -> bool:
    """True if the gradient arm uses the freeze schedule, so its whole-run gradient
    GP is tractable and the predictive skip should leave it in.

    Freezing is bouquet's default (``Configuration.grad_refit_dense_until`` defaults
    to 20), so a bare ``--use-gradients`` arm freezes and is exempt; only an explicit
    ``--grad-refit-dense-until 0`` -- the slow full-refit reference -- does NOT freeze
    and remains subject to the skip. (Mirrors that bouquet default; keep in sync.)"""
    return _flag_int(extra_args, "--grad-refit-dense-until") != 0


def load_done_keys(output_path: Path) -> set:
    """Return the set of (config, name, seed) already present in the output CSV."""
    done = set()
    if not output_path.exists():
        return done
    with open(output_path, newline="") as f:
        for row in csv.DictReader(f):
            done.add((row["config"], row["name"], str(row["seed"])))
    return done


def _filter_csv(path: Path, keep) -> int:
    """Rewrite ``path`` keeping only the rows for which ``keep(row)`` is true, with its
    existing header. Returns the number of rows removed (0: file left untouched)."""
    if not path.exists():
        return 0
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    kept = [r for r in rows if keep(r)]
    if len(kept) != len(rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(kept)
    return len(rows) - len(kept)


def _key(row: dict) -> tuple[str, str, str]:
    return (row["config"], row["name"], str(row["seed"]))


def drop_failed(
    output_path: Path, traj_path: Path, cert_path: Path | None = None, apply: bool = True
) -> set:
    """Remove every failed (``success != 1``) trial from the summary CSV and purge
    its rows from the trajectory CSV (and certificate CSV, if given). Returns the
    set of removed (config, name, seed) keys so a ``--resume`` afterwards re-runs
    exactly those trials. With ``apply=False`` (a dry run) nothing is rewritten.

    A clean-exit-but-unparsed trial can leave trajectory/certificate rows while
    still being recorded ``success=0``; purging them prevents duplicate rows when
    the retry succeeds.
    """
    if not output_path.exists():
        return set()
    with open(output_path, newline="") as f:
        failed = {_key(r) for r in csv.DictReader(f) if str(r.get("success")) != "1"}
    if failed and apply:
        for path in (output_path, traj_path, cert_path):
            if path is not None:
                _filter_csv(path, lambda r: _key(r) not in failed)
    return failed


def drop_orphan_rows(output_path: Path, traj_path: Path, cert_path: Path | None = None) -> int:
    """Purge trajectory/certificate rows of trials with no summary row.

    A trial's summary row is written last, so it marks the trial complete; rows
    without one belong to an attempt that was killed mid-write, which a resume
    re-runs. Dropping them first keeps the re-run from duplicating them.
    """
    if not output_path.exists():
        return 0
    done = load_done_keys(output_path)
    return sum(
        _filter_csv(path, lambda r: _key(r) in done)
        for path in (traj_path, cert_path)
        if path is not None
    )


def run_sweep(
    args: argparse.Namespace,
    configurations: dict[str, list[str]],
    num_steps_fn=None,
    mol_skip_fn=None,
) -> None:
    """Run every (config, molecule, seed) trial; append to summary + trajectory CSVs.

    ``configurations`` maps each arm label to its full extra CLI args.
    ``mol_skip_fn``: optional ``(smiles, name) -> bool``; when it returns True the
    molecule is dropped from the run entirely (e.g. skip d > 12 in the benchmark).
    ``num_steps_fn``: optional ``smiles -> Optional[int]`` giving a per-molecule
    budget that overrides ``--auto`` (e.g. the stopping-rule benchmark's ceiling
    C(d)); None (default) keeps every trial on the tiered ``--auto`` budget.

    With ``args.certificate`` set, each trial also logs the per-BO-step
    certificate; those rows are aggregated into a master certificate CSV
    (``args.certificate_output`` or ``<output stem>_cert.csv``).
    """
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    configs = args.configs.split(",") if args.configs else list(configurations)
    for c in configs:
        if c not in configurations:
            sys.exit(f"Unknown config '{c}'. Known: {', '.join(configurations)}")

    # --use-gradients passthrough: turn on the gradient-enhanced GP for every arm
    # (requires a single surface; see require_single_surface / bouquet.cli).
    if getattr(args, "use_gradients", False):
        require_single_surface(args.energy, args.optimizer)
        configurations = {
            label: a if "--use-gradients" in a else a + ["--use-gradients"]
            for label, a in configurations.items()
        }
        print("Gradients ON for all arms (--use-gradients; freeze schedule by default).")

    mols = load_molecules(args.input, args.smiles_column, args.name_column)
    print(f"Loaded {len(mols)} molecules; seeds={seeds}; configs={configs}")

    # Ensure the output directory exists so the CSV writers below don't fail.
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Trajectory CSV path: explicit, or "<output stem>_traj<suffix>".
    traj_path = args.traj_output or args.output.with_name(
        f"{args.output.stem}_traj{args.output.suffix or '.csv'}"
    )

    # Certificate aggregation (stopping-rule benchmark). Master CSV columns are the
    # id columns + bouquet's per-step certificate columns (one lb_b<beta> per beta);
    # per-trial CSVs are written under cert_dir then read back in run_one.
    cert_enabled = getattr(args, "certificate", False)
    cert_path = cert_dir = cert_fieldnames = cert_betas = None
    if cert_enabled:
        from bouquet.config import (
            DEFAULT_CERTIFICATE_BETAS,
            format_certificate_betas,
            parse_certificate_betas,
        )
        from bouquet.io import (
            CERTIFICATE_BASE_FIELDNAMES,
            CERTIFICATE_DIAG_FIELDNAMES,
            certificate_lb_column,
        )

        cert_betas = getattr(args, "certificate_betas", None) or format_certificate_betas(
            DEFAULT_CERTIFICATE_BETAS
        )
        betas = parse_certificate_betas(cert_betas)
        cert_path = getattr(args, "certificate_output", None) or args.output.with_name(
            f"{args.output.stem}_cert{args.output.suffix or '.csv'}"
        )
        cert_dir = getattr(args, "certificate_dir", None) or args.output.with_name(
            f"{args.output.stem}_certfiles"
        )
        cert_fieldnames = (
            ["config", "name", "seed", "num_dihedrals", "censored"]
            + CERTIFICATE_BASE_FIELDNAMES
            + [certificate_lb_column(b) for b in betas]
            + CERTIFICATE_DIAG_FIELDNAMES
        )

    # Geometry trail: per-trial best-improvement XYZs under cert_dir's sibling dir.
    geom_enabled = getattr(args, "geometry", False)
    geom_dir = None
    if geom_enabled:
        geom_dir = getattr(args, "geometry_dir", None) or args.output.with_name(
            f"{args.output.stem}_geom"
        )

    # --retry-failed: strip prior failures from both CSVs so they re-run; everything
    # successful is still skipped (it implies resume). Without it, --resume skips ALL
    # recorded trials, failures included.
    retry = getattr(args, "retry_failed", False)
    removed = set()
    if retry:
        removed = drop_failed(args.output, traj_path, cert_path, apply=not args.dry_run)
        print(
            f"--retry-failed: {'would remove' if args.dry_run else 'removed'} "
            f"{len(removed)} failed trial(s); they will be re-run, successful trials skipped."
        )
    if (args.resume or retry) and not args.dry_run:
        n_orphans = drop_orphan_rows(args.output, traj_path, cert_path if cert_enabled else None)
        if n_orphans:
            print(f"Dropped {n_orphans} trajectory/certificate row(s) of incomplete trials.")

    # Build the full task list, then drop any already-done (resume).
    done = load_done_keys(args.output) - removed if (args.resume or retry) else set()
    if not args.output.exists():
        with open(args.output, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDNAMES).writeheader()
    if not traj_path.exists():
        with open(traj_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=TRAJ_FIELDNAMES).writeheader()
    if cert_enabled:
        cert_path.parent.mkdir(parents=True, exist_ok=True)
        if not cert_path.exists():
            with open(cert_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=cert_fieldnames).writeheader()
        else:
            # Resume/append: a header that doesn't match the current schema (e.g. the
            # --certificate-betas grid changed) would silently misalign appended rows.
            with open(cert_path, newline="") as f:
                existing_header = next(csv.reader(f), [])
            legacy = cert_fieldnames[: len(cert_fieldnames) - len(CERTIFICATE_DIAG_FIELDNAMES)]
            if existing_header == legacy:
                # A sweep started before the acquisition diagnostics existed: keep
                # appending in ITS layout (the extra keys are dropped by the
                # extrasaction="ignore" writer below) rather than refusing to resume.
                cert_fieldnames = legacy
                print(
                    f"{cert_path}: pre-diagnostics certificate header; resuming "
                    "without the t_cert/t_prior/acq_* columns."
                )
            elif existing_header != cert_fieldnames:
                raise SystemExit(
                    f"{cert_path} header does not match the current certificate schema "
                    "(did --certificate-betas change?). Move it aside or pass a fresh "
                    "--certificate-output."
                )

    # Predictive skip: drop any gradient arm whose gradient-GP phase would exceed
    # this many BO steps for a molecule (its per-step cost grows steeply, so big
    # molecules run for hours and time out). Estimated from dihedral count up front
    # so we never pay the wall-clock to discover it. 0 disables.
    skip_thresh = getattr(args, "skip_grad_above_steps", 0) or 0
    budget_cache: dict[str, int | None] = {}
    skipped = []

    def predicted_skip(config: str, smiles: str, name: str) -> bool:
        if skip_thresh <= 0:
            return False
        extra = configurations[config]
        if "--use-gradients" not in extra:
            return False
        if arm_freezes_hypers(extra):  # the freeze schedule keeps it tractable
            return False
        if smiles not in budget_cache:
            budget_cache[smiles] = predict_bo_budget(smiles)
        budget = budget_cache[smiles]
        if budget is None:  # couldn't predict -> don't skip, just run it
            return False
        # A gradient arm runs the gradient GP for its whole BO budget.
        if budget > skip_thresh:
            skipped.append((config, name, budget))
            return True
        return False

    # Per-molecule budget override (e.g. the ceiling C(d)); cached per smiles.
    num_steps_cache: dict[str, int | None] = {}

    def steps_for(smiles: str) -> int | None:
        if num_steps_fn is None:
            return None
        if smiles not in num_steps_cache:
            num_steps_cache[smiles] = num_steps_fn(smiles)
        return num_steps_cache[smiles]

    # Molecule-level skip (e.g. d above a cap): drop the molecule for all configs
    # and seeds before the run. Cached by name so the predicate runs once each.
    mol_skipped = []
    skip_cache: dict[str, bool] = {}

    def mol_skip(smiles: str, name: str) -> bool:
        if mol_skip_fn is None:
            return False
        if name not in skip_cache:
            skip_cache[name] = bool(mol_skip_fn(smiles, name))
            if skip_cache[name]:
                mol_skipped.append(name)
        return skip_cache[name]

    # Per-trial files (certificates, geometry trails, failure logs) are named by
    # safe_filename(name); two names that sanitize alike would overwrite each other.
    by_file: dict[str, str] = {}
    for _smiles, name in mols:
        other = by_file.setdefault(safe_filename(name), name)
        if other != name:
            sys.exit(f"molecule names {other!r} and {name!r} map to the same file names")

    tasks = []
    for config in configs:
        for smiles, name in mols:
            if mol_skip(smiles, name) or predicted_skip(config, smiles, name):
                continue
            for seed in seeds:
                if (config, name, str(seed)) in done:
                    continue
                tasks.append((config, smiles, name, seed, steps_for(smiles)))

    if mol_skipped:
        print(
            f"Skipped {len(mol_skipped)} molecule(s) via mol_skip_fn (e.g. above the dihedral cap)."
        )

    if skipped:
        print(
            f"\nPredictively skipped {len(skipped)} (config, molecule) cell(s) "
            f"with > {skip_thresh} gradient-GP steps (all seeds each):"
        )
        for config, name, budget in skipped:
            print(f"  SKIP {config:<16} {name:<20} ({budget} gradient-GP steps)")
        print()

    total = len(tasks)
    print(f"{total} trials to run ({len(done)} already done){' [DRY RUN]' if args.dry_run else ''}")
    if args.dry_run or total == 0:
        return

    write_lock = threading.Lock()
    counter = {"n": 0}

    # A non-positive --timeout disables the per-trial kill.
    timeout = args.timeout if getattr(args, "timeout", 0) and args.timeout > 0 else None

    # Failed-trial logs land in <output stem>_failed/ by default; --no-fail-logs off.
    fail_log_dir = None
    if not getattr(args, "no_fail_logs", False):
        fail_log_dir = args.fail_log_dir or args.output.with_name(f"{args.output.stem}_failed")

    # Pin BLAS threads to 1 for bit-reproducible runs (real common-random-number
    # pairing) at the cost of speed. On by default; --no-single-thread opts out.
    env = single_thread_env() if getattr(args, "single_thread", True) else None
    if env is not None:
        print(
            "Single-threaded (OMP/MKL/OPENBLAS=1): runs are seed-reproducible for "
            "clean paired comparison. Pass --no-single-thread for raw speed."
        )
    else:
        print(
            "WARNING: --no-single-thread: multi-threaded BLAS is non-deterministic; "
            "the paired comparison carries a ~0.02 eV run-to-run noise floor."
        )

    def submit(task):
        config, smiles, name, seed, num_steps = task
        return run_one(
            config,
            configurations[config],
            smiles,
            name,
            seed,
            args.energy,
            args.optimizer,
            timeout=timeout,
            fail_log_dir=fail_log_dir,
            env=env,
            num_steps=num_steps,
            cert_dir=cert_dir if cert_enabled else None,
            cert_betas=cert_betas,
            geom_dir=geom_dir,
        )

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(submit, t): t for t in tasks}
        for fut in as_completed(futures):
            task = futures[fut]
            try:
                row, traj_rows, cert_rows = fut.result()
            except Exception as e:  # keep the sweep alive on a single failure
                config, smiles, name, seed, _ = task
                row = {f: "" for f in FIELDNAMES}
                row.update(
                    {"config": config, "name": name, "smiles": smiles, "seed": seed, "success": 0}
                )
                traj_rows = []
                cert_rows = []
                print(f"  ERROR {config}/{name}/{seed}: {e}")
            # The summary row goes last: its presence marks the trial complete (see
            # drop_orphan_rows), so a kill mid-write leaves the trial to be re-run.
            with write_lock:
                if traj_rows:
                    with open(traj_path, "a", newline="") as f:
                        csv.DictWriter(f, fieldnames=TRAJ_FIELDNAMES).writerows(traj_rows)
                if cert_enabled and cert_rows:
                    with open(cert_path, "a", newline="") as f:
                        csv.DictWriter(
                            f, fieldnames=cert_fieldnames, extrasaction="ignore"
                        ).writerows(cert_rows)
                with open(args.output, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=FIELDNAMES).writerow(row)
                counter["n"] += 1
                n = counter["n"]
            e = row.get("e_e0_unconstrained", "")
            bs = row.get("best_step", "")
            tag = "" if row.get("success") else "  FAILED (crash/timeout)"
            print(
                f"[{n}/{total}] {row['config']:<16} {row['name']:<16} "
                f"seed={row['seed']:<7} best_step={bs} E-E0={e}{tag}"
            )

    prog = Path(sys.argv[0]).name
    print(f"\nDone in {time.time() - t0:.0f}s. Wrote {args.output} and {traj_path}")
    if cert_enabled:
        print(f"      certificate rows -> {cert_path}")
    if geom_enabled:
        print(f"      geometry trails  -> {geom_dir}/")
    print(f"Next: python {prog} analyze {args.output}")
    print(f"      python {prog} traj {traj_path}")
