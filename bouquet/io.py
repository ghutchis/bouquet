"""Input/Output and logging utilities for Bouquet"""

from __future__ import annotations

# ase is only needed when structures are actually written; defer it (and the xyz
# writer) so importing this module for logging setup alone stays cheap. 3.15+.
__lazy_modules__ = [
    "ase",
    "ase.io.xyz",
]

import hashlib
import json
import logging
import re
import sys
from collections.abc import Callable
from csv import DictWriter
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any

from ase import Atoms
from ase.io.xyz import simple_write_xyz

from bouquet.config import KCAL_TO_EV


def setup_logging(out_dir: Path, logger_name: str = "bouquet") -> logging.Logger:
    """Configure logging to both file and stdout.

    Args:
        out_dir: Directory where runtime.log will be created
        logger_name: Name for the logger (default: "bouquet")

    Returns:
        Configured logger instance
    """
    # Configure the named "bouquet" logger directly rather than via
    # logging.basicConfig, which is a no-op after the first call: multiple
    # programmatic runs in one process would otherwise keep logging to the first
    # run's handlers/files. Replace (and close) any handlers left from a previous
    # run so this run's records go to this run's out_dir.
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(out_dir / "runtime.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    # Handlers live on this logger; don't also bubble to the root logger (avoids
    # duplicate lines if the root is configured elsewhere).
    logger.propagate = False

    return logger


def _slugify_name(name: str, max_length: int = 60) -> str:
    """Sanitize a display name/SMILES into a single safe path segment.

    Replaces any character outside ``[A-Za-z0-9._-]`` (including path separators)
    with ``_``, collapses runs of ``_`` to a single one, and caps the length so a
    long SMILES cannot blow out the path. When the sanitized name exceeds
    ``max_length`` the middle is elided (``head...tail``) rather than truncated
    from the tail, so both ends stay recognizable; the caller's params hash keeps
    the full directory name unique. Falls back to ``"mol"`` if nothing usable
    remains.
    """
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    slug = re.sub(r"_+", "_", slug).strip("._")
    if len(slug) > max_length:
        ellipsis = "..."
        tail_length = 10
        head_length = max_length - len(ellipsis) - tail_length
        slug = f"{slug[:head_length].strip('._')}{ellipsis}{slug[-tail_length:].strip('._')}"
    return slug or "mol"


def create_output_directory(name: str, seed: int, energy_method: str, args_dict: dict) -> Path:
    """Create the output directory for a run.

    Args:
        name: Name of the molecule/run
        seed: Random seed used
        energy_method: Energy method being used
        args_dict: Dictionary of all arguments (for hashing)

    Returns:
        Path to the created output directory
    """
    params_hash = hashlib.sha256(
        json.dumps(args_dict, sort_keys=True, default=str).encode()
    ).hexdigest()
    # Sanitize the display name before putting it in a path: raw names/SMILES can
    # contain path separators and other filesystem-hostile characters (e.g.
    # r"C/C=C\C" would otherwise create nested "solutions/C/C=C\C-..." dirs). The
    # params hash keeps the directory unique, and the original name is preserved in
    # run_params.json.
    slug = _slugify_name(name)
    # A "mace:<path-or-url>" method names a model file: label the run with the
    # file's stem, not its whole path (whose separators would nest directories).
    prefix, sep, source = energy_method.partition(":")
    method = _slugify_name(f"{prefix}-{Path(source).stem}" if sep else energy_method)
    out_dir = Path.cwd() / f"solutions/{slug}-{seed}-{method}-{params_hash[-6:]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_run_parameters(out_dir: Path, args_dict: dict) -> None:
    """Save run parameters to a JSON file.

    Args:
        out_dir: Output directory
        args_dict: Dictionary of arguments to save
    """
    with (out_dir / "run_params.json").open("w", encoding="utf-8") as fp:
        json.dump(args_dict, fp, default=str, indent=2, sort_keys=True)
        fp.write("\n")


def write_run_result(out_dir: Path, result: dict) -> None:
    """Write the run summary to ``out_dir/result.json`` (see solver._write_run_result)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "result.json").open("w", encoding="utf-8") as fp:
        json.dump(result, fp, indent=2, sort_keys=True)
        fp.write("\n")


def save_structure(out_dir: Path, atoms: Atoms, filename: str, comment: str = "") -> None:
    """Save an atomic structure to an XYZ file.

    Args:
        out_dir: Output directory
        atoms: Atoms object to save
        filename: Name of the file (e.g., "initial.xyz")
        comment: Optional comment for the XYZ file
    """
    with (out_dir / filename).open("w", encoding="utf-8") as fp:
        simple_write_xyz(fp, [atoms], comment=comment)


def start_xyz_trail(path: str | Path) -> Path:
    """Create (or truncate) an empty multi-frame XYZ file for :func:`append_xyz_frame`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.open("w", encoding="utf-8").close()
    return path


def append_xyz_frame(path: Path, atoms: Atoms, comment: str = "") -> None:
    """Append one structure as a frame to a multi-frame XYZ file (created if absent).

    Used for the stopping-rule benchmark's geometry trail (one frame per best-so-far
    improvement, plus the final relaxed best); writing incrementally means a
    timed-out/censored run still keeps the improvements it found before the kill.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        simple_write_xyz(fp, [atoms], comment=comment)


def atoms_to_xyz_string(atoms: Atoms) -> str:
    """Convert an Atoms object to an XYZ format string.

    Args:
        atoms: Atoms object to convert

    Returns:
        XYZ format string
    """
    xyz = StringIO()
    simple_write_xyz(xyz, [atoms])
    return xyz.getvalue()


# Columns of the per-evaluation structure log (structures.csv).
STRUCTURE_LOG_FIELDNAMES = ["time", "coords", "xyz", "energy", "ediff"]


def initialize_structure_log(
    out_dir: Path, log_path: Path | None = None, append: bool = False
) -> tuple[Path, Path]:
    """Initialize the structure logging files.

    Creates the CSV log file with headers and returns paths for logging.

    Args:
        out_dir: Output directory.
        log_path: Optional explicit path for the per-evaluation CSV, overriding
            ``out_dir/structures.csv``. Benchmarks use this to collect every
            trial's (coords, energy) trail into one place instead of hunting
            through per-run solution directories; the ensemble XYZ stays beside
            it. Parent directories are created.
        append: Continue existing files (a later stage of the same run) instead
            of starting them afresh.

    Returns:
        Tuple of (log_path, ensemble_path)
    """
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        ens_path = log_path.with_suffix(".ensemble.xyz")
    else:
        log_path = out_dir / "structures.csv"
        ens_path = out_dir / "ensemble.xyz"

    if append:
        return log_path, ens_path
    with log_path.open("w", newline="", encoding="utf-8") as fp:
        writer = DictWriter(fp, STRUCTURE_LOG_FIELDNAMES)
        writer.writeheader()
    # The structure logger appends each evaluated geometry to ens_path; start it
    # empty too, so a rerun into the same directory keeps the two files in step.
    start_xyz_trail(ens_path)

    return log_path, ens_path


def create_structure_logger(
    log_path: Path, ens_path: Path, start_energy: float
) -> Callable[[Any, Atoms, float], None]:
    """Create a function to log structure entries.

    Args:
        log_path: Path to the CSV log file
        ens_path: Path to the ensemble XYZ file
        start_energy: Reference energy for computing energy differences

    Returns:
        Function that takes (coords, atoms, energy) and logs the entry
    """

    def add_entry(coords, atoms: Atoms, energy: float) -> None:
        with log_path.open("a", newline="", encoding="utf-8") as fp:
            writer = DictWriter(fp, STRUCTURE_LOG_FIELDNAMES)
            writer.writerow(
                {
                    "time": datetime.now().timestamp(),
                    "coords": [float(c) for c in coords],
                    "xyz": atoms_to_xyz_string(atoms),
                    "energy": energy,
                    "ediff": energy - start_energy,
                }
            )
        with ens_path.open("a", encoding="utf-8") as fp:
            simple_write_xyz(fp, [atoms], comment=f"\t{energy}")

    return add_entry


# Base columns for the per-step stopping-rule certificate log. Energies are in
# relative eV (the e_e0 convention); n_calls is cumulative energy evaluations. One
# ``lb_b<beta>`` column per calibration beta is appended at logger-creation time
# (see certificate_lb_column / create_certificate_logger).
CERTIFICATE_BASE_FIELDNAMES = [
    "step",  # 0-based BO step index
    "e_eval",  # relative energy evaluated this step (eV)
    "e_best",  # running best (min) relative energy after this step (eV)
    "mu_min",  # GP posterior global-min estimate min_x mu_t(x) (eV)
    "alpha_max",  # max expected improvement over the pool (eV, plain not log)
    "n_calls",  # cumulative energy evaluations (start + init + BO so far)
    "wall_s",  # seconds elapsed in the BO loop up to this step
    "t_select",  # seconds this step in GP fit/condition + acquisition (+certificate)
    "t_eval",  # seconds this step in the xTB energy evaluation + relaxation
    "t_gp_fit",  # subset of t_select: GP construction + fit/condition
    "t_acq",  # subset of t_select: acquisition build + optimize_acqf
    "t_collective",  # collective (low-mode/category) step: kick + unconstrained relax
    # (GFN2). 0 on standard BO steps; t_select/t_eval are 0 on these.
    # ... then one lb_b<beta> column per beta (the certificate lower bound),
    # ... then CERTIFICATE_DIAG_FIELDNAMES.
]

# Per-step acquisition cost diagnostics, appended AFTER the lb_b<beta> columns so
# positional readers of older layouts are unaffected. Blank on rows with no GP step
# (collective / graph-crossover). See surrogate.select_next_point.
CERTIFICATE_DIAG_FIELDNAMES = [
    "t_cert",  # subset of t_select: the certificate computation itself
    "t_prior",  # subset of t_acq: PiBO prior forward time (0 when inactive)
    "acq_calls",  # acquisition forward calls in the L-BFGS refinement (~ evals
    # of the slowest restart, + 1 final scoring call)
    "acq_points",  # sum of active restarts over those calls
    "acq_restarts",  # restarts run; acq_points / acq_restarts = mean evals/restart
]


def certificate_lb_column(beta: float) -> str:
    """Column name for the certificate lower bound at confidence multiplier ``beta``."""
    return f"lb_b{beta:g}"


def create_certificate_logger(
    log_path: Path, betas: tuple[float, ...], append: bool = False
) -> Callable[..., None]:
    """Create a per-BO-step logger for the stopping-rule certificate.

    Writes the header to ``log_path`` (base columns + one ``lb_b<beta>`` column
    per entry in ``betas``), one row per BO step. Returned callable signature:
    ``(step, e_eval, e_best, n_calls, wall_s, cert)`` where ``cert`` is the dict
    produced by ``surrogate._compute_certificate`` (keys ``mu_min``/``alpha_max`` and
    ``lb``, a list of bounds aligned with ``betas``).

    Args:
        log_path: Path to the certificate CSV (overwritten with a fresh header).
        betas: Confidence multipliers whose lower bounds were logged, in the same
            order ``cert["lb"]`` is produced.
        append: Continue an existing log with the same columns (a later stage of
            the same run) instead of starting a fresh one.

    Returns:
        Callable that appends one certificate row per step.
    """
    lb_cols = [certificate_lb_column(b) for b in betas]
    fieldnames = CERTIFICATE_BASE_FIELDNAMES + lb_cols + CERTIFICATE_DIAG_FIELDNAMES
    if not append:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", newline="", encoding="utf-8") as fp:
            DictWriter(fp, fieldnames).writeheader()

    def add_cert(
        step: int,
        e_eval: float,
        e_best: float,
        n_calls: int,
        wall_s: float,
        cert: dict,
    ) -> None:
        # Step outcome from the arguments; every other column from the certificate.
        outcome = {
            "step": step,
            "e_eval": e_eval,
            "e_best": e_best,
            "n_calls": n_calls,
            "wall_s": wall_s,
        }
        row = {
            col: outcome[col] if col in outcome else cert.get(col)
            for col in CERTIFICATE_BASE_FIELDNAMES + CERTIFICATE_DIAG_FIELDNAMES
        }
        row.update(zip(lb_cols, cert.get("lb", [])))
        with log_path.open("a", newline="", encoding="utf-8") as fp:
            DictWriter(fp, fieldnames).writerow(row)

    return add_cert


def save_ensemble(out_dir: Path, ensemble: list[tuple[Atoms, float, float]]) -> None:
    """Write the final Boltzmann ensemble to disk.

    Produces two files in ``out_dir``:
      * ``ensemble_final.xyz`` -- one frame per conformer (sorted by energy),
        each comment line carrying the relative energy (kcal/mol, measured from
        the lowest ensemble member) and the Boltzmann population; and
      * ``ensemble.csv`` -- a summary table of index, relative energy, and weight.

    Args:
        out_dir: Output directory.
        ensemble: List of ``(atoms, relative_energy_eV, weight)`` sorted by
            energy ascending (as returned by the solver). The energies are
            relative to the run start; this routine re-references them to the
            lowest member for reporting.
    """
    if not ensemble:
        return

    # Re-reference energies to the lowest member and convert eV -> kcal/mol once.
    e_min = min(e for _, e, _ in ensemble)
    rows = [(atoms, (energy - e_min) / KCAL_TO_EV, weight) for atoms, energy, weight in ensemble]

    with (out_dir / "ensemble_final.xyz").open("w", encoding="utf-8") as fp:
        for atoms, rel_kcal, weight in rows:
            simple_write_xyz(
                fp, [atoms], comment=f"E_rel={rel_kcal:.3f} kcal/mol  pop={weight:.3f}"
            )

    with (out_dir / "ensemble.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = DictWriter(fp, ["index", "rel_energy_kcal", "weight"])
        writer.writeheader()
        for i, (_atoms, rel_kcal, weight) in enumerate(rows):
            writer.writerow({"index": i, "rel_energy_kcal": rel_kcal, "weight": weight})
