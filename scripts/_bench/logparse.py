"""Parse a bouquet run's outputs: ``result.json`` (preferred) and the runtime log."""

from __future__ import annotations

import json
import re
from pathlib import Path


def parse_log_output(log_text: str) -> dict:
    """
    Parse the log output to extract optimization metrics.

    Expected log lines:
        - Best energy found on step X
        - Found low energy on step X
        - Found first good energy on step X
        - Performed final relaxation with dihedral constraints. E: X. E-E0: X
        - Performed final relaxation without dihedral constraints. E: X. E-E0: X
        - Final re-rank: ... E: X. E-E0: X  (optional)
        - Post-BO ring grafting: found lower-energy ... E: X. E-E0: X  (optional)
        - Rotamer polish: ... E: X. E-E0: X  (optional)

    ``e_e0_unconstrained`` is the final structure's E-E0: the last of these records.
    """
    results = {
        "best_step": None,
        "low_step": None,
        "good_step": None,
        "e_e0_constrained": None,
        "e_e0_unconstrained": None,
        "num_dihedrals": None,
        "completed": False,
    }

    # Parse number of dihedral angles
    match = re.search(r"Detected (\d+) dihedral angles", log_text)
    if match:
        results["num_dihedrals"] = int(match.group(1))

    # Parse best energy step
    match = re.search(r"Best energy found on step (\d+)", log_text)
    if match:
        results["best_step"] = int(match.group(1))
        results["completed"] = True  # the legacy success marker

    # Parse low energy step
    match = re.search(r"Found low energy on step (\d+)", log_text)
    if match:
        results["low_step"] = int(match.group(1))

    # Parse first good energy step
    match = re.search(r"Found first good energy on step (\d+)", log_text)
    if match:
        results["good_step"] = int(match.group(1))

    # Parse E-E0 with dihedral constraints
    match = re.search(r"with dihedral constraints\. E: [^\s]+\. E-E0: ([-\d.eE]+)", log_text)
    if match:
        results["e_e0_constrained"] = float(match.group(1))

    # Final E-E0: the unconstrained final relaxation, superseded by any later
    # post-BO step that reports a new final structure -- the final re-rank summary, a
    # lower-energy ring graft, or the rotamer polish summary, all logged after it. All
    # use the same reference (the run's start energy), so the LAST such record is the
    # returned structure's.
    final_records = re.findall(
        r"(?:without dihedral constraints\.|Final re-rank: [^\n]*?|Post-BO ring grafting: "
        r"found lower-energy[^\n]*?|Rotamer polish: [^\n]*?) E: [^\s]+\. E-E0: ([-\d.eE]+)",
        log_text,
    )
    if final_records:
        results["e_e0_unconstrained"] = float(final_records[-1])

    return results


def read_run_result(log_text: str) -> dict | None:
    """Load the run's ``result.json``, located via the CLI's final "Done" log line.

    Returns None for runs that predate result.json, or that did not finish.
    Relative output directories resolve against the current directory, which is
    where the subprocess ran.
    """
    match = re.search(r"Done\. Files are stored in (.+)$", log_text, re.MULTILINE)
    if not match:
        return None
    path = Path(match.group(1).strip()) / "result.json"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as fp:
        return json.load(fp)


def parse_run_output(log_text: str) -> dict:
    """Run metrics in :func:`parse_log_output`'s format, preferring ``result.json``.

    ``result.json`` is exact and independent of log wording; the log scrape is the
    fallback for runs that predate it.
    """
    run = read_run_result(log_text)
    if run is None:
        return parse_log_output(log_text)
    return {
        "num_dihedrals": run["n_dihedrals"],
        "best_step": run["best_step"],
        "low_step": run["low_step"],
        "good_step": run["good_step"],
        "e_e0_constrained": run["e_e0_constrained_eV"],
        "e_e0_unconstrained": run["e_e0_final_eV"],
        "completed": True,
    }


# Per-evaluation log lines emitted by the solver, in evaluation order. "energy in
# step" is a Bayesian-optimization step; the others are initial guesses. The
# post-search "Performed final relaxation ..." lines are deliberately NOT matched,
# so broken final-relaxation geometries never enter the trajectory.
# "Evaluated energy in step i/n" is a BO step; every other "Evaluated <label> i/n"
# line is an initial guess, whatever its label ("planned initial guess", "random
# initial guess", "provided conformer", or older labels such as "prior-peak guess").
_EVAL_RE = re.compile(
    r"Evaluated (energy in step|[^\d\n]+?)"
    r"\s+\d+\s*/\s*\d+\.\s+Energy-E0:\s+(-?\d+\.\d+)"
)


def parse_trajectory(log_text: str) -> list[tuple[str, float]]:
    """Return per-evaluation ``(phase, e_e0)`` in evaluation order (search only).

    ``phase`` is ``"bo"`` for Bayesian-optimization steps and ``"init"`` for
    initial guesses (random/peaks/conformer).
    """
    traj: list[tuple[str, float]] = []
    for m in _EVAL_RE.finditer(log_text):
        phase = "bo" if m.group(1) == "energy in step" else "init"
        traj.append((phase, float(m.group(2))))
    return traj
