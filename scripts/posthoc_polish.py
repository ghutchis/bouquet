#!/usr/bin/env python
# Copyright (c) 2026 Geoffrey Hutchison
# SPDX-License-Identifier: MIT
"""Apply the rotamer polish AFTER THE FACT to finished bouquet runs.

The rotamer polish (solver._rotamer_polish / solver_ensemble._expand_ensemble_with_rotamers)
runs only after the search has ended and uses no random numbers, so

    finished run (older code) + this script  ==  re-run on the polish branch

for everything the analysis reads: the search, the certificate trail, and every
improvement frame are unchanged, and only the FINAL structure differs. This script
reuses the solver's own functions, so the two cannot drift apart. Spot-check the
equivalence on a few trials by re-running them with the new code.

Two modes:

``trails`` -- single-best runs (stop bench, high-d). Reads geometry trails
    ``<geom-dir>/<config>_<mol_id>_seed<k>.xyz``, polishes the ``kind=final`` frame and
    writes a copy of each trail with that frame REPLACED into ``--out-geom-dir``
    (which is what a re-run writes: one ``final`` frame, already polished). Point
    reference.py ``--geom-dir`` and stop_rules ``--geom-dir`` at the new directory.
    With ``--summary-glob``/``--out-summary-dir`` it also writes copies of the
    per-trial summary CSVs with ``e_e0_unconstrained`` updated. Original files are
    never modified. Log: ``<out-geom-dir>/posthoc_polish.csv``.

``ensemble`` -- ensemble_bench cells ``<workdir>/<mol>/<method>_<seed>/raw.xyz``
    (bouquet --ensemble members). Expands each ensemble with the rotor-flip minima,
    re-refines it with ensemble_bench.bench.refine_all (xtb CLI, matched
    charge/surface) and writes a NEW cell ``<method><suffix>_<seed>`` next to the
    original (default suffix ``pol``), so reanalyze.py / aggregate.py report it as a
    separate method (e.g. ``hybridpol``) for a direct before/after comparison.

Charge: every geometry is stamped with the molecule's formal charge and lowest
consistent spin before evaluation (xtb reads them off the Atoms; .xyz frames carry
none).

Usage (repo root):
    pixi run python scripts/posthoc_polish.py trails \\
        --geom-dir ms_stop_bench/geom --manifest smiles/combined-gfnff.csv \\
        --out-geom-dir ms_stop_bench/geom_polished \\
        --summary-glob 'ms_stop_bench/sb_*_s[0-9].csv' \\
        --out-summary-dir ms_stop_bench/polished --workers 8

    pixi run python scripts/posthoc_polish.py ensemble \\
        --workdir ms_ensemble --methods hybrid,levelset,passive,seeded --workers 8
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # pin BEFORE numpy/xtb load (worker-pool harness)

import argparse
import csv
import glob
import json
import logging
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
_KIND = re.compile(r"n_calls=(\d+) e_e0_eV=(\S+) kind=(\S+)")
KCAL = 23.060541945  # eV -> kcal/mol (same constant as reference.py / stop_rules.py)


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def load_smiles(manifests: list[Path]) -> dict[str, str]:
    """mol id -> SMILES from manifest CSVs with (mol_id|name, raw_smiles|smiles)."""
    out = {}
    for m in manifests:
        with open(m) as fh:
            for r in csv.DictReader(fh):
                mid = r.get("mol_id") or r.get("name")
                smi = r.get("raw_smiles") or r.get("smiles")
                if mid and smi:
                    out.setdefault(mid, smi)
    return out


def _setup(smiles: str, method: str, optimizer: str | None = None):
    """(molh, dihedrals, calc, relax_calc, stamp) for a molecule, matching the bouquet
    CLI: ``calc`` scores energies (--energy), ``relax_calc`` drives relaxations
    (--optimizer). They are the same object when the two methods match."""
    from rdkit import Chem

    from bouquet.calculator import CalculatorFactory
    from bouquet.structure import apply_charge_spin, default_multiplicity
    from bouquet.topology import detect_dihedrals

    mol = Chem.MolFromSmiles(smiles)
    molh = Chem.AddHs(mol)
    charge = Chem.GetFormalCharge(mol)
    # The CLI drops trivial H-only C3 tops when relaxing (the production setting).
    dihedrals = detect_dihedrals(molh, drop_h_c3=True)
    calc = CalculatorFactory.create(method=method, mol=molh, charge=charge)
    if optimizer is None or optimizer == method:
        relax_calc = calc
    else:
        relax_calc = CalculatorFactory.create(method=optimizer, mol=molh, charge=charge)

    def stamp(atoms):
        apply_charge_spin(atoms, charge, default_multiplicity(atoms, charge))
        return atoms

    return molh, dihedrals, calc, relax_calc, stamp


def _same_atoms(atoms, molh) -> bool:
    return [a.GetAtomicNum() for a in molh.GetAtoms()] == list(atoms.numbers)


def _energy(atoms, calc) -> float:
    a = atoms.copy()
    a.calc = calc
    return float(a.get_potential_energy())


# --------------------------------------------------------------------------- #
# trails mode
# --------------------------------------------------------------------------- #
def _parse_trail_name(path: str, mol_ids: set[str]):
    """(config, mol_id, seed) from '<config>_<mol_id>_seed<k>.xyz' (mol ids and
    configs may contain underscores, so match against the known mol ids)."""
    base = os.path.basename(path)
    m = re.match(r"(.+)_seed(\d+)\.xyz$", base)
    if not m:
        return None
    stem, seed = m.group(1), int(m.group(2))
    best = None
    for mid in mol_ids:
        if stem.endswith("_" + mid) and (best is None or len(mid) > len(best)):
            best = mid
    if best is None:
        return None
    return stem[: -len(best) - 1], best, seed


def _read_trail(path: str):
    """[(comment_line, Atoms)] in file order."""
    from ase.io import read

    comments = [ln.rstrip("\n") for ln in open(path) if "kind=" in ln]
    frames = read(path, index=":")
    return list(zip(comments, frames))


def polish_trail(task: dict) -> dict:
    logging.disable(logging.WARNING)
    sys.path.insert(0, str(ROOT))
    from bouquet import solver
    from bouquet.io import append_xyz_frame

    row = {k: task[k] for k in ("config", "mol_id", "seed")}
    row.update(status="", e_e0_before=None, e_e0_after=None, gain_kcal=None, t_s=None)
    t0 = time.time()
    try:
        frames = _read_trail(task["path"])
        if not frames:
            row["status"] = "empty"
            return row
        comment, final = frames[-1]
        m = _KIND.search(comment)
        if not m or m.group(3) != "final":
            row["status"] = "no_final_frame"  # still running / timed out
            return row
        n_calls, e_e0 = int(m.group(1)), float(m.group(2))
        molh, dihedrals, calc, relax_calc, stamp = _setup(
            task["smiles"], task["method"], task["optimizer"]
        )
        if not _same_atoms(final, molh):
            row["status"] = "atom_order_mismatch"
            return row
        final = stamp(final.copy())
        e_abs = _energy(final, calc)
        state = SimpleNamespace(start_energy=e_abs - e_e0, add_entry=None)
        new_atoms, new_e_e0 = solver._rotamer_polish(
            final, e_e0, state, dihedrals, calc, relax_calc
        )
        out = Path(task["out_dir"]) / os.path.basename(task["path"])
        tmp = out.with_suffix(".xyz.tmp")
        tmp.unlink(missing_ok=True)
        for c, a in frames[:-1]:
            append_xyz_frame(tmp, a, comment=c)
        append_xyz_frame(
            tmp, new_atoms, comment=f"n_calls={n_calls} e_e0_eV={new_e_e0:.6f} kind=final"
        )
        tmp.replace(out)  # atomic: a killed worker never leaves a half-written trail
        row.update(
            status="ok", e_e0_before=e_e0, e_e0_after=new_e_e0, gain_kcal=(e_e0 - new_e_e0) * KCAL
        )
    except Exception as exc:  # keep the batch alive
        row["status"] = f"error: {exc!r}"[:200]
    row["t_s"] = round(time.time() - t0, 1)
    return row


def run_trails(a) -> None:
    smiles = load_smiles(a.manifest)
    a.out_geom_dir.mkdir(parents=True, exist_ok=True)
    log_path = a.out_geom_dir / "posthoc_polish.csv"
    done = set()
    if log_path.exists():
        with open(log_path) as fh:
            done = {
                (r["config"], r["mol_id"], int(r["seed"]))
                for r in csv.DictReader(fh)
                if r["status"] == "ok"
            }
    want = set(a.mols.split(",")) if a.mols else None
    tasks = []
    for p in sorted(glob.glob(str(a.geom_dir / "*_seed*.xyz"))):
        parsed = _parse_trail_name(p, set(smiles))
        if parsed is None:
            continue
        config, mid, seed = parsed
        if (want and mid not in want) or (config, mid, seed) in done:
            continue
        tasks.append(
            dict(
                path=p,
                config=config,
                mol_id=mid,
                seed=seed,
                smiles=smiles[mid],
                method=a.method,
                optimizer=a.optimizer,
                out_dir=str(a.out_geom_dir),
            )
        )
    print(f"{len(tasks)} trail(s) to polish ({len(done)} already done)", flush=True)

    fields = ["config", "mol_id", "seed", "status", "e_e0_before", "e_e0_after", "gain_kcal", "t_s"]
    new = not log_path.exists()
    t0 = time.time()
    with open(log_path, "a", newline="") as fh, Pool(a.workers) as pool:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        for i, row in enumerate(pool.imap_unordered(polish_trail, tasks), 1):
            w.writerow(row)
            fh.flush()
            if i % 25 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)

    with open(log_path) as fh:
        rows = list(csv.DictReader(fh))
    ok = [r for r in rows if r["status"] == "ok"]
    gained = [r for r in ok if float(r["gain_kcal"]) > 1e-6]
    print(
        f"polished {len(ok)} trail(s); {len(gained)} improved "
        f"(max {max((float(r['gain_kcal']) for r in gained), default=0):.2f} kcal/mol); "
        f"other statuses: {sorted({r['status'] for r in rows} - {'ok'})}"
    )

    if a.summary_glob:
        _patch_summaries(a, ok)


def _summary_targets(a) -> list[tuple[str, Path]]:
    """(source CSV, destination) pairs for --summary-glob; exits if any destination
    resolves (symlinks included) to a source CSV, since sources are never modified."""
    sources = sorted(glob.glob(a.summary_glob))
    src_resolved = {Path(p).resolve() for p in sources}
    pairs = [(p, a.out_summary_dir / os.path.basename(p)) for p in sources]
    for p, dst in pairs:
        if dst.resolve() in src_resolved:
            sys.exit(
                f"error: summary output {dst} would overwrite source {p}; "
                f"choose a different --out-summary-dir"
            )
    return pairs


def _patch_summaries(a, ok_rows) -> None:
    """Copies of the per-trial summary CSVs with e_e0_unconstrained = polished value."""
    new_e = {(r["config"], r["mol_id"], int(r["seed"])): float(r["e_e0_after"]) for r in ok_rows}
    a.out_summary_dir.mkdir(parents=True, exist_ok=True)
    n_files = n_rows = 0
    for p, dst in _summary_targets(a):
        with open(p) as fh:
            reader = csv.DictReader(fh)
            fields, rows = reader.fieldnames, list(reader)
        if not rows or "e_e0_unconstrained" not in (fields or []):
            continue
        for r in rows:
            key = (r.get("config"), r.get("name"), int(r["seed"]))
            if key in new_e:
                r["e_e0_unconstrained"] = repr(new_e[key])
                n_rows += 1
        with open(dst, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        n_files += 1
    print(f"wrote {n_files} summary CSV(s) to {a.out_summary_dir} ({n_rows} row(s) updated)")


# --------------------------------------------------------------------------- #
# ensemble mode
# --------------------------------------------------------------------------- #
def polish_cell(task: dict) -> dict:
    logging.disable(logging.WARNING)
    sys.path.insert(0, str(ROOT))
    from ase.io import read, write

    # Import bouquet BEFORE bench: bench.py may put its own checkout on sys.path, and
    # the polish must come from THIS checkout's solver.
    from bouquet import solver

    sys.path.insert(0, task["bench_dir"])
    import bench

    src, dst = Path(task["src"]), Path(task["dst"])
    row = dict(
        mol=task["mol"],
        cell=src.name,
        status="",
        n_before=None,
        n_after=None,
        gain_kcal=None,
        t_s=None,
    )
    t0 = time.time()
    try:
        raw = read(src / "raw.xyz", index=":")
        raw = raw if isinstance(raw, list) else [raw]
        molh, dihedrals, calc, relax_calc, stamp = _setup(
            task["smiles"], task["method"], task["optimizer"]
        )
        if not raw or not _same_atoms(raw[0], molh):
            row["status"] = "empty" if not raw else "atom_order_mismatch"
            return row
        members = []
        for at in raw:
            at = stamp(at.copy())
            at.info = {}
            members.append((at, _energy(at, calc)))
        e_ref = min(e for _, e in members)
        ensemble = sorted(((at, e - e_ref, 0.0) for at, e in members), key=lambda t: t[1])
        state = SimpleNamespace(start_energy=e_ref, add_entry=None)
        expanded = solver._expand_ensemble_with_rotamers(
            ensemble, state, dihedrals, calc, relax_calc
        )
        new_raw = [at for at, _e, _w in expanded]
        dst.mkdir(parents=True, exist_ok=True)
        write(dst / "raw.xyz", new_raw)
        charge, mult = bench._auto_charge_mult(task["smiles"])
        refined = bench.refine_all(
            new_raw, 1, task["refine_workers"], charge, mult, task.get("surface", "gfn2")
        )
        bench._write_refined(dst / "refined.xyz", refined)
        meta = json.loads((src / "meta.json").read_text()) if (src / "meta.json").exists() else {}
        meta.update(
            method=dst.name.rsplit("_", 1)[0],
            n_raw=len(new_raw),
            n_refined=len(refined),
            posthoc_polish_of=src.name,
            t_polish_s=round(time.time() - t0, 1),
        )
        (dst / "meta.json").write_text(json.dumps(meta, indent=2))
        row.update(
            status="ok",
            n_before=len(ensemble),
            n_after=len(expanded),
            gain_kcal=(ensemble[0][1] - expanded[0][1]) * KCAL,
        )
    except Exception as exc:
        row["status"] = f"error: {exc!r}"[:200]
    row["t_s"] = round(time.time() - t0, 1)
    return row


def run_ensemble(a) -> None:
    smiles = load_smiles(a.manifest) if a.manifest else {}
    methods = a.methods.split(",")
    tasks = []
    for moldir in sorted(p for p in a.workdir.iterdir() if p.is_dir()):
        smi = smiles.get(moldir.name)
        sj = moldir / "summary.json"
        if smi is None and sj.exists():
            smi = json.loads(sj.read_text()).get("smiles")
        if smi is None:
            continue
        for method in methods:
            for src in sorted(moldir.glob(f"{method}_*")):
                seed = src.name.rsplit("_", 1)[1]
                if not seed.isdigit() or not (src / "raw.xyz").exists():
                    continue
                dst = moldir / f"{method}{a.suffix}_{seed}"
                if (dst / "refined.xyz").exists() and not a.force:
                    continue
                tasks.append(
                    dict(
                        mol=moldir.name,
                        src=str(src),
                        dst=str(dst),
                        smiles=smi,
                        method=a.method,
                        optimizer=a.optimizer,
                        surface=a.method,
                        refine_workers=a.refine_workers,
                        bench_dir=str(a.bench_dir.resolve()),
                    )
                )
    print(f"{len(tasks)} ensemble cell(s) to polish", flush=True)
    log_path = a.workdir / "posthoc_polish_ensemble.csv"
    fields = ["mol", "cell", "status", "n_before", "n_after", "gain_kcal", "t_s"]
    new = not log_path.exists()
    with open(log_path, "a", newline="") as fh, Pool(a.workers) as pool:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        for i, row in enumerate(pool.imap_unordered(polish_cell, tasks), 1):
            w.writerow(row)
            fh.flush()
            print(
                f"  {i}/{len(tasks)} {row['mol']}/{row['cell']}: {row['status']} "
                f"{row['n_before']}->{row['n_after']} gain {row['gain_kcal']}",
                flush=True,
            )
    print(
        f"log: {log_path}. Next: ensemble_bench/reanalyze.py + aggregate.py "
        f"(new method(s): {', '.join(m + a.suffix for m in methods)})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="mode", required=True)

    t = sub.add_parser("trails", help="polish final frames of single-best geometry trails")
    t.add_argument("--geom-dir", type=Path, required=True)
    t.add_argument("--manifest", type=Path, nargs="+", required=True)
    t.add_argument("--out-geom-dir", type=Path, required=True)
    t.add_argument(
        "--summary-glob",
        default=None,
        help="per-trial summary CSVs to copy with e_e0_unconstrained updated",
    )
    t.add_argument("--out-summary-dir", type=Path, default=None)
    t.add_argument("--mols", default=None, help="comma-separated mol_id subset")
    t.add_argument("--method", default="gfn2", help="energy surface (match the run's --energy)")
    t.add_argument(
        "--optimizer",
        default=None,
        help="relaxation surface (match the run's --optimizer; default --method)",
    )
    t.add_argument("--workers", type=int, default=8)

    e = sub.add_parser("ensemble", help="expand ensemble_bench bouquet cells")
    e.add_argument("--workdir", type=Path, required=True)
    e.add_argument("--methods", default="hybrid,levelset,passive,seeded")
    e.add_argument(
        "--manifest",
        type=Path,
        nargs="*",
        default=None,
        help="optional; SMILES otherwise read from <mol>/summary.json",
    )
    e.add_argument("--suffix", default="pol", help="new cell = <method><suffix>_<seed>")
    e.add_argument("--method", default="gfn2", help="energy surface (match the run's --energy)")
    e.add_argument(
        "--optimizer",
        default=None,
        help="relaxation surface (match the run's --optimizer; default --method)",
    )
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--refine-workers", type=int, default=1)
    e.add_argument("--force", action="store_true")
    e.add_argument(
        "--bench-dir",
        type=Path,
        default=ROOT / "ensemble_bench",
        help="directory holding ensemble_bench's bench.py (refine_all)",
    )

    a = ap.parse_args()
    if a.mode == "trails":
        if a.summary_glob and a.out_summary_dir is None:
            ap.error("--summary-glob needs --out-summary-dir")
        # Source trails are never modified: refuse an output dir that IS the source
        # (resolve() follows directory symlinks, so an alias is caught too).
        if a.out_geom_dir.resolve() == a.geom_dir.resolve():
            ap.error("--out-geom-dir resolves to --geom-dir; source trails would be overwritten")
        if a.summary_glob:
            _summary_targets(a)  # fail before the (long) polish, not after
        run_trails(a)
    else:
        if not (a.bench_dir / "bench.py").exists():
            ap.error(f"no bench.py in {a.bench_dir} (pass --bench-dir)")
        run_ensemble(a)


if __name__ == "__main__":
    main()
