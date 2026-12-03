"""Molecule manifests and per-molecule budget estimates for sweeps."""

from __future__ import annotations

import csv
import sys
from pathlib import Path


def predict_bo_budget(smiles: str, drop_h_c3: bool = True) -> int | None:
    """Predict how many BO steps ``bouquet --auto`` will run for ``smiles``.

    Uses bouquet's own dihedral detection and tiered ``--auto`` budget so the
    estimate tracks the CLI. ``drop_h_c3`` mirrors the CLI's dihedral filtering: its
    default, True, matches the sweep runner, which always passes ``--relax``. Returns ``None`` if it can't be computed
    (bad SMILES, import failure) -- callers then decline to skip and just run it.
    Imported lazily so non-gradient sweeps never pay the rdkit/torch import.
    """
    try:
        from bouquet.config import Configuration
        from bouquet.structure import get_initial_structure
        from bouquet.topology import detect_dihedrals

        _, mol = get_initial_structure(smiles)
        d = len(detect_dihedrals(mol, drop_h_c3=drop_h_c3))
        cfg = Configuration(smiles=smiles, auto_steps=True)
        return cfg.compute_auto_steps(d, cfg.resolve_init_steps(d))
    except Exception:
        return None


def dihedral_count(smiles: str, drop_h_c3: bool = True) -> int | None:
    """Number of rotatable dihedrals bouquet detects for ``smiles`` (None if it
    can't be computed -- bad SMILES, import failure -- so callers can decline to
    skip and just run it).

    Uses bouquet's own ``detect_dihedrals`` with the CLI's ``--relax`` filtering
    (``drop_h_c3``, default True, as the sweep runner always relaxes), so the count
    matches what the CLI searches. Imported lazily so the analyze/traj paths never pay the
    rdkit import.
    """
    try:
        from rdkit import Chem

        from bouquet.topology import detect_dihedrals
    except ImportError:
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return len(detect_dihedrals(Chem.AddHs(mol), drop_h_c3=drop_h_c3))


def max_dihedral_skip(max_dihedrals: int | None):
    """Build a ``mol_skip_fn`` (for ``run_sweep``) dropping molecules with more
    than ``max_dihedrals`` rotatable dihedrals; returns None when the cap is None
    (skip nothing). A molecule whose count can't be determined is kept and run.

    ``run_sweep`` memoizes the predicate by molecule name, so the dihedral
    detection runs once per molecule regardless of seeds/configs.
    """
    if max_dihedrals is None:
        return None
    if max_dihedrals < 0:
        raise ValueError("max_dihedrals must be >= 0")

    def skip(smiles: str, name: str) -> bool:
        d = dihedral_count(smiles)
        return d is not None and d > max_dihedrals

    return skip


def load_molecules(input_path: Path, smiles_col: str, name_col: str) -> list[tuple[str, str]]:
    """Load (smiles, name) pairs from a CSV/TSV with or without a header."""
    with open(input_path, newline="") as f:
        sample = f.read()
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters="\t, ")
        rows = list(csv.reader(f, dialect))
    if not rows:
        sys.exit(f"Error: empty input file {input_path}")

    first = rows[0]
    # Require BOTH columns before treating row 0 as a header; otherwise the
    # header.index() calls below would ValueError on the missing one.
    has_header = smiles_col in first and name_col in first
    if has_header:
        header, data = first, rows[1:]
        si, ni = header.index(smiles_col), header.index(name_col)
    else:
        si, ni, data = 0, 1, rows
        print("No header detected; assuming column 0 = SMILES, column 1 = name.")

    return [(r[si], r[ni]) for r in data if len(r) > max(si, ni)]
