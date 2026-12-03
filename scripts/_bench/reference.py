"""The reference global minima written by ``scripts/reference.py``.

A reference is either a directory of per-molecule ``<mol_id>.json`` records (with the
matching ``<mol_id>.xyz`` pool of minima, sorted by energy) or a single
``reference_summary.csv``. Energies in the records are relative eV (``E_star``,
``E_star_BO``, ``E_star_crest``, ...) next to the absolute start energy ``E_start_eV``.
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path

from _bench.units import EV_TO_KCAL


class ReferenceSet:
    """Reference records from one or more ``reference.py`` outputs.

    JSON directories keep only the records with ``ok`` set; a summary CSV keeps every
    row (it has no ``ok`` column), with missing values read as None. Records keep the
    order they were found in.
    """

    def __init__(self, records: list[dict], geometry_dirs: list[Path]):
        self.records = records
        self._geometry_dirs = geometry_dirs

    @classmethod
    def load(cls, *paths) -> ReferenceSet:
        records: list[dict] = []
        geometry_dirs: list[Path] = []
        for path in map(Path, paths):
            if path.is_dir():
                geometry_dirs.append(path)
                for f in glob.glob(str(path / "*.json")):
                    o = json.loads(Path(f).read_text())
                    if o.get("ok"):
                        o["_source"] = f
                        records.append(o)
            else:
                import pandas as pd

                for row in pd.read_csv(path).to_dict("records"):
                    records.append(
                        {
                            k: (None if isinstance(v, float) and math.isnan(v) else v)
                            for k, v in row.items()
                        }
                    )
        return cls(records, geometry_dirs)

    def e_star_kcal(self) -> dict[str, float]:
        """mol_id -> reference global minimum E* (relative, kcal/mol)."""
        return {
            r["mol_id"]: float(r["E_star"]) * EV_TO_KCAL
            for r in self.records
            if r.get("E_star") is not None
        }

    def e_star_abs_ev(self) -> dict[str, float]:
        """mol_id -> E* on the absolute scale (eV): ``E_star + E_start_eV``.

        The relative scale is anchored at each run's own start energy; comparing
        re-optimized geometries against E* needs the absolute minimum instead.
        """
        return {
            r["mol_id"]: float(r["E_star"]) + float(r["E_start_eV"])
            for r in self.records
            if r.get("E_star") is not None and r.get("E_start_eV") is not None
        }

    def crest_coverage(self) -> tuple[int, int]:
        """(# references whose E* is CREST-backed, # references with an E*)."""
        with_e = [r for r in self.records if r.get("E_star") is not None]
        return sum(r.get("E_star_crest") is not None for r in with_e), len(with_e)

    def min_geometry(self, mol_id: str):
        """The reference global-minimum geometry: frame 0 of ``<mol_id>.xyz`` (the pool
        is sorted by energy, so ``ase.io.read``'s default, the LAST frame, is the
        worst). None when no such file can be read."""
        from ase.io import read

        for d in self._geometry_dirs:
            f = d / f"{mol_id}.xyz"
            if f.exists():
                try:
                    return read(f, index="0")
                except Exception:
                    return None
        return None
