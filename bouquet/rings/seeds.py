"""Read/write the ring-seed JSON contract (``ring_seeds/1.0``).

Serializes a :class:`bouquet.rings.harvest.HarvestResult` into the seed file bouquet
consumes, and reads it back into ASE structures. The one invariant that matters: ``coords``
are in the molecule's input-atom order (RDKit ``AddHs`` order), because bouquet indexes its
torsions off exactly that ordering. Note that ``run_optimization(initial_conformers=...)``
uses only each seed's TORSIONS (applied to the one start geometry), so ring pucker does
not enter the BO; to search from a ring state, make it the start structure (``--file``).
See RING_MTD_BENCH section 9.17.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA_VERSION = "ring_seeds/1.0"
_EV_PER_HARTREE = 27.211386245988


def _jsonable(x):
    """Coerce numpy scalars/arrays in a diagnostics dict to plain JSON types."""
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def seeds_to_dict(mol, systems, result, config, wall_seconds: float | None = None) -> dict:
    """Build the ``ring_seeds/1.0`` dictionary from a run's molecule, systems, and result."""
    from rdkit import Chem

    # Atom identities come straight off the seed geometries -- those Atoms ARE the serialized
    # coords, so their order matches `coords` by construction and cannot drift. Stored
    # explicitly so readback needn't re-derive the order from the SMILES (which would couple
    # correctness to RDKit's AddHs order being reproducible across versions/machines). With no
    # seeds there are no coords to align to, so atom order is moot -- read a count off `mol`.
    if result.seeds:
        atomic_numbers = [int(z) for z in result.seeds[0].atoms.get_atomic_numbers()]
    else:
        atomic_numbers = [a.GetAtomicNum() for a in Chem.AddHs(mol).GetAtoms()]
    # Distinct states per system among the kept seeds. (Not max(id) + 1: state ids
    # are assigned at clustering, and the energy window applied afterwards can drop
    # states, leaving gaps.)
    states: dict = {s.id: set() for s in systems}
    for seed in result.seeds:
        for sid, st in seed.ring_state.items():
            states[sid].add(int(st))
    n_states = {sid: len(found) for sid, found in states.items()}

    return {
        "schema_version": SCHEMA_VERSION,
        "molecule": {
            "smiles": Chem.MolToSmiles(mol),
            "inchikey": Chem.MolToInchiKey(mol),
            "charge": Chem.GetFormalCharge(mol),
            "n_atoms": len(atomic_numbers),
            "atomic_numbers": atomic_numbers,
        },
        "method": {
            "engine": config.engine,
            "temperature_K": config.temperature_K,
            "t_run_ps": config.t_run_ps,
            "n_walkers": result.diagnostics.get("n_walkers", config.n_walkers),
            "k_hill_kcal": result.diagnostics.get("k_hill_final", config.k_hill_kcal),
            "wall_seconds": wall_seconds,
        },
        "ring_systems": [
            {
                "id": s.id,
                "ring_idx": s.ring_idx.tolist(),
                "dedup_idx": s.dedup_idx.tolist(),
                "spiro_partners": list(s.spiro_partners),
                "n_states_found": n_states[s.id],
            }
            for s in systems
        ],
        "seeds": [
            {
                "seed_id": i,
                "ring_state": {str(k): int(v) for k, v in seed.ring_state.items()},
                "energy_hartree": seed.energy_eV / _EV_PER_HARTREE,
                "rel_energy_kcal": seed.rel_energy_kcal,
                "boltzmann_weight_298K": seed.weight,
                "cluster_size": seed.cluster_size,
                "coords": seed.atoms.get_positions().tolist(),
            }
            for i, seed in enumerate(result.seeds)
        ],
        "diagnostics": _jsonable(result.diagnostics),
    }


def write_seeds(path, mol, systems, result, config, wall_seconds: float | None = None) -> None:
    """Write the ring-seed JSON for a run to ``path``."""
    d = seeds_to_dict(mol, systems, result, config, wall_seconds=wall_seconds)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=2))


@dataclass
class RingSeeds:
    """Parsed ring-seed file. ``conformers()`` returns the seeds as ASE structures."""

    data: dict

    @property
    def smiles(self) -> str:
        return self.data["molecule"]["smiles"]

    @property
    def seeds(self) -> list[dict]:
        return self.data["seeds"]

    def ring_states(self) -> list[dict[int, int]]:
        """Per-seed ``{ring_system_id: state_id}`` (JSON string keys cast back to int)."""
        return [{int(k): v for k, v in s["ring_state"].items()} for s in self.seeds]

    @property
    def ring_idx(self) -> list[int]:
        """Union of every ring system's atom indices (the geometric selection rules' subset)."""
        return sorted({i for s in self.data["ring_systems"] for i in s["ring_idx"]})

    def conformers(self):
        """ALL seed geometries as ASE ``Atoms`` in input-atom order, energy-ranked.

        Atom identities come from the stored ``atomic_numbers``, which match the coordinate
        order exactly (both are written from the same seed geometry).

        This deliberately returns the whole set: the file is the complete record, so any
        selection rule stays scorable against it offline (`scripts/ring_seed_selection.py`).
        Callers that must respect a BO budget want :meth:`select`.
        """
        from ase import Atoms

        numbers = self.data["molecule"]["atomic_numbers"]
        return [
            Atoms(numbers=numbers, positions=np.array(s["coords"], dtype=float)) for s in self.seeds
        ]

    def select(self, k: int, rule: str = "energy"):
        """The ``k`` seed geometries to actually start a BO from, in selection order.

        Bouquet runs one BO per seed handed to it, and the metadynamics returns the product
        of per-ring-system states -- up to ~100 seeds -- so the set has to be cut.

        The default is plain energy rank, and that is an empirical result, not an oversight.
        On the 166-molecule Stage-1 population the hit-carrying seed is the LOWEST-energy one
        far more often than not (median energy rank 0; 77 of 81 hits inside a k=8 energy
        prefix), so the geometry-aware rules displace good seeds and lose ground: `hybrid`
        keeps 74/81 and `geometry` 73/81 where `energy` keeps 77/81. The opposite conclusion
        from the Stage-0 hard core (RING_MTD_BENCH §9.10) did not generalize -- that subset
        was selected for the very pathology that puts hits at deep energy ranks. See §9.12
        and :func:`bouquet.rings.select.select_seeds`.
        """
        from bouquet.rings.select import select_seeds

        all_confs = self.conformers()
        idx = select_seeds(self.seeds, k, rule, self.ring_idx)
        return [all_confs[i] for i in idx]


def read_seeds(path) -> RingSeeds:
    """Load a ring-seed JSON; warns on a schema-version mismatch but still parses."""
    import logging

    data = json.loads(Path(path).read_text())
    got = data.get("schema_version")
    if got != SCHEMA_VERSION:
        logging.getLogger(__name__).warning(
            "ring-seed schema %s != expected %s", got, SCHEMA_VERSION
        )
    return RingSeeds(data)
