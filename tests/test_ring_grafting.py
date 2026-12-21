"""Tests for post-BO ring-exocyclic grafting (alternate ring puckers x BO-best torsions)."""

from __future__ import annotations

import pytest

import bouquet.solver as solver_mod
from bouquet.calc_rdkit import RDKitMMFFCalculator
from bouquet.clash import build_feasibility
from bouquet.config import DEFAULT_RING_GRAFTS, RunOptions
from bouquet.geometry import kabsch_rmsd
from bouquet.solver import (
    _evaluate_initial_guesses,
    _setup_initial_state,
    run_optimization,
)
from bouquet.solver_moves import build_ring_graft_candidates, make_graft_validator
from bouquet.structure import get_initial_candidates, get_initial_structure
from bouquet.topology import detect_dihedrals, flex_ring_heavy_indices

# Substituted cyclohexane (two stereocentres) + exocyclic amide chain: several ring
# puckers in the ETKDG pool and rotatable exocyclic torsions to graft.
FLEX_RING_SMILES = "O[C@@H]1CCCC[C@H]1CCC(=O)Nc1ccccc1"


def _flex_ring_setup(seed: int, smiles: str = FLEX_RING_SMILES, **kwargs):
    """(candidates, mol, dihedrals, calc) from a 64-conformer unified ETKDG pool."""
    kwargs.setdefault("max_confs", 16)
    kwargs.setdefault("pool_size", 64)
    cands, mol = get_initial_candidates(smiles, seed=seed, **kwargs)
    dihs = detect_dihedrals(mol, drop_h_c3=True)
    return cands, mol, dihs, RDKitMMFFCalculator(mol)


def test_ring_grafts_option_and_cli_flag():
    from bouquet.cli import build_parser

    assert RunOptions().ring_grafts == DEFAULT_RING_GRAFTS
    assert RunOptions(ring_grafts=0).ring_grafts == 0
    with pytest.raises(ValueError, match="ring_grafts"):
        RunOptions(ring_grafts=-1)

    parser = build_parser()
    assert parser.parse_args(["--smiles", "CCCC"]).ring_grafts == DEFAULT_RING_GRAFTS
    assert parser.parse_args(["--smiles", "CCCC", "--ring-grafts", "0"]).ring_grafts == 0
    assert parser.parse_args(["--smiles", "CCCC", "--ring-grafts", "4"]).ring_grafts == 4


def test_build_ring_graft_candidates_skips_acyclic_and_single_conformer():
    # Acyclic molecule -> no flexible rings -> empty list
    cands_ac, mol_ac, dihs_ac, calc_ac = _flex_ring_setup(
        1, smiles="CCCC(=O)Nc1ccccc1", max_confs=1, pool_size=24
    )
    st_ac = _setup_initial_state(cands_ac[0], dihs_ac, calc_ac, calc_ac, False, None)
    assert build_ring_graft_candidates(st_ac, mol_ac, dihs_ac, max_grafts=6) == []

    # Flexible ring with only 1 conformer on mol -> no alternate ring puckers -> empty
    atoms_1, mol_1 = get_initial_structure(FLEX_RING_SMILES, seed=1)
    dihs_1 = detect_dihedrals(mol_1, drop_h_c3=True)
    calc_1 = RDKitMMFFCalculator(mol_1)
    st_1 = _setup_initial_state(atoms_1, dihs_1, calc_1, calc_1, False, None)
    assert build_ring_graft_candidates(st_1, mol_1, dihs_1, max_grafts=6) == []


def test_build_ring_graft_candidates_produces_distinct_alternate_rings():
    cands, mol, dihs, calc = _flex_ring_setup(3)
    state = _setup_initial_state(cands[0], dihs, calc, calc, False, None)
    state.clash_feasibility = build_feasibility(state.start_atoms, mol, dihs)
    _evaluate_initial_guesses(state, dihs, calc, calc, False, 6, seed=3, initial_conformers=None)

    grafts = build_ring_graft_candidates(state, mol, dihs, max_grafts=4)
    assert 1 <= len(grafts) <= 4
    ring_idx = flex_ring_heavy_indices(mol)
    start_ring = state.start_atoms.get_positions()[ring_idx]
    for g in grafts:
        assert len(g) == len(state.start_atoms)
        # Graft geometry was built on a genuinely alternate ring scaffold
        assert kabsch_rmsd(g.get_positions()[ring_idx], start_ring) >= 0.05


def test_graft_validator_rejects_connectivity_and_stereo_changes():
    cands, mol, _dihs, _calc = _flex_ring_setup(3)
    start = cands[0]
    validate = make_graft_validator(mol, start)
    assert validate(start.copy()) is None

    # Pull a heavy atom far from the molecule -> its bonds break.
    broken = start.copy()
    pos = broken.get_positions()
    heavy = next(i for i, z in enumerate(broken.get_atomic_numbers()) if z == 8)
    pos[heavy] += 5.0
    broken.set_positions(pos)
    assert "connectivity" in validate(broken)

    # Mirror image: same bonds, both stereocentres inverted.
    mirrored = start.copy()
    pos = mirrored.get_positions()
    pos[:, 0] *= -1.0
    mirrored.set_positions(pos)
    assert "stereochemistry" in validate(mirrored)


def test_end_to_end_run_optimization_with_ring_grafts_is_monotonic():
    cands, mol, dihs, calc = _flex_ring_setup(2)

    final_off = run_optimization(
        cands[0].copy(),
        dihs,
        n_steps=4,
        calc=calc,
        relax_calc=calc,
        init_steps=3,
        out_dir=None,
        relax=True,
        seed=2,
        mol=mol,
        opts=RunOptions(ring_grafts=0, gc_every=0),
    )
    final_on = run_optimization(
        cands[0].copy(),
        dihs,
        n_steps=4,
        calc=calc,
        relax_calc=calc,
        init_steps=3,
        out_dir=None,
        relax=True,
        seed=2,
        mol=mol,
        opts=RunOptions(ring_grafts=4, gc_every=0),
    )
    e_off = calc.get_potential_energy(final_off)
    e_on = calc.get_potential_energy(final_on)
    assert e_on <= e_off + 1e-5


def test_ensemble_path_builds_grafts_only_when_enabled(monkeypatch):
    """End-to-end: grafts are built only with --ring-grafts on the ensemble path, and
    adding them never raises the ensemble minimum."""
    cands, mol, dihs, calc = _flex_ring_setup(2)

    built: list[int] = []
    real_build = solver_mod.build_ring_graft_candidates

    def counting_build(*args, **kwargs):
        grafts = real_build(*args, **kwargs)
        built.append(len(grafts))
        return grafts

    monkeypatch.setattr(solver_mod, "build_ring_graft_candidates", counting_build)

    def run(ring_grafts):
        _best, ensemble = run_optimization(
            cands[0].copy(),
            dihs,
            n_steps=4,
            calc=calc,
            relax_calc=calc,
            init_steps=3,
            out_dir=None,
            relax=True,
            seed=2,
            mol=mol,
            return_ensemble=True,
            opts=RunOptions(ring_grafts=ring_grafts, gc_every=0, ensemble_steps=0),
        )
        return ensemble

    ens_off = run(0)
    assert built == []

    ens_on = run(4)
    assert len(built) == 1 and built[0] >= 1
    assert ens_on[0][1] <= ens_off[0][1] + 1e-5


def test_ensemble_relaxation_routes_only_grafts_to_validator(monkeypatch):
    """Controlled routing: to_optimize is extras + grafts + BO candidates, and only the
    graft slice goes through graft_validator. A rejected graft is dropped; the extras
    and BO candidates survive untouched."""
    from types import SimpleNamespace

    from ase.build import molecule

    import bouquet.solver_ensemble as ens_mod

    def tagged(tag):
        a = molecule("H2O")
        a.info["tag"] = tag
        return a

    extras = [tagged("extra0")]
    grafts = [tagged("graft0"), tagged("graft1"), tagged("graft2")]
    bo = [tagged("bo0"), tagged("bo1")]
    energy = {
        t: 0.001 * i for i, t in enumerate(["extra0", "graft0", "graft1", "graft2", "bo0", "bo1"])
    }

    monkeypatch.setattr(
        ens_mod, "_select_ensemble_candidates", lambda *a, **k: [(None, b) for b in bo]
    )
    # Identity "relaxation" with a per-candidate energy; no dedup/window, so the
    # returned ensemble is exactly the set of candidates that survived.
    monkeypatch.setattr(
        "bouquet.evaluation.relax_structure",
        lambda a, *args, **kw: (energy[a.info["tag"]], a),
    )
    monkeypatch.setattr(
        ens_mod,
        "_dedup_window_weight",
        lambda opt: [(a, rel, 1.0) for a, rel in sorted(opt, key=lambda t: t[1])],
    )

    seen: list[str] = []

    def validator(relaxed):
        seen.append(relaxed.info["tag"])
        return "stereochemistry inverted" if relaxed.info["tag"] == "graft1" else None

    state = SimpleNamespace(start_energy=0.0, add_entry=None)
    ensemble = ens_mod.perform_ensemble_relaxation(
        state,
        [],
        calc=None,
        relax_calc=None,
        extra_candidates=extras,
        graft_candidates=grafts,
        graft_validator=validator,
    )

    assert seen == ["graft0", "graft1", "graft2"]
    assert [a.info["tag"] for a, _e, _w in ensemble] == ["extra0", "graft0", "graft2", "bo0", "bo1"]
