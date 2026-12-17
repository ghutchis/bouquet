"""Tests for the two-stage --core-first expanding conformer search."""

from __future__ import annotations

import csv
import json
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase.io import read
from rdkit import Chem

from bouquet.calc_rdkit import RDKitMMFFCalculator
from bouquet.cli import build_parser, config_from_args
from bouquet.config import (
    DEFAULT_CORE_FIRST,
    DEFAULT_CORE_FRACTION,
    DEFAULT_CORE_MIN_HEAVY,
    DEFAULT_CORE_SEEDS,
    RunOptions,
    auto_total_budget,
)
from bouquet.priors import create_prior_module
from bouquet.solver import (
    OptimizationState,
    _harvest_distinct_atoms,
    _StageContinuation,
    run_optimization,
)
from bouquet.structure import get_initial_structure, get_initial_structure_from_file
from bouquet.topology import (
    detect_dihedrals,
    dihedral_angles,
    dihedral_heavy_split,
    extra_perceived_bonds,
    geometry_bond_set,
    partition_core_dihedrals,
)
from bouquet.torsion_types import assign_categories

# Conjugated thiophene-vinyl-thiophene + 4 butyl side chains (d=15: 3 core + 12 external).
_ALKYLATED_OLIGOMER = "s1c(c(c(c1/C=C/c1scc(c1CCCC)CCCC)CCCC)CCCC)C(=C(C#N)C#N)C#N"
# 4-mer Huc quinoline oligoamide foldamer (d=16: 9 core + 7 methoxy/end external).
_HUC4 = (
    "NC(=O)c(nc1c2)cc(OC)c1ccc2"
    "NC(=O)c(nc1c2)cc(OC)c1ccc2"
    "NC(=O)c(nc1c2)cc(OC)c1ccc2"
    "NC(=O)c(nc1c2)cc(OC)c1ccc2N"
)


def test_partition_core_dihedrals_oligomers_and_small_mol():
    mol = Chem.AddHs(Chem.MolFromSmiles(_ALKYLATED_OLIGOMER))
    dihs = detect_dihedrals(mol, drop_h_c3=True)
    core_idx, ext_idx = partition_core_dihedrals(mol, dihs)
    assert len(dihs) == 15
    assert len(core_idx) == 3
    assert len(ext_idx) == 12
    assert sorted(core_idx + ext_idx) == list(range(len(dihs)))
    assert core_idx == sorted(core_idx) and ext_idx == sorted(ext_idx)
    assert all(dihedral_heavy_split(mol, dihs[i]) >= DEFAULT_CORE_MIN_HEAVY for i in core_idx)
    assert all(dihedral_heavy_split(mol, dihs[i]) < DEFAULT_CORE_MIN_HEAVY for i in ext_idx)

    mol_huc = Chem.AddHs(Chem.MolFromSmiles(_HUC4))
    dihs_huc = detect_dihedrals(mol_huc, drop_h_c3=True)
    core_huc, ext_huc = partition_core_dihedrals(mol_huc, dihs_huc)
    assert (len(core_huc), len(ext_huc)) == (9, 7)

    # Small molecule: no bond has >= 7 heavy atoms on both sides -> empty core
    mol_small = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    dihs_small = detect_dihedrals(mol_small, drop_h_c3=True)
    core_s, ext_s = partition_core_dihedrals(mol_small, dihs_small)
    assert core_s == [] and ext_s == [0]


def test_run_options_core_first_validation_and_budget_scaling():
    opts = RunOptions()
    assert opts.core_first is DEFAULT_CORE_FIRST
    assert opts.core_min_heavy == DEFAULT_CORE_MIN_HEAVY
    assert opts.core_fraction == DEFAULT_CORE_FRACTION
    assert opts.core_seeds == DEFAULT_CORE_SEEDS

    with pytest.raises(ValueError, match="core_min_heavy"):
        RunOptions(core_min_heavy=0)
    with pytest.raises(ValueError, match="core_fraction"):
        RunOptions(core_fraction=0.0)
    with pytest.raises(ValueError, match="core_fraction"):
        RunOptions(core_fraction=1.0)
    with pytest.raises(ValueError, match="core_seeds"):
        RunOptions(core_seeds=0)

    # Large core: bounded by core_fraction * n_steps
    assert opts.resolve_core_stage1_steps(n_steps=200, n_core=21, init_count=12) == 100
    # Small core on large total budget: capped by auto_total_budget(n_core) - init_count
    expected_small = auto_total_budget(3) - 8
    assert opts.resolve_core_stage1_steps(n_steps=500, n_core=3, init_count=8) == expected_small
    # Always leaves >= 1 BO step for Stage 2; skips when n_steps < 2 or n_core < 1
    assert opts.resolve_core_stage1_steps(n_steps=2, n_core=10, init_count=0) == 1
    assert opts.resolve_core_stage1_steps(n_steps=1, n_core=10, init_count=0) == 0
    assert opts.resolve_core_stage1_steps(n_steps=50, n_core=0, init_count=0) == 0


def test_cli_core_first_flags():
    parser = build_parser()
    cfg_default = config_from_args(parser, parser.parse_args(["--smiles", "CCCC", "--seed", "1"]))
    assert cfg_default.run.core_first is False

    cfg = config_from_args(
        parser,
        parser.parse_args(
            [
                "--smiles",
                "CCCC",
                "--seed",
                "1",
                "--core-first",
                "--core-min-heavy",
                "5",
                "--core-fraction",
                "0.4",
                "--core-seeds",
                "3",
            ]
        ),
    )
    assert cfg.run.core_first is True
    assert cfg.run.core_min_heavy == 5
    assert cfg.run.core_fraction == pytest.approx(0.4)
    assert cfg.run.core_seeds == 3


def test_prior_module_subset_remaps_and_evaluates():
    mol = Chem.AddHs(Chem.MolFromSmiles(_ALKYLATED_OLIGOMER))
    dihs = detect_dihedrals(mol, drop_h_c3=True)
    core_idx, _ = partition_core_dihedrals(mol, dihs)
    pm = create_prior_module(mol=mol, dihedrals=[d.chain for d in dihs])
    sub = pm.subset(core_idx)
    assert sub.dim == len(core_idx)
    x = torch.full((2, 1, sub.dim), 0.5, dtype=torch.float64)
    out = sub(x)
    assert out.shape == (2, 1)
    assert torch.isfinite(out).all()


def test_core_first_with_ensemble(tmp_path):
    atoms, mol = get_initial_structure(_ALKYLATED_OLIGOMER, seed=2)
    dihs = detect_dihedrals(mol, drop_h_c3=True)
    calc = RDKitMMFFCalculator(mol)
    best_atoms, ensemble = run_optimization(
        atoms,
        dihs,
        n_steps=6,
        calc=calc,
        relax_calc=calc,
        init_steps=3,
        out_dir=tmp_path,
        relax=True,
        seed=2,
        return_ensemble=True,
        mol=mol,
        opts=RunOptions(
            core_first=True,
            rotamer_polish=False,
            ring_grafts=0,
            ensemble_steps=0,
            acq_num_restarts=4,
            acq_raw_samples=4,
        ),
    )
    assert len(best_atoms) == len(atoms)
    assert len(ensemble) >= 1
    res = json.loads((tmp_path / "result.json").read_text())
    assert "core_first" in res
    assert res["ensemble_size"] == len(ensemble)


@pytest.mark.parametrize("kernel_arm", ["product", "hierarchical"])
def test_core_first_end_to_end_with_gradients_priors_and_result_json(tmp_path, kernel_arm):
    atoms, mol = get_initial_structure(_ALKYLATED_OLIGOMER, seed=1)
    dihs = detect_dihedrals(mol, drop_h_c3=True)
    calc = RDKitMMFFCalculator(mol)
    cats = assign_categories(mol, [d.chain for d in dihs])
    prior_module = create_prior_module(mol=mol, dihedrals=[d.chain for d in dihs])

    # Include planned initial dihedrals to verify core-slicing & deduplication
    rng = np.random.default_rng(7)
    init_dihs = rng.uniform(0.0, 360.0, size=(4, len(dihs)))

    final_atoms = run_optimization(
        atoms,
        dihs,
        n_steps=8,
        calc=calc,
        relax_calc=calc,
        init_steps=4,
        out_dir=tmp_path,
        relax=True,
        seed=1,
        initial_dihedrals=init_dihs,
        prior_module=prior_module,
        category_assignments=cats,
        mol=mol,
        opts=RunOptions(
            core_first=True,
            use_gradients=True,
            kernel_arm=kernel_arm,
            rotamer_polish=False,
            ring_grafts=0,
            acq_num_restarts=4,
            acq_raw_samples=4,
            cert_log_path=tmp_path / "cert.csv",
            geom_log_path=tmp_path / "trail.xyz",
        ),
    )
    assert len(final_atoms) == len(atoms)
    res = json.loads((tmp_path / "result.json").read_text())
    assert "core_first" in res
    cf = res["core_first"]
    assert (cf["n_core"], cf["n_external"]) == (3, 12)
    assert cf["stage1_steps"] == 4
    assert cf["stage1_calls"] >= 2
    assert 1 <= cf["stage1_seeds"] <= DEFAULT_CORE_SEEDS
    assert res["n_dihedrals"] == 15
    assert res["n_calls"] > cf["stage1_calls"]
    assert res["final_energy_eV"] == pytest.approx(res["start_energy_eV"] + res["e_e0_final_eV"])

    # E0 stays the relaxed INPUT's energy across both stages (not Stage 1's best),
    # and relaxed.xyz is that input, written once by Stage 1.
    assert res["start_energy_eV"] == pytest.approx(cf["stage1_start_energy_eV"])
    assert (tmp_path / "relaxed.xyz").exists()
    # The certificate CSV and geometry trail cover the whole run: Stage 1's rows
    # and frames first, then Stage 2's, on one run-wide n_calls axis.
    with (tmp_path / "cert.csv").open() as fp:
        cert_calls = [int(row["n_calls"]) for row in csv.DictReader(fp)]
    assert cert_calls == sorted(cert_calls)
    assert min(cert_calls) <= cf["stage1_calls"] < max(cert_calls) == res["n_calls"]
    trail_calls = [
        int(line.split("n_calls=")[1].split()[0])
        for line in (tmp_path / "trail.xyz").read_text().splitlines()
        if "n_calls=" in line
    ]
    assert min(trail_calls) <= cf["stage1_calls"] < max(trail_calls)

    # The structure log covers both stages with ALL dihedrals in every row (Stage 1
    # logs its free peripheral rotors as measured), on the run's one E0, and each
    # row's logged angles replay onto its own logged geometry.
    with (tmp_path / "structures.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) >= res["n_calls"]
    periods = np.array([d.period_deg for d in dihs])
    for row in rows:
        logged = np.array(json.loads(row["coords"]))
        assert logged.shape == (len(dihs),)
        assert float(row["ediff"]) == pytest.approx(float(row["energy"]) - res["start_energy_eV"])
        measured = dihedral_angles(read(StringIO(row["xyz"]), format="xyz"), dihs)
        diff = np.abs(logged - measured) % periods
        assert np.all(np.minimum(diff, periods - diff) < 1.0)


def test_core_first_stage2_stays_in_budget_and_category_move_needs_core_cats(tmp_path):
    # Tiny budget: Stage 1 takes 2 of 4 BO steps, leaving 2 for Stage 2, so at
    # most one extra fold may be evaluated before Stage 2's single BO step.
    atoms, mol = get_initial_structure(_ALKYLATED_OLIGOMER, seed=3)
    dihs = detect_dihedrals(mol, drop_h_c3=True)
    calc = RDKitMMFFCalculator(mol)
    _, ext_idx = partition_core_dihedrals(mol, dihs)
    run_optimization(
        atoms,
        dihs,
        n_steps=4,
        calc=calc,
        relax_calc=calc,
        init_steps=4,
        out_dir=tmp_path,
        relax=True,
        seed=3,
        # Categories only on peripheral rotors: Stage 1 has none to tie, so an
        # explicit category_prob must not make it fail.
        category_assignments={i: 1 for i in ext_idx},
        mol=mol,
        opts=RunOptions(
            core_first=True,
            core_seeds=4,
            category_prob=0.5,
            clash_constraint=False,
            rotamer_polish=False,
            ring_grafts=0,
            acq_num_restarts=4,
            acq_raw_samples=4,
        ),
    )
    res = json.loads((tmp_path / "result.json").read_text())
    cf = res["core_first"]
    rem_steps = 4 - cf["stage1_steps"]
    # Stage 2 = its start evaluation + initial folds/guesses + BO steps = 1 + rem.
    assert res["n_calls"] == cf["stage1_calls"] + 1 + rem_steps


def test_stage_continuation_admits_only_valid_downhill_relaxations():
    atoms, _ = get_initial_structure("CCCC", seed=1)
    cont = _StageContinuation(
        e0=-1.0, calls=5, start_energy=-2.0, reference_bonds=geometry_bond_set(atoms)
    )
    assert cont.admits(atoms, -2.1)
    assert cont.admits(atoms, -2.0)
    assert not cont.admits(atoms, -1.9)  # uphill
    assert not cont.admits(atoms, 1000.0)  # failed relaxation
    clashed = atoms.copy()
    clashed.positions[3] = clashed.positions[0] + [0.9, 0.0, 0.0]
    assert not cont.admits(clashed, -3.0)  # connectivity changed


def test_harvest_distinct_atoms_dedups_on_searched_torsions():
    # Four observations over two (period-360) torsions in two wells: {0, 1} near
    # (0, 0) and {2, 3} near (120, 0). Only the torsions decide whether two
    # observations are the same fold; Cartesian positions are never compared.
    atoms, _ = get_initial_structure("CCCC", seed=1)
    dihs = [SimpleNamespace(period_deg=360.0), SimpleNamespace(period_deg=360.0)]
    coords = [[0.0, 0.0], [5.0, 5.0], [120.0, 0.0], [121.0, 2.0]]
    energies = [0.0, -0.1, -0.05, -0.2]
    state = OptimizationState(
        start_atoms=atoms,
        start_coords=np.zeros(2),
        start_energy=0.0,
        initial_coords=torch.tensor(coords, dtype=torch.float64),
        initial_energies=torch.tensor(energies, dtype=torch.float64),
        device=torch.device("cpu"),
    )
    for k in range(4):
        tagged = atoms.copy()
        tagged.info["k"] = k
        state.observed_atoms.append(tagged)

    seeds = _harvest_distinct_atoms(state, dihs, max_k=4)
    # Lowest energy per well, best first: 3 (-0.2, well B) then 1 (-0.1, well A).
    assert [a.info["k"] for a in seeds] == [3, 1]
    assert [a.info["k"] for a in _harvest_distinct_atoms(state, dihs, max_k=1)] == [3]


def test_core_first_fallback_when_no_split_or_no_mol(tmp_path):
    # Butane has no bond with >= 7 heavy atoms on both sides -> clean fallback
    atoms, mol = get_initial_structure("CCCC", seed=1)
    dihs = detect_dihedrals(mol, drop_h_c3=True)
    calc = RDKitMMFFCalculator(mol)
    out_small = tmp_path / "small"
    out_small.mkdir()
    run_optimization(
        atoms,
        dihs,
        n_steps=4,
        calc=calc,
        relax_calc=calc,
        init_steps=2,
        out_dir=out_small,
        relax=True,
        seed=1,
        mol=mol,
        opts=RunOptions(core_first=True, rotamer_polish=False, ring_grafts=0),
    )
    res_small = json.loads((out_small / "result.json").read_text())
    assert "core_first" not in res_small

    # mol=None -> clean fallback
    out_nomol = tmp_path / "nomol"
    out_nomol.mkdir()
    run_optimization(
        atoms,
        dihs,
        n_steps=4,
        calc=calc,
        relax_calc=calc,
        init_steps=2,
        out_dir=out_nomol,
        relax=True,
        seed=1,
        mol=None,
        opts=RunOptions(core_first=True, rotamer_polish=False, ring_grafts=0),
    )
    res_nomol = json.loads((out_nomol / "result.json").read_text())
    assert "core_first" not in res_nomol


def test_xyz_bond_perception_failure_names_the_overlap(tmp_path):
    # An .xyz input's bonds come from its coordinates, so an overlap cannot be
    # flagged against the bond table; when perception fails, the error says why.
    atoms, _ = get_initial_structure("CCCC", seed=1)
    pos = atoms.get_positions()
    pos[3] = pos[0] + [0.9, 0.0, 0.0]
    xyz = tmp_path / "clashed.xyz"
    xyz.write_text(
        f"{len(atoms)}\n\n"
        + "".join(
            f"{s} {x:.6f} {y:.6f} {z:.6f}\n"
            for s, (x, y, z) in zip(atoms.get_chemical_symbols(), pos, strict=True)
        )
    )
    with pytest.raises(ValueError, match=r"Shortest contact: C0-C3 at 0\.90 A"):
        get_initial_structure_from_file(str(xyz))


def test_extra_perceived_bonds_and_pipeline_warning(tmp_path, caplog, monkeypatch):
    import logging

    from rdkit.Geometry import Point3D

    from bouquet.calculator import CalculatorFactory
    from bouquet.config import Configuration
    from bouquet.pipeline import prepare

    # Clean butane geometry has zero extra perceived bonds and emits no warning.
    atoms, mol = get_initial_structure("CCCC", seed=1)
    assert extra_perceived_bonds(atoms, mol) == []

    clean_sdf = tmp_path / "clean.sdf"
    w = Chem.SDWriter(str(clean_sdf))
    w.write(mol)
    w.close()

    with caplog.at_level(logging.WARNING, logger="bouquet.pipeline"):
        prepare(
            Configuration(
                input_file=clean_sdf,
                energy_method="mmff",
                optimizer_method="mmff",
                num_steps=2,
                init_steps=2,
                init_method="random",
                seed=1,
            )
        )
    assert not any("non-bonded contact" in rec.message for rec in caplog.records)

    # Push terminal C0 and C3 on top of each other (0.9 A) -> extra perceived bond.
    clashed = Chem.Mol(mol)
    conf = clashed.GetConformer()
    p0 = conf.GetAtomPosition(0)
    conf.SetAtomPosition(3, Point3D(p0.x + 0.9, p0.y, p0.z))
    clashed_atoms = atoms.copy()
    clashed_atoms.positions[3] = [p0.x + 0.9, p0.y, p0.z]

    extra = extra_perceived_bonds(clashed_atoms, clashed)
    assert any(i == 0 and j == 3 and d == pytest.approx(0.9, abs=1e-4) for i, j, d in extra)

    clashed_sdf = tmp_path / "clashed.sdf"
    w = Chem.SDWriter(str(clashed_sdf))
    w.write(clashed)
    w.close()

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="bouquet.pipeline"):
        prepare(
            Configuration(
                input_file=clashed_sdf,
                energy_method="mmff",
                optimizer_method="mmff",
                num_steps=2,
                init_steps=2,
                init_method="random",
                seed=1,
            )
        )
    msgs = [rec.message for rec in caplog.records if "non-bonded contact" in rec.message]
    assert len(msgs) == 1
    assert "MMFF94" in msgs[0]
    assert "GFN-FF" not in msgs[0]

    # When gfnff is selected, the warning explicitly calls out GFN-FF topology locking.
    mmff_calc = RDKitMMFFCalculator(clashed)
    monkeypatch.setattr(
        CalculatorFactory, "from_config", classmethod(lambda cls, *a, **k: mmff_calc)
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="bouquet.pipeline"):
        prepare(
            Configuration(
                input_file=clashed_sdf,
                energy_method="gfnff",
                optimizer_method="gfnff",
                num_steps=2,
                init_steps=2,
                init_method="random",
                seed=1,
            )
        )
    msgs_gfn = [rec.message for rec in caplog.records if "non-bonded contact" in rec.message]
    assert len(msgs_gfn) == 1
    assert "GFN-FF" in msgs_gfn[0]


def test_evaluate_energy_releases_dihedral_constraints():
    """Evaluated geometries are stored and reused (Stage 2 seeds, ring-graft scaffolds,
    the final release), so evaluate_energy must not hand back its FixInternals pins."""
    from bouquet.assess import evaluate_energy, is_failed

    atoms, mol = get_initial_structure("CCCCCC", seed=1)
    dihs = detect_dihedrals(mol, drop_h_c3=True)
    calc = RDKitMMFFCalculator(mol)
    energy, relaxed = evaluate_energy([180.0] * len(dihs), atoms, dihs, calc, calc, relax=True)
    assert not is_failed(energy)
    assert not relaxed.constraints
