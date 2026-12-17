#!/usr/bin/env python3
"""Tests for the dihedral prior path (angle convention, topologies, pair order).

These cover the three things that can silently mis-apply a fitted prior without
raising anything: the degrees->radians convention, the atom maps that define each
bivariate topology, and the orientation of a matched dihedral pair.
"""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bouquet.priors import BivariateVonMisesMixture, DihedralPriorModule
from bouquet.torsion_types import (
    TOPOLOGY_DEFINITIONS,
    BivariateAssignment,
    BivariateSMARTS,
    BivariateTopology,
    DihedralPriorMatcher,
)

rdkit = pytest.importorskip("rdkit")
from rdkit import Chem  # noqa: E402


def _grid_peaks(values: torch.Tensor, grid: torch.Tensor) -> list:
    """Local maxima of a periodic 1D scan, in the units of ``grid``."""
    n = len(values)
    return [
        float(grid[i])
        for i in range(n)
        if values[i] > values[i - 1] and values[i] > values[(i + 1) % n]
    ]


# ---------------------------------------------------------------- convention


def test_univariate_peaks_at_declared_means():
    """A declared mean must be scored as a maximum at that same angle.

    ``_to_radians`` used to compute ``radians(x) - pi`` while the means went in
    unshifted, so sp3_sp3's 60/180/300 actually peaked at 240/0/120.
    """
    module = DihedralPriorModule(
        dim=1,
        univariate_assignments={0: "sp3_sp3"},
        bivariate_assignments={},
        univariate_priors={},
        bivariate_priors={},
        max_concentration=None,
    )
    grid = torch.arange(0.0, 360.0, 1.0)
    log_prob = module(grid.unsqueeze(-1))

    peaks = _grid_peaks(log_prob, grid)
    assert sorted(peaks) == pytest.approx([60.0, 180.0, 300.0], abs=1.0)


def test_to_radians_maps_zero_to_zero():
    """0 deg in is 0 rad out -- the input is the dihedral handed to set_dihedral."""
    module = DihedralPriorModule(
        dim=1,
        univariate_assignments={0: "sp3_sp3"},
        bivariate_assignments={},
        univariate_priors={},
        bivariate_priors={},
    )
    x = torch.tensor([0.0, 90.0, 180.0, 270.0])
    got = module._to_radians(x)
    expect = torch.tensor([0.0, math.pi / 2, -math.pi, -math.pi / 2])
    assert torch.allclose(got, expect, atol=1e-9)


def test_normalized_input_matches_degrees():
    """The [0, 1) branch must agree with the degrees branch on the same angles."""
    deg = DihedralPriorModule(
        dim=1,
        univariate_assignments={0: "sp3_sp3"},
        bivariate_assignments={},
        univariate_priors={},
        bivariate_priors={},
        input_in_degrees=True,
    )
    norm = DihedralPriorModule(
        dim=1,
        univariate_assignments={0: "sp3_sp3"},
        bivariate_assignments={},
        univariate_priors={},
        bivariate_priors={},
        input_in_degrees=False,
    )
    x = torch.arange(0.0, 360.0, 7.0)
    assert torch.allclose(deg._to_radians(x), norm._to_radians(x / 360.0), atol=1e-9)


def test_peak_modes_agree_with_forward():
    """Seeding and scoring must not disagree: every reported peak is a maximum."""
    module = DihedralPriorModule(
        dim=1,
        univariate_assignments={0: "sp3_sp3"},
        bivariate_assignments={},
        univariate_priors={},
        bivariate_priors={},
        max_concentration=None,
    )
    axes, _uniform = module.peak_modes()
    ((_dims, candidates),) = axes

    for (mu,), _w in candidates:
        here = module(torch.tensor([[mu]]))
        for offset in (-15.0, 15.0):
            nearby = module(torch.tensor([[(mu + offset) % 360.0]]))
            assert here > nearby


def test_bivariate_peaks_at_declared_means():
    """Same convention check for the 2D factor, including a correlated component."""
    priors = {
        "test2d": {
            "components": [
                {
                    "mu1_deg": 62.0,
                    "mu2_deg": -118.0,
                    "kappa1": 8.0,
                    "kappa2": 8.0,
                    "correlation": -3.0,
                }
            ],
            "weights": [1.0],
        }
    }
    module = DihedralPriorModule(
        dim=2,
        univariate_assignments={},
        bivariate_assignments={(0, 1): "test2d"},
        univariate_priors={},
        bivariate_priors=priors,
        max_concentration=None,
    )
    grid = torch.arange(0.0, 360.0, 2.0)
    g1, g2 = torch.meshgrid(grid, grid, indexing="ij")
    X = torch.stack([g1.reshape(-1), g2.reshape(-1)], dim=-1)
    best = int(torch.argmax(module(X)))

    assert float(X[best, 0]) == pytest.approx(62.0, abs=2.0)
    assert float(X[best, 1]) % 360.0 == pytest.approx(242.0, abs=2.0)  # -118 mod 360


# ---------------------------------------------------------------- topologies


@pytest.mark.parametrize(
    "topology,min_atoms,dih1,dih2",
    [
        (BivariateTopology.ADJACENT, 5, (0, 1, 2, 3), (1, 2, 3, 4)),
        (BivariateTopology.SKIP_ONE, 6, (0, 1, 2, 3), (2, 3, 4, 5)),
        (BivariateTopology.W_SHAPE, 6, (0, 1, 2, 3), (3, 2, 4, 5)),
        (BivariateTopology.Y_SHAPE, 6, (0, 1, 2, 3), (4, 3, 2, 5)),
    ],
)
def test_topology_atom_maps(topology, min_atoms, dih1, dih2):
    """Pin the atom maps: these mirror PAIRS in the torsion-library generator.

    A fitted prior is measured with those exact quartets, so a change here
    re-points every fitted mixture at a different pair of angles.
    """
    assert TOPOLOGY_DEFINITIONS[topology] == (min_atoms, dih1, dih2)


def test_y_shape_matches_branched_skeleton():
    """y_shape's two dihedrals sit on adjacent bonds off a branch point."""
    _min_atoms, dih1, dih2 = TOPOLOGY_DEFINITIONS[BivariateTopology.Y_SHAPE]
    # Shared central atom, distinct central bonds -- this is what separates
    # y_shape from adjacent (a linear 5-atom chain).
    assert set(dih1[1:3]) & set(dih2[1:3]) == {2}
    assert set(dih1[1:3]) != set(dih2[1:3])


# ---------------------------------------------------------------- pair order


def _matcher(topology: BivariateTopology, smarts: str) -> DihedralPriorMatcher:
    return DihedralPriorMatcher(
        univariate_smarts=[],
        bivariate_smarts=[BivariateSMARTS(smarts=smarts, prior_type="p", topology=topology)],
    )


def test_pair_order_follows_topology_not_dihedral_index():
    """The key is (dim_of_dih1, dim_of_dih2) -- not sorted.

    ``forward`` feeds ``X[..., d1]`` as phi1, so sorting the key applies the
    transposed mixture whenever the topology's second dihedral happens to come
    first in the caller's dihedral list.
    """
    mol = Chem.AddHs(Chem.MolFromSmiles("CCCCC"))
    smarts = "[C:1][C:2][C:3][C:4][C:5]"
    matcher = _matcher(BivariateTopology.ADJACENT, smarts)

    match = mol.GetSubstructMatches(Chem.MolFromSmarts(smarts))[0]
    dih1 = tuple(match[i] for i in (0, 1, 2, 3))
    dih2 = tuple(match[i] for i in (1, 2, 3, 4))

    # Present the dihedrals in the *reverse* of the topology's order.
    dihedrals = [dih2, dih1]
    result = matcher.match_bivariate(mol, dihedrals)

    assert set(result) == {(1, 0)}, "orientation must survive the dihedral ordering"
    assert result[(1, 0)].prior_type == "p"


def test_pair_claimed_once_per_orientation():
    """One physical pair must not be recorded twice under two orientations."""
    mol = Chem.AddHs(Chem.MolFromSmiles("CCCCC"))
    smarts = "[C:1][C:2][C:3][C:4][C:5]"
    matcher = _matcher(BivariateTopology.ADJACENT, smarts)

    match = mol.GetSubstructMatches(Chem.MolFromSmarts(smarts))[0]
    dihedrals = [
        tuple(match[i] for i in (0, 1, 2, 3)),
        tuple(match[i] for i in (1, 2, 3, 4)),
    ]
    result = matcher.match_bivariate(mol, dihedrals)

    assert len(result) == 1
    assert set(result) in ({(0, 1)}, {(1, 0)})


def test_overlapping_pairs_stay_disjoint():
    """A dihedral shared by two matched pairs must join only one of them; a
    non-overlapping pair is kept unchanged."""
    mol = Chem.AddHs(Chem.MolFromSmiles("CCCCCCC"))
    smarts = "[C:1][C:2][C:3][C:4][C:5]"
    matcher = _matcher(BivariateTopology.ADJACENT, smarts)
    chain = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6]
    # Backbone dihedrals 0..3 along the heptane chain: (0,1), (1,2), (2,3) overlap.
    dihedrals = [tuple(chain[k : k + 4]) for k in range(4)]
    result = matcher.match_bivariate(mol, dihedrals)

    dims = [d for pair in result for d in pair]
    assert len(dims) == len(set(dims)), f"overlapping pairs kept: {set(result)}"
    assert len(result) == 2  # (0,1) and (2,3): both disjoint pairs survive


def test_transposed_assignment_changes_the_density():
    """Guards the reason order matters: an asymmetric mixture is not symmetric."""
    priors = {
        "asym": {
            "components": [
                {
                    "mu1_deg": 60.0,
                    "mu2_deg": 180.0,
                    "kappa1": 20.0,
                    "kappa2": 2.0,
                    "correlation": 1.5,
                }
            ],
            "weights": [1.0],
        }
    }
    kwargs = dict(
        dim=2,
        univariate_assignments={},
        univariate_priors={},
        bivariate_priors=priors,
        max_concentration=None,
    )
    forward = DihedralPriorModule(bivariate_assignments={(0, 1): "asym"}, **kwargs)
    transposed = DihedralPriorModule(bivariate_assignments={(1, 0): "asym"}, **kwargs)

    X = torch.tensor([[60.0, 180.0]])
    assert not torch.allclose(forward(X), transposed(X))


# ---------------------------------------------------------------- kappa cap


def test_max_concentration_clamps_bivariate_kappa():
    """A near-delta histogram fit becomes a finite-width basin for the optimizer."""
    mixture = BivariateVonMisesMixture(
        components=[{"mu1_deg": 0.0, "mu2_deg": 0.0, "kappa1": 9000.0, "kappa2": 3.0}],
        weights=[1.0],
        max_concentration=50.0,
    )
    assert float(mixture.kappa1[0]) == pytest.approx(50.0)
    assert float(mixture.kappa2[0]) == pytest.approx(3.0)


def test_max_concentration_clamps_bivariate_correlation():
    """A large |correlation| is a near-delta ridge along phi - psi; cap it too."""
    mixture = BivariateVonMisesMixture(
        components=[
            {"mu1_deg": 0.0, "mu2_deg": 0.0, "kappa1": 1.0, "kappa2": 1.0, "correlation": 15000.0},
            {"mu1_deg": 0.0, "mu2_deg": 0.0, "kappa1": 1.0, "kappa2": 1.0, "correlation": -9000.0},
        ],
        weights=[0.5, 0.5],
        max_concentration=500.0,
    )
    assert mixture.correlation.tolist() == pytest.approx([500.0, -500.0])


# ---------------------------------------------------------------- weight underflow

# A flat background plus one sharp peak, each holding half the mass. In the
# unnormalised form w_k = pi_k / Z_k, and Z for kappa1 = kappa2 = 500 is ~e^995,
# so the peak's linear weight is ~e^-995 relative to the background: 0.0 in
# float64. This is what the bivariate fitter wrote before log_weights existed.
_SHARP = [
    {"mu1_deg": 0.0, "mu2_deg": 0.0, "kappa1": 0.0, "kappa2": 0.0, "correlation": 0.0},
    {"mu1_deg": 60.0, "mu2_deg": 300.0, "kappa1": 500.0, "kappa2": 500.0, "correlation": 0.0},
]


def _sharp_log_weights():
    from bouquet.priors import _log_cosine_normalizer

    log_z = _log_cosine_normalizer(
        torch.tensor([0.0, 500.0], dtype=torch.float64),
        torch.tensor([0.0, 500.0], dtype=torch.float64),
        torch.tensor([0.0, 0.0], dtype=torch.float64),
    )
    return [math.log(0.5) - float(z) for z in log_z]


def test_log_weights_survive_float64_underflow():
    log_w = _sharp_log_weights()
    linear = [math.exp(v - max(log_w)) for v in log_w]
    assert linear[1] == 0.0  # the failure mode: linear weights lose the peak

    mixture = BivariateVonMisesMixture(components=_SHARP, log_weights=log_w)
    peak = torch.tensor([math.radians(60.0)], dtype=torch.float64)
    peak2 = torch.tensor([math.radians(300.0)], dtype=torch.float64)
    off = torch.tensor([math.radians(180.0)], dtype=torch.float64)
    # Half the mass in a ~2.6 degree peak: its density is far above the flat part.
    assert float(mixture.log_prob(peak, peak2) - mixture.log_prob(off, off)) > 5.0


def test_mixture_proportions_are_not_unnormalised_weights():
    """Peak seeding must rank by mass share, not by pi_k / Z_k."""
    mixture = BivariateVonMisesMixture(components=_SHARP, log_weights=_sharp_log_weights())
    assert mixture.mixture_proportions().tolist() == pytest.approx([0.5, 0.5], abs=1e-9)


def test_mixture_proportions_include_the_correlation_normalizer():
    """A correlation-only component's mass is checked against the closed form.

    The integral of exp(lam cos(d1 - d2)) over the torus is (2 pi)^2 I0(lam), which
    is independent of the grid sum; a normaliser that dropped the correlation term
    would give this component (2 pi)^2 and a share far from one half.
    """
    lam = 5.0
    log_z_flat = 2.0 * math.log(2.0 * math.pi)
    log_z_corr = log_z_flat + math.log(
        float(torch.special.i0(torch.tensor(lam, dtype=torch.float64)))
    )
    components = [
        {"mu1_deg": 0.0, "mu2_deg": 0.0, "kappa1": 0.0, "kappa2": 0.0, "correlation": 0.0},
        {"mu1_deg": 40.0, "mu2_deg": 100.0, "kappa1": 0.0, "kappa2": 0.0, "correlation": lam},
    ]
    mixture = BivariateVonMisesMixture(
        components=components,
        log_weights=[math.log(0.5) - log_z_flat, math.log(0.5) - log_z_corr],
    )
    assert mixture.mixture_proportions().tolist() == pytest.approx([0.5, 0.5], abs=1e-6)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_log_weights_reject_nan_and_positive_infinity(bad):
    with pytest.raises(ValueError, match="log_weights"):
        BivariateVonMisesMixture(components=_SHARP, log_weights=[0.0, bad])


def test_log_weights_allow_negative_infinity_for_zero_mass():
    mixture = BivariateVonMisesMixture(components=_SHARP, log_weights=[0.0, float("-inf")])
    assert mixture.mixture_proportions().tolist() == pytest.approx([1.0, 0.0])


def test_correlation_only_component_keeps_its_joint_seed():
    """No marginal peak, but a preferred phi - psi: still a joint axis, not uniform."""
    priors = {
        "ridge": {
            "components": [
                {"mu1_deg": 30.0, "mu2_deg": 90.0, "kappa1": 0.0, "kappa2": 0.0, "correlation": 4.0}
            ],
            "weights": [1.0],
        }
    }
    module = DihedralPriorModule(
        dim=2,
        univariate_assignments={},
        bivariate_assignments={(0, 1): "ridge"},
        univariate_priors={},
        bivariate_priors=priors,
        max_concentration=None,
    )
    axes, uniform = module.peak_modes()
    assert uniform == []
    ((dims, candidates),) = axes
    assert dims == (0, 1)
    assert candidates[0][0] == pytest.approx((30.0, 90.0))


def test_generic_type_entries_resolve_to_the_builtin(tmp_path):
    """A fitted file may defer to a built-in generic; that must not become uniform."""
    import json

    from bouquet.priors import BUILTIN_UNIVARIATE_PRIORS, load_univariate_priors_from_json

    path = tmp_path / "priors.json"
    path.write_text(
        json.dumps(
            {
                "52": {"smarts": "[*:1]~[PX3:2]!@[NX3:3]~[*:4]", "generic_type": "sp3_sp3"},
                "7": {
                    "smarts": "[*:1]~[CX3:2]!@[cX3:3]~[*:4]",
                    "means_deg": [0.0, 180.0],
                    "concentrations": [9.0, 9.0],
                    "weights": [0.5, 0.5],
                },
                "9": {"smarts": "[*:1]~[SX2:2]!@[SX2:3]~[*:4]", "means_deg": []},
            }
        )
    )
    loaded = load_univariate_priors_from_json(path)
    builtin = BUILTIN_UNIVARIATE_PRIORS["sp3_sp3"]
    for field in ("means_deg", "concentrations", "weights"):
        assert loaded["priors"][52][field] == builtin[field]
    assert loaded["priors"][7]["means_deg"] == [0.0, 180.0]
    assert loaded["priors"][9]["means_deg"] == []  # explicit uniform stays uniform
    assert {p.prior_type for p in loaded["smarts"]} == {52, 7, 9}
    assert next(p for p in loaded["smarts"] if p.prior_type == 52).smarts == (
        "[*:1]~[PX3:2]!@[NX3:3]~[*:4]"
    )


# ---------------------------------------------------------------- terminal offset


def _embedded(smiles: str, seed: int = 3):
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(mol)
    return mol


def test_offset_is_invariant_under_rotation():
    """The offset between two terminal choices is fixed by rigid local geometry.

    This is what makes the correction exact rather than an approximation: the
    four atoms of a quartet are joined by direct bonds, so no rotatable bond
    lies between them and no torsion can change their relative arrangement.
    """
    from rdkit.Chem import rdMolTransforms as rmt

    from bouquet.topology import detect_dihedrals

    mol = _embedded("CC(c1ccccc1)c1ccccc1")
    conf = mol.GetConformer()
    smarts = "[a:1][c:2]!@[C&X4&H1:3]([a:4][a:5])[#1:6]"  # y1665
    match = mol.GetSubstructMatches(Chem.MolFromSmarts(smarts))[0]
    q_hist = tuple(match[i] for i in (0, 1, 2, 3))

    dihedrals = [tuple(d.chain) for d in detect_dihedrals(mol)]
    q_bq = next(d for d in dihedrals if set(d[1:3]) == set(q_hist[1:3]))

    offsets = []
    for angle in range(0, 360, 20):
        rmt.SetDihedralDeg(conf, *q_bq, float(angle))
        raw = rmt.GetDihedralDeg(conf, *q_bq) - rmt.GetDihedralDeg(conf, *q_hist)
        offsets.append((raw + 180.0) % 360.0 - 180.0)  # wrap, as the code does
    spread = max(offsets) - min(offsets)
    assert spread < 1e-6, f"offset drifted by {spread} deg under rotation"


def test_hydrogen_terminal_pattern_still_matches():
    """A prior whose SMARTS ends on H must still find a pair.

    bouquet's rotor list is heavy-atom only, so requiring an exact quartet made
    this whole class of fitted priors unable to fire.
    """
    from bouquet.topology import detect_dihedrals

    mol = _embedded("CC(c1ccccc1)c1ccccc1")
    smarts = "[a:1][c:2]!@[C&X4&H1:3]([a:4][a:5])[#1:6]"  # y1665
    matcher = _matcher(BivariateTopology.Y_SHAPE, smarts)

    dihedrals = [tuple(d.chain) for d in detect_dihedrals(mol)]
    result = matcher.match_bivariate(mol, dihedrals)

    assert result, "a hydrogen-terminated quartet must still match its rotor"
    assignment = next(iter(result.values()))
    assert isinstance(assignment, BivariateAssignment)
    assert assignment.offset1_deg != 0.0 or assignment.offset2_deg != 0.0


def test_offset_puts_the_mode_where_the_prior_expects_it():
    """Scoring must peak at the fitted mean expressed in bouquet's own frame."""
    from rdkit.Chem import rdMolTransforms as rmt

    from bouquet.topology import detect_dihedrals

    mol = _embedded("CC(c1ccccc1)c1ccccc1")
    conf = mol.GetConformer()
    smarts = "[a:1][c:2]!@[C&X4&H1:3]([a:4][a:5])[#1:6]"
    matcher = _matcher(BivariateTopology.Y_SHAPE, smarts)
    dihedrals = [tuple(d.chain) for d in detect_dihedrals(mol)]
    assignments = matcher.match_bivariate(mol, dihedrals)
    (d1, d2), assignment = next(iter(assignments.items()))

    priors = {
        "p": {
            "components": [
                {
                    "mu1_deg": 75.0,
                    "mu2_deg": 200.0,
                    "kappa1": 30.0,
                    "kappa2": 30.0,
                    "correlation": 0.0,
                }
            ],
            "weights": [1.0],
        }
    }
    module = DihedralPriorModule(
        dim=len(dihedrals),
        univariate_assignments={},
        bivariate_assignments=assignments,
        univariate_priors={},
        bivariate_priors=priors,
        fallback_type="uniform",
        max_concentration=None,
    )

    # Drive the molecule to the geometry the prior calls its mode, then read the
    # search coordinates off that geometry.
    match = mol.GetSubstructMatches(Chem.MolFromSmarts(smarts))[0]
    _m, i1, i2 = TOPOLOGY_DEFINITIONS[BivariateTopology.Y_SHAPE]
    q1 = tuple(match[i] for i in i1)
    q2 = tuple(match[i] for i in i2)
    rmt.SetDihedralDeg(conf, *q1, 75.0)
    rmt.SetDihedralDeg(conf, *q2, 200.0)

    X = torch.zeros(1, len(dihedrals), dtype=torch.float64)
    for k, q in enumerate(dihedrals):
        X[0, k] = rmt.GetDihedralDeg(conf, *q) % 360.0

    at_mode = module(X)
    for delta in (-40.0, 40.0):
        off = X.clone()
        off[0, d1] = (off[0, d1] + delta) % 360.0
        assert at_mode > module(off), f"prior did not peak at its mode ({delta=})"

    # And the offsets are what carried it there.
    assert abs(assignment.offset1_deg) > 1.0


def test_bivariate_offset_works_in_normalized_pibo_mode():
    """Offsets are stored in degrees and must shift properly when input_in_degrees=False."""
    priors = {
        "p": {
            "components": [
                {
                    "mu1_deg": 60.0,
                    "mu2_deg": 180.0,
                    "kappa1": 15.0,
                    "kappa2": 15.0,
                    "correlation": 0.0,
                }
            ],
            "weights": [1.0],
        }
    }
    ba = BivariateAssignment(prior_type="p", offset1_deg=120.0, offset2_deg=-30.0)
    deg = DihedralPriorModule(
        dim=2,
        univariate_assignments={},
        bivariate_assignments={(0, 1): ba},
        univariate_priors={},
        bivariate_priors=priors,
        input_in_degrees=True,
        max_concentration=None,
    )
    norm = DihedralPriorModule(
        dim=2,
        univariate_assignments={},
        bivariate_assignments={(0, 1): ba},
        univariate_priors={},
        bivariate_priors=priors,
        input_in_degrees=False,
        max_concentration=None,
    )
    # Peak should be at (60 + 120, 180 - 30) = (180, 150) degrees.
    x_deg = torch.tensor([[[180.0, 150.0]], [[60.0, 180.0]]], dtype=torch.float64)
    lp_deg = deg(x_deg)
    lp_norm = norm(x_deg / 360.0)
    assert torch.allclose(lp_deg, lp_norm, atol=1e-9)
    assert lp_norm[0] > lp_norm[1]
