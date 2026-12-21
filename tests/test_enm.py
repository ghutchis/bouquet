"""Tests for bouquet.enm (elastic-network soft modes projected into torsion space)."""

import numpy as np

from bouquet.enm import anm_hessian, enm_dihedral_modes


def test_anm_hessian_symmetric_with_rigid_zero_modes():
    rng = np.random.default_rng(1)
    pos = rng.normal(scale=2.0, size=(12, 3))
    H = anm_hessian(pos, cutoff=6.0)
    assert np.allclose(H, H.T)
    # ANM springs are rigid-motion invariant -> >= 6 (near-)zero eigenvalues.
    vals = np.linalg.eigvalsh(H)
    assert int(np.sum(np.abs(vals) < 1e-6)) >= 6


def test_enm_dihedral_modes_shape_and_normalized():
    rng = np.random.default_rng(2)
    pos = rng.normal(scale=2.0, size=(8, 3))
    chains = [(0, 1, 2, 3), (2, 3, 4, 5), (4, 5, 6, 7)]
    V = enm_dihedral_modes(pos, chains, k=2, cutoff=6.0)
    assert V.shape[0] == len(chains)
    assert V.shape[1] <= 2
    for j in range(V.shape[1]):
        assert abs(np.linalg.norm(V[:, j]) - 1.0) < 1e-9


def test_enm_dihedral_modes_finite_for_degenerate_dihedrals():
    pos = np.random.default_rng(2).normal(scale=2.0, size=(8, 3))
    pos[2] = pos[1]  # coincident central-bond atoms in the first chain
    pos[5:8] = pos[4] + np.outer([1, 2, 3], [1.0, 0.0, 0.0])  # collinear second chain
    V = enm_dihedral_modes(pos, [(0, 1, 2, 3), (4, 5, 6, 7), (0, 3, 4, 5)], k=2, cutoff=6.0)
    assert np.isfinite(V).all()
