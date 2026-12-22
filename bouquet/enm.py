"""Elastic-network-model (ANM) soft modes projected into torsion space.

Data-*independent* kick directions for the low-mode conformer search. Data-derived
modes (PCA of low-energy positions, the gradient-covariance active subspace) can only
point toward basins the search has already sampled. The Anisotropic Network Model reads
the global bend/compaction motions off the molecular geometry + connectivity alone, so
its softest modes do not depend on what the search has sampled. In benchmarking it
lost to PCA, so it is off by default (``--lowmode-kick-dir enm``).

Pipeline: build the ANM Hessian at a Cartesian geometry, take its softest *non-trivial*
modes (the global collective motions, after the 6 rigid translation/rotation zero
modes), and project each into torsion space with the Wilson B-matrix ``dtheta/dx`` so it
can drive a dihedral kick.
"""

from __future__ import annotations

import numpy as np

from bouquet.geometry import dihedrals_and_jacobian


def anm_hessian(positions: np.ndarray, cutoff: float = 10.0, gamma: float = 1.0) -> np.ndarray:
    """Anisotropic Network Model Hessian (3N, 3N): a spring of constant ``gamma``
    between every atom pair within ``cutoff`` Angstrom.

    Vectorized over atom pairs. The off-diagonal super-block for pair (i, j) is
    ``-gamma (u u^T)`` with ``u`` the unit separation, and each diagonal super-block
    is minus the sum of its row's off-diagonal blocks (rigid-motion invariance)."""
    n = positions.shape[0]
    diff = positions[:, None, :] - positions[None, :, :]  # (n, n, 3)
    d2 = (diff * diff).sum(-1)  # (n, n)
    within = (d2 > 1e-6) & (d2 < cutoff * cutoff)
    inv_d2 = np.where(within, gamma / np.where(within, d2, 1.0), 0.0)  # (n, n)
    # off-diagonal super-blocks -gamma u u^T = -(gamma/d2) diff diff^T   -> (n, n, 3, 3)
    blocks = -inv_d2[:, :, None, None] * (diff[:, :, :, None] * diff[:, :, None, :])
    idx = np.arange(n)
    blocks[idx, idx] = -blocks.sum(axis=1)  # diagonal = -sum of row
    return blocks.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)


def enm_dihedral_modes(
    positions: np.ndarray, chains, k: int, cutoff: float = 10.0, n_skip: int = 6
) -> np.ndarray:
    """The ``k`` softest non-trivial ANM modes projected into torsion space.

    Returns a (d, k) array whose columns are dihedral-space directions (radians),
    each normalized. ``n_skip`` drops the 6 rigid translation/rotation zero modes.
    A column can be near-zero if a global Cartesian mode induces little dihedral
    motion (rare for the soft modes); such columns are dropped, so the result may
    have fewer than ``k`` columns."""
    H = anm_hessian(positions, cutoff)
    _vals, vecs = np.linalg.eigh(H)  # ascending eigenvalues
    # Negated: the modes' signs predate the shared Jacobian, and seeded kicks depend on them.
    B = -dihedrals_and_jacobian(positions, np.asarray(chains))[1]  # (d, 3N)
    cols = []
    for m in range(n_skip, min(n_skip + k, vecs.shape[1])):
        dtheta = B @ vecs[:, m]
        nrm = np.linalg.norm(dtheta)
        if nrm > 1e-9:
            cols.append(dtheta / nrm)
    return np.array(cols).T if cols else np.zeros((len(chains), 0))
