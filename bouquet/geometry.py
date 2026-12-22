"""Torch-free helpers for comparing and selecting molecular geometries.

Kabsch and iRMSD structure distances, greedy distinct-subset selection, periodic
torsion distances and Boltzmann populations. Kept free of torch/botorch so the
ring-MTD tools and worker processes can use them without the BO stack.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from ase.build import minimize_rotation_and_translation

from bouquet.config import KB_EV_PER_K

if TYPE_CHECKING:
    from ase import Atoms


def kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    """Proper-rotation Kabsch RMSD (Angstrom) between two ``(N, 3)`` coordinate sets.

    Both sets are centered internally; atom order must correspond.
    """
    pc = p - p.mean(axis=0)
    qc = q - q.mean(axis=0)
    h = pc.T @ qc
    u, _, vt = np.linalg.svd(h)
    d = np.linalg.det(vt.T @ u.T)
    s = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    r = vt.T @ s @ u.T
    diff = pc @ r.T - qc
    return float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))


def greedy_distinct(
    points,
    threshold: float,
    distance,
    *,
    max_keep: int | None = None,
    exclude=(),
) -> list[int]:
    """Indices of a greedy distinct subset of ``points``, taken in the given order.

    Each point is kept when ``distance(point, other) >= threshold`` for every point
    already kept and every point in ``exclude``; selection stops once ``max_keep``
    points are kept. Pass ``points`` pre-sorted by preference (e.g. energy).
    """
    kept: list[int] = []
    kept_points: list = list(exclude)
    for i, point in enumerate(points):
        if max_keep is not None and len(kept) >= max_keep:
            break
        if all(distance(point, other) >= threshold for other in kept_points):
            kept.append(i)
            kept_points.append(point)
    return kept


def farthest_point_select(
    points,
    k: int,
    distance,
    *,
    picked,
    tiebreak=None,
) -> list[int]:
    """Extend the indices ``picked`` to ``k`` indices of ``points`` by farthest-point
    sampling.

    Each step adds the unpicked point farthest (by ``distance(point, other)``) from
    its nearest picked point. Ties go to ``tiebreak(index)`` when given (larger
    wins), then to the lower index.
    """
    n = len(points)
    picked = list(picked)
    chosen = set(picked)
    dist = [min(distance(points[i], points[p]) for p in picked) for i in range(n)]
    while len(picked) < min(k, n):
        i = max(
            (j for j in range(n) if j not in chosen),
            key=(lambda j: (dist[j], tiebreak(j))) if tiebreak else dist.__getitem__,
        )
        picked.append(i)
        chosen.add(i)
        for j in range(n):
            dist[j] = min(dist[j], distance(points[j], points[i]))
    return picked


def periodic_torsion_rms_deg(
    a: np.ndarray, b: np.ndarray, periods_deg: np.ndarray
) -> float | np.ndarray:
    """Symmetry-reduced wrapped RMS torsion distance in degrees.

    Reduces over the last axis and broadcasts over the rest, so it returns a float
    for two torsion vectors and an array for batched (e.g. pairwise) inputs.
    """
    diff = np.abs(np.asarray(a) - np.asarray(b)) % periods_deg
    diff = np.minimum(diff, periods_deg - diff)
    rms = np.sqrt(np.mean(diff**2, axis=-1))
    return float(rms) if rms.ndim == 0 else rms


def wrap_to_pi(x: np.ndarray, period_rad: np.ndarray | float = 2.0 * np.pi) -> np.ndarray:
    """Wrap radians to [-period/2, period/2) (default [-π, π))."""
    half = 0.5 * period_rad
    return (x + half) % period_rad - half


def row_dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise dot product of two (K, 3) arrays."""
    return np.einsum("ij,ij->i", a, b)


def dihedrals_and_jacobian(
    positions: np.ndarray, chains: np.ndarray, want_jacobian: bool = True
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact (Blondel-Karplus) dihedral values and their Cartesian derivatives.

    ``chains`` is (K, 4) atom indices into ``positions`` (N, 3). Returns the values in
    radians (K,), in ASE's ``Atoms.get_dihedral`` sign convention, and the Jacobian
    (K, 3N) in radians per unit of ``positions`` (None unless ``want_jacobian``).
    """
    b1 = positions[chains[:, 1]] - positions[chains[:, 0]]
    b2 = positions[chains[:, 2]] - positions[chains[:, 1]]
    b3 = positions[chains[:, 3]] - positions[chains[:, 2]]
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    b2_len = np.maximum(np.linalg.norm(b2, axis=1, keepdims=True), 1e-12)
    m1 = np.cross(n1, b2 / b2_len)
    # Negated to match ASE's sign convention.
    values = -np.arctan2(row_dot(m1, n2), row_dot(n1, n2))
    if not want_jacobian:
        return values, None

    n1_sq = np.maximum(row_dot(n1, n1), 1e-20)[:, None]
    n2_sq = np.maximum(row_dot(n2, n2), 1e-20)[:, None]
    b2_sq = b2_len * b2_len
    gi = -(b2_len / n1_sq) * n1
    gl = (b2_len / n2_sq) * n2
    c1 = row_dot(b1, b2)[:, None] / b2_sq
    c3 = row_dot(b3, b2)[:, None] / b2_sq
    gk = c1 * gi - (1.0 + c3) * gl
    gj = -(1.0 + c1) * gi + c3 * gl

    k = len(chains)
    jac = np.zeros((k, len(positions), 3), dtype=np.float64)
    rows = np.arange(k)
    for col, grad in enumerate((gi, gj, gk, gl)):
        jac[rows, chains[:, col]] += grad
    return values, jac.reshape(k, 3 * len(positions))  # explicit: k may be 0


def distinct_torsions(
    coords,
    sep_deg: float,
    periods_deg: np.ndarray,
    *,
    max_keep: int | None = None,
    exclude=(),
) -> list[int]:
    """:func:`greedy_distinct` for torsion vectors: indices of the rows of ``coords`` (in
    the given order) at least ``sep_deg`` apart in :func:`periodic_torsion_rms_deg`."""
    return greedy_distinct(
        coords,
        sep_deg,
        lambda a, b: periodic_torsion_rms_deg(a, b, periods_deg),
        max_keep=max_keep,
        exclude=exclude,
    )


# --------------------------------------------------------------------------- #
# Harvest: structure comparison, deduplication, and populations
# --------------------------------------------------------------------------- #

# iRMSD (rotation- and permutation-invariant RMSD) is an optional dependency:
# it ships binary wheels only for some platforms, so we use it when a real
# install is present and otherwise fall back to a Kabsch-aligned RMSD. The
# hasattr guard also rejects the empty PyPI placeholder package.
try:
    import irmsd as _irmsd

    HAVE_IRMSD = hasattr(_irmsd, "get_irmsd_ase")
except ImportError:  # pragma: no cover - exercised only without irmsd installed
    _irmsd = None
    HAVE_IRMSD = False


def rmsd(a: Atoms, b: Atoms) -> float:
    """RMSD between two structures, in Angstrom.

    When the iRMSD backend is available this is the rotation- and
    permutation-invariant RMSD (atom ordering is canonicalized, so
    symmetry-equivalent conformers are not counted as distinct). Otherwise it
    falls back to a Kabsch-aligned all-atom RMSD that assumes identical atom
    ordering.
    """
    if HAVE_IRMSD:
        return float(_irmsd.get_irmsd_ase(a, b)[0])

    b = b.copy()
    minimize_rotation_and_translation(a, b)  # mutates b in place toward a
    d = a.get_positions() - b.get_positions()
    return float(np.sqrt((d**2).sum(axis=1).mean()))


def dedup_conformers(
    pairs: list[tuple[Atoms, float]],
    rmsd_thr: float,
    e_tol_eV: float,
    existing: list[tuple[Atoms, float]] = (),
) -> list[tuple[Atoms, float]]:
    """Deduplicate (atoms, energy_eV) pairs, assumed sorted by energy ascending.

    A structure is a duplicate iff it is BOTH energy-close AND geometry-close to
    an already-kept structure. ``existing`` members are kept as they are (never
    merged with each other) and new pairs are checked against them too; the
    result is ``existing`` followed by the kept new pairs.
    """
    unique: list[tuple[Atoms, float]] = list(existing)
    for atoms, energy in pairs:
        if any(abs(energy - ue) < e_tol_eV and rmsd(ua, atoms) < rmsd_thr for ua, ue in unique):
            continue
        unique.append((atoms, energy))
    return unique


def boltzmann_weights(energies_eV: np.ndarray, temperature: float) -> np.ndarray:
    """Boltzmann populations from relative electronic energies (eV)."""
    kT = KB_EV_PER_K * temperature
    e = np.asarray(energies_eV, dtype=float)
    e = e - e.min()
    w = np.exp(-e / kT)
    return w / w.sum()
