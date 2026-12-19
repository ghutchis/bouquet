"""TRIC / redundant-internal-coordinate minimizer for bouquet's tight relaxations.

Pure NumPy/SciPy (no JAX, no NetworkX, no disk I/O), for order-0 minima with optional
FixInternals dihedral pins, single molecules and multi-fragment complexes:

* Vectorized primitive internal coordinates (bonds, angles, linear-angle pairs,
  dihedrals, bridged dihedrals across linear chains, plus Wang-Song TRIC
  translation/rotation coordinates when >1 connected fragment is present), rebuilt
  when a bend turns linear mid-run.
* Fischer-Almlof (1992) model initial Hessian; Powell-damped BFGS updates kept as a
  diagonal plus rank-1 terms.
* Exact constraint-manifold projection (B_perp = B (I - B_c^+ B_c)) plus nonlinear
  Newton dihedral restoration (< 1e-8 deg drift on every step).
* Newton / level-shifted trust-region step in the delocalized subspace, with an
  adaptive trust radius.

Works in Bohr and Hartree internally (the Fischer-Almlof constants and the trust
radii are in atomic units); the interface is ASE's: positions in Angstrom, ``fmax`` in
eV/Angstrom.
"""

from __future__ import annotations

import numpy as np
from ase import units
from ase.constraints import FixInternals
from ase.data import covalent_radii
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

BOHR = units.Bohr  # Angstrom per Bohr
HARTREE = units.Hartree  # eV per Hartree
EV_ANG_TO_HA_BOHR = BOHR / HARTREE
# Energy rise (Hartree) still treated as no change: SCF noise is far smaller, and a
# converged step this close to the minimum is accepted rather than rejected.
ENERGY_TOL = 1e-6
# Largest pinned-dihedral residual (rad) a geometry may have to count as constrained;
# _enforce_constraints' Newton loop converges to 1e-10, so only a failed projection
# misses it (1e-8 rad = 6e-7 deg, well inside the 1e-4 deg pin checks).
PIN_TOL = 1e-8


def _wrap_angle(diff: np.ndarray) -> np.ndarray:
    """Wrap angle differences (radians) into [-pi, pi)."""
    return (diff + np.pi) % (2.0 * np.pi) - np.pi


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise dot product of two (K, 3) arrays."""
    return np.einsum("ij,ij->i", a, b)


# --------------------------------------------------------------------------- #
# Connectivity & fragment detection
# --------------------------------------------------------------------------- #
def _build_bonds(
    pos_ang: np.ndarray,
    numbers: np.ndarray,
    scale: float = 1.30,
) -> tuple[np.ndarray, list[list[int]], np.ndarray]:
    """Covalent bond list (i < j), adjacency list, and the distance matrix (Angstrom)."""
    radii = covalent_radii[numbers]
    dist = np.linalg.norm(pos_ang[:, None, :] - pos_ang[None, :, :], axis=-1)
    thresh = scale * (radii[:, None] + radii[None, :])
    ii, jj = np.where(np.triu((dist < thresh) & (dist > 1e-4), k=1))
    adj: list[list[int]] = [[] for _ in range(len(numbers))]
    for i, j in zip(ii.tolist(), jj.tolist()):
        adj[i].append(j)
        adj[j].append(i)
    return np.column_stack([ii, jj]).astype(np.int64), adj, dist


def _fragments(n: int, bonds: np.ndarray) -> list[np.ndarray]:
    """Connected components (fragments) as sorted atom-index arrays, lowest atom first."""
    graph = coo_matrix((np.ones(len(bonds)), (bonds[:, 0], bonds[:, 1])), shape=(n, n))
    ncomp, labels = connected_components(graph, directed=False)
    return [np.flatnonzero(labels == c) for c in range(ncomp)]


def _ortho_pair(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal vectors perpendicular to unit vector ``vec``."""
    u = vec / max(float(np.linalg.norm(vec)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = ref - np.dot(ref, u) * u
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2


def _canonical(ch: tuple[int, ...]) -> tuple[int, ...]:
    """Orientation-independent key: a dihedral i-j-k-l equals l-k-j-i."""
    return min(ch, ch[::-1])


# --------------------------------------------------------------------------- #
# Wang & Song (2016) TRIC fragment exponential-map rotation + analytic B-row
# --------------------------------------------------------------------------- #
def _quat_exp_map_and_deriv(
    x: np.ndarray,
    x0: np.ndarray,
    scale: float,
    want_jac: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exponential map rotation v (3,) and its Jacobian dv/dx (3, 3*n_frag) in Bohr.

    Uses Horn's 4x4 correlation matrix F(x_c, x0_c) and first-order eigenvector
    perturbation theory (Wang & Song 2016, J. Chem. Phys. 144, 214108).
    """
    n = len(x)
    xc = x - x.mean(axis=0, keepdims=True)
    yc = x0 - x0.mean(axis=0, keepdims=True)
    # Cross-covariance R_ij = sum_k xc_{k,i} * yc_{k,j}
    R = xc.T @ yc
    Sxx, Sxy, Sxz = R[0]
    Syx, Syy, Syz = R[1]
    Szx, Szy, Szz = R[2]
    F = np.array(
        [
            [Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx],
            [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz],
            [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy],
            [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz],
        ],
        dtype=np.float64,
    )
    evals, evecs = np.linalg.eigh(F)
    q = evecs[:, 3].copy()
    if q[0] < 0.0:
        q = -q
        evecs[:, 3] = q

    # Exponential map v = 2 * atan2(||qv||, q0) * qv / ||qv|| (nonsingular at qv = 0)
    q0 = float(q[0])
    qv = q[1:]
    qnorm = float(np.linalg.norm(qv))
    dv_dq = np.zeros((3, 4), dtype=np.float64)
    dv_dq[:, 0] = -2.0 * qv
    if qnorm < 1e-6:
        # Smooth Taylor expansion around qnorm = 0 (q0 = 1)
        fac = 2.0 * (1.0 - (qnorm * qnorm) / 3.0)
        v = fac * qv
        dv_dq[:, 1:] = fac * np.eye(3) - (1.0 / 3.0) * np.outer(qv, qv)
    else:
        theta = 2.0 * np.arctan2(qnorm, q0)
        fac = theta / qnorm
        v = fac * qv
        dv_dq[:, 1:] = fac * np.eye(3) + ((2.0 * q0 - fac) / (qnorm * qnorm)) * np.outer(qv, qv)
    if not want_jac:
        return scale * v, None

    # First-order perturbation of the max eigenvector q w.r.t. F:
    # dq = P dF q with P = sum_{j=0..2} outer(v_j, v_j) / (lam_max - lam_j)
    lam_max = evals[3]
    P = np.zeros((4, 4), dtype=np.float64)
    for j in range(3):
        gap = lam_max - evals[j]
        if gap > 1e-12:
            P += np.outer(evecs[:, j], evecs[:, j]) / gap

    # M = dv_dq @ P has shape (3, 4); for any dF, dv = M @ dF @ q.
    # For atom a, moving x_a by dx_a changes xc_k by (delta_ka - 1/n) dx_a,
    # and since sum_k yc_k = 0, dR_{ij} = dx_{a,i} * yc_{a,j} directly.
    M = dv_dq @ P
    # C[i, j, :] = (dF / dR_{ij}) @ q, so dv / dx_{a,i} = sum_j yc[a, j] * (M @ C[i, j])
    q0, q1, q2, q3 = q
    C = np.array(
        [
            [
                [q0, q1, -q2, -q3],  # dF/dSxx @ q
                [q3, q2, q1, q0],  # dF/dSxy @ q
                [-q2, q3, -q0, q1],  # dF/dSxz @ q
            ],
            [
                [-q3, q2, q1, -q0],  # dF/dSyx @ q
                [q0, -q1, q2, -q3],  # dF/dSyy @ q
                [q1, q0, q3, q2],  # dF/dSyz @ q
            ],
            [
                [q2, q3, q0, q1],  # dF/dSzx @ q
                [-q1, -q0, q3, q2],  # dF/dSzy @ q
                [q0, -q1, -q2, q3],  # dF/dSzz @ q
            ],
        ],
        dtype=np.float64,
    )
    MC = np.einsum("rk,ijk->rij", M, C)  # (3, 3, 3)
    jac = np.einsum("rij,aj->rai", MC, yc).reshape(3, 3 * n)
    return scale * v, scale * jac


def _dihedrals_q_and_B(
    pos_bohr: np.ndarray,
    chains: np.ndarray,
    natoms: int,
    want_B: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact Blondel-Karplus values (K,) and B-matrix (K, 3N) for dihedral chains."""
    b1 = pos_bohr[chains[:, 1]] - pos_bohr[chains[:, 0]]
    b2 = pos_bohr[chains[:, 2]] - pos_bohr[chains[:, 1]]
    b3 = pos_bohr[chains[:, 3]] - pos_bohr[chains[:, 2]]
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    b2_len = np.maximum(np.linalg.norm(b2, axis=1, keepdims=True), 1e-12)
    m1 = np.cross(n1, b2 / b2_len)
    # Negate to match ASE's Atoms.get_dihedral / FixInternals sign convention.
    vals = -np.arctan2(_dot(m1, n2), _dot(n1, n2))
    if not want_B:
        return vals, None

    k = len(chains)
    n1_sq = np.maximum(_dot(n1, n1), 1e-20)[:, None]
    n2_sq = np.maximum(_dot(n2, n2), 1e-20)[:, None]
    b2_sq = b2_len * b2_len
    gi = -(b2_len / n1_sq) * n1
    gl = (b2_len / n2_sq) * n2
    c1 = _dot(b1, b2)[:, None] / b2_sq
    c3 = _dot(b3, b2)[:, None] / b2_sq
    gk = c1 * gi - (1.0 + c3) * gl
    gj = -(1.0 + c1) * gi + c3 * gl

    B = np.zeros((k, natoms, 3), dtype=np.float64)
    rows = np.arange(k)
    B[rows, chains[:, 0]] += gi
    B[rows, chains[:, 1]] += gj
    B[rows, chains[:, 2]] += gk
    B[rows, chains[:, 3]] += gl
    return vals, B.reshape(k, 3 * natoms)


def _bend_arms(pos_bohr: np.ndarray, triples: np.ndarray):
    """Unit arm vectors j->i and j->k of each bend (K, 3) and their lengths (K, 1)."""
    u = pos_bohr[triples[:, 0]] - pos_bohr[triples[:, 1]]
    v = pos_bohr[triples[:, 2]] - pos_bohr[triples[:, 1]]
    ru = np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    rv = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return u / ru, v / rv, ru, rv


# --------------------------------------------------------------------------- #
# Coordinate System (Primitive Redundant Internals + TRIC)
# --------------------------------------------------------------------------- #
class InternalCoords:
    """Vectorized primitive redundant internal coordinates + TRIC fragments.

    Coordinates are stored in contiguous index arrays in Bohr and radians:
      0 .. nb-1                   : bonds (Bohr)
      nb .. nb+na-1               : bends (rad)
      nb+na .. nb+na+2*nl-1       : orthogonal linear-bend pairs (rad)
      nb+na+2*nl .. +nd-1         : dihedrals (rad, wrapped)
      ...                         : TRIC fragment translations/rotations (if >1 fragment)
    """

    def __init__(
        self,
        pos_bohr: np.ndarray,
        numbers: np.ndarray,
        pinned_dihedrals: list[tuple[float, tuple[int, int, int, int]]] | None = None,
        linear_cutoff_deg: float = 165.0,
    ) -> None:
        self.natoms = len(numbers)
        self.numbers = np.asarray(numbers, dtype=np.int64)
        self.rcov_bohr = covalent_radii[self.numbers] / BOHR
        self.linear_cutoff = np.radians(linear_cutoff_deg)

        bonds, adj, dist_ang = _build_bonds(pos_bohr * BOHR, self.numbers)
        self.nbonds_per_atom = np.array([len(a) for a in adj], dtype=np.int64)
        self.fragments = _fragments(self.natoms, bonds)

        # Build angles & detect linear centers
        angles_list: list[tuple[int, int, int]] = []
        lin_list: list[tuple[int, int, int]] = []
        lin_axes: list[tuple[np.ndarray, np.ndarray]] = []
        lin_triples: set[tuple[int, int, int]] = set()
        cos_cut = np.cos(self.linear_cutoff)

        for j in range(self.natoms):
            nbrs = sorted(adj[j])
            for a_idx, i in enumerate(nbrs):
                u = pos_bohr[i] - pos_bohr[j]
                u_hat = u / max(np.linalg.norm(u), 1e-12)
                for k in nbrs[a_idx + 1 :]:
                    v = pos_bohr[k] - pos_bohr[j]
                    v_hat = v / max(np.linalg.norm(v), 1e-12)
                    c = float(np.clip(np.dot(u_hat, v_hat), -1.0, 1.0))
                    if c < cos_cut:
                        lin_list.append((i, j, k))
                        lin_axes.append(_ortho_pair(u_hat))
                        lin_triples.add((i, j, k))
                        lin_triples.add((k, j, i))
                    else:
                        angles_list.append((i, j, k))

        # Dihedrals: index keyed on orientation-independent form; pins first so their
        # row indices are known.
        dihedral_index: dict[tuple[int, ...], int] = {}
        dihedrals_list: list[tuple[int, int, int, int]] = []
        bridged_list: list[bool] = []

        def add_dihedral(ch: tuple[int, int, int, int], bridged: bool = False) -> int:
            key = _canonical(ch)
            if key not in dihedral_index:
                dihedral_index[key] = len(dihedrals_list)
                dihedrals_list.append(ch)
                bridged_list.append(bridged)
            return dihedral_index[key]

        pinned_list = pinned_dihedrals or []
        self.constrained_targets = np.radians([t for t, _ in pinned_list]).astype(np.float64)
        self.constrained_local_idx = [
            add_dihedral(tuple(int(x) for x in chain)) for _, chain in pinned_list
        ]

        # Standard bonded dihedrals (skipping those with near-linear inner angles)
        for j, k in bonds.tolist():
            for i in adj[j]:
                if i == k or (i, j, k) in lin_triples:
                    continue
                for l in adj[k]:
                    if l == j or l == i or (j, k, l) in lin_triples:
                        continue
                    add_dihedral((i, j, k, l) if i < l else (l, k, j, i))

        # Bridged dihedrals across linear 2-coordinate chains (e.g. R-C#C-R')
        linear_atoms = {j for (_, j, _) in lin_list if len(adj[j]) == 2}

        def walk(end: int, prev: int) -> tuple[int, int] | None:
            """Follow a linear chain from ``end`` (coming from ``prev``) to its first
            non-linear atom; return (that atom, its predecessor), or None when the chain
            closes on itself (a ring of linear atoms has no ends to bridge)."""
            seen = {prev}
            while end in linear_atoms:
                if end in seen:
                    return None
                seen.add(end)
                nxt = [x for x in adj[end] if x != prev]
                if not nxt:
                    break
                prev, end = end, nxt[0]
            return end, prev

        visited_bridges: set[tuple[int, int]] = set()
        for lat in linear_atoms:
            side1, side2 = walk(adj[lat][0], lat), walk(adj[lat][1], lat)
            if side1 is None or side2 is None:
                continue
            (end1, prev1), (end2, prev2) = side1, side2
            pair = (min(end1, end2), max(end1, end2))
            if end1 == end2 or pair in visited_bridges:
                continue
            visited_bridges.add(pair)
            for i in adj[end1]:
                if i in (prev1, end2):
                    continue
                for l in adj[end2]:
                    if l in (prev2, end1, i):
                        continue
                    ch = (i, end1, end2, l) if i < l else (l, end2, end1, i)
                    if _canonical(ch) in dihedral_index:
                        continue
                    # Ensure the bridged inner angles aren't collinear
                    u2 = pos_bohr[end2] - pos_bohr[end1]
                    n1 = np.linalg.norm(np.cross(pos_bohr[i] - pos_bohr[end1], u2))
                    n2 = np.linalg.norm(np.cross(u2, pos_bohr[l] - pos_bohr[end2]))
                    if n1 > 1e-4 and n2 > 1e-4:
                        add_dihedral(ch, bridged=True)

        self.bonds = bonds
        self.angles = np.array(angles_list, dtype=np.int64).reshape(-1, 3)
        self.lin_angles = np.array(lin_list, dtype=np.int64).reshape(-1, 3)
        self.lin_e1 = np.array([p[0] for p in lin_axes], dtype=np.float64).reshape(-1, 3)
        self.lin_e2 = np.array([p[1] for p in lin_axes], dtype=np.float64).reshape(-1, 3)
        self.dihedrals = np.array(dihedrals_list, dtype=np.int64).reshape(-1, 4)
        self.dihedral_bridged = np.array(bridged_list, dtype=bool)

        # Multi-fragment TRIC coordinates (only if > 1 connected component):
        # (fragment atoms, reference geometry, radius-of-gyration scale) per rotor.
        self.use_tric = len(self.fragments) > 1
        self.tric_rot: list[tuple[np.ndarray, np.ndarray, float]] = []
        if self.use_tric:
            for frag in self.fragments:
                if len(frag) >= 2:
                    x0 = pos_bohr[frag].copy()
                    xc = x0 - x0.mean(axis=0, keepdims=True)
                    rg = float(np.sqrt(np.mean(np.sum(xc * xc, axis=1))))
                    self.tric_rot.append((frag, x0, max(rg, 1.0)))

        self.na = len(self.angles)
        self.nl = len(self.lin_angles)
        self.nd = len(self.dihedrals)
        self.nt_trans = 3 * len(self.fragments) if self.use_tric else 0
        self.nt_rot = 3 * len(self.tric_rot)
        self._set_offsets()

        # Optional extra distances if B is rank-deficient (e.g. exotic planar/linear systems)
        self._ensure_full_rank(pos_bohr, dist_ang / BOHR)

        self.constrained_idx = np.array(
            [self.off_d + i for i in self.constrained_local_idx], dtype=np.int64
        )

    def _set_offsets(self) -> None:
        """Offsets of each primitive block in the flat coordinate vector q."""
        self.nb = len(self.bonds)
        self.off_a = self.nb
        self.off_l = self.off_a + self.na
        self.off_d = self.off_l + 2 * self.nl
        self.off_tr = self.off_d + self.nd
        self.off_rot = self.off_tr + self.nt_trans
        self.nprim = self.off_rot + self.nt_rot

    def _ensure_full_rank(self, pos_bohr: np.ndarray, dist: np.ndarray) -> None:
        """If primitive internals don't span all 3N-6 DOF, add auxiliary distances."""
        expected_rank = max(0, 3 * self.natoms - 6)
        if expected_rank == 0:
            return
        _, B = self.calc_q_and_B(pos_bohr)
        # Singular values of B from the (3N x 3N) Gram matrix; cheaper than an SVD of B.
        s = np.sqrt(np.clip(np.linalg.eigvalsh(B.T @ B), 0.0, None))
        rank = int(np.sum(s > 1e-6 * max(float(s[-1]), 1.0)))
        if rank >= expected_rank:
            return
        # Add the closest pairs that are not already bonds
        ii, jj = np.triu_indices(self.natoms, k=1)
        bonded = np.zeros((self.natoms, self.natoms), dtype=bool)
        bonded[self.bonds[:, 0], self.bonds[:, 1]] = True
        free = ~bonded[ii, jj]
        ii, jj = ii[free], jj[free]
        order = np.argsort(dist[ii, jj], kind="stable")
        n_extra = max(expected_rank - rank + 6, 12)
        extra = np.column_stack([ii[order], jj[order]])[:n_extra].astype(np.int64)
        if len(extra):
            self.bonds = np.vstack([self.bonds, extra])
            self._set_offsets()

    def diff_q(self, q_new: np.ndarray, q_old: np.ndarray) -> np.ndarray:
        """q_new - q_old with dihedral rows wrapped into [-pi, pi)."""
        dq = q_new - q_old
        if self.nd:
            s = slice(self.off_d, self.off_d + self.nd)
            dq[s] = _wrap_angle(dq[s])
        return dq

    def calc_q(self, pos_bohr: np.ndarray) -> np.ndarray:
        """Evaluate all primitive internal coordinates."""
        return self._evaluate(pos_bohr, want_B=False)[0]

    def calc_q_and_B(self, pos_bohr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate all primitive coordinates q and the Wilson B matrix (M, 3N)."""
        return self._evaluate(pos_bohr, want_B=True)

    def calc_constrained_q_and_B(self, pos_bohr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Values and Jacobian (K, 3N) of only the pinned dihedrals."""
        chains = self.dihedrals[self.constrained_local_idx]
        return _dihedrals_q_and_B(pos_bohr, chains, self.natoms)

    def _evaluate(self, pos_bohr: np.ndarray, want_B: bool):
        """Vectorized primitive coordinates q and, if ``want_B``, Wilson B (M, 3N)."""
        q = np.empty(self.nprim, dtype=np.float64)
        B = np.zeros((self.nprim, self.natoms, 3), dtype=np.float64) if want_B else None

        # Bonds
        if self.nb:
            i, j = self.bonds[:, 0], self.bonds[:, 1]
            v = pos_bohr[i] - pos_bohr[j]
            r = np.maximum(np.linalg.norm(v, axis=1), 1e-12)
            q[: self.off_a] = r
            if want_B:
                u = v / r[:, None]
                rows = np.arange(self.off_a)
                B[rows, i] = u
                B[rows, j] = -u

        # Angles
        if self.na:
            i, j, k = self.angles.T
            u_hat, v_hat, ru, rv = _bend_arms(pos_bohr, self.angles)
            c = np.clip(_dot(u_hat, v_hat), -1.0, 1.0)
            cross_norm = np.linalg.norm(np.cross(u_hat, v_hat), axis=1)
            q[self.off_a : self.off_l] = np.arctan2(cross_norm, c)
            if want_B:
                s = np.maximum(cross_norm, 1e-12)[:, None]
                c_col = c[:, None]
                gi = (c_col * u_hat - v_hat) / (ru * s)
                gk = (c_col * v_hat - u_hat) / (rv * s)
                rows = np.arange(self.off_a, self.off_l)
                B[rows, i] = gi
                B[rows, k] = gk
                B[rows, j] = -(gi + gk)

        # Linear-angle pairs
        if self.nl:
            i, j, k = self.lin_angles.T
            u_hat, v_hat, ru, rv = _bend_arms(pos_bohr, self.lin_angles)
            s_uv = u_hat + v_hat
            for blk, e_ax in enumerate((self.lin_e1, self.lin_e2)):
                r0 = self.off_l + blk * self.nl
                q[r0 : r0 + self.nl] = _dot(e_ax, s_uv)
                if want_B:
                    gi = (e_ax - _dot(e_ax, u_hat)[:, None] * u_hat) / ru
                    gk = (e_ax - _dot(e_ax, v_hat)[:, None] * v_hat) / rv
                    rows = np.arange(r0, r0 + self.nl)
                    B[rows, i] = gi
                    B[rows, k] = gk
                    B[rows, j] = -(gi + gk)

        # Dihedrals
        if self.nd:
            vals, Bd = _dihedrals_q_and_B(pos_bohr, self.dihedrals, self.natoms, want_B)
            q[self.off_d : self.off_tr] = vals
            if want_B:
                B[self.off_d : self.off_tr] = Bd.reshape(self.nd, self.natoms, 3)

        B_flat = B.reshape(self.nprim, 3 * self.natoms) if want_B else None

        # TRIC fragment trans/rot
        if self.use_tric:
            idx = self.off_tr
            for frag in self.fragments:
                q[idx : idx + 3] = pos_bohr[frag].mean(axis=0)
                if want_B:
                    for c_dim in range(3):
                        B_flat[idx + c_dim, 3 * frag + c_dim] = 1.0 / len(frag)
                idx += 3
            for frag, x0, sc in self.tric_rot:
                v_rot, jac = _quat_exp_map_and_deriv(pos_bohr[frag], x0, sc, want_B)
                q[idx : idx + 3] = v_rot
                if want_B:
                    cols = (3 * frag[:, None] + np.arange(3)[None, :]).ravel()
                    B_flat[idx : idx + 3, cols] = jac
                idx += 3

        return q, B_flat

    def _bend_hessian(self, triples: np.ndarray, pos_bohr: np.ndarray) -> np.ndarray:
        """Fischer-Almlof bend term Aa + Ba exp(-Ca (r1 + r2 - rcov1 - rcov2)) (rc1 rc2)^Da."""
        i, j, k = triples.T
        r1 = np.linalg.norm(pos_bohr[i] - pos_bohr[j], axis=1)
        r2 = np.linalg.norm(pos_bohr[k] - pos_bohr[j], axis=1)
        rc1 = self.rcov_bohr[i] + self.rcov_bohr[j]
        rc2 = self.rcov_bohr[k] + self.rcov_bohr[j]
        h = 0.089 + 0.11 * np.exp(-0.44 * (r1 + r2 - rc1 - rc2)) * ((rc1 * rc2) ** 0.42)
        return np.clip(h, 0.04, 1.0)

    def guess_hessian_diag(self, pos_bohr: np.ndarray) -> np.ndarray:
        """Fischer-Almlof (1992) diagonal model Hessian in atomic units (Ha/Bohr^2, Ha/rad^2)."""
        h = np.empty(self.nprim, dtype=np.float64)

        # Bonds: Ab * exp(-Bb * (r - rcov))
        if self.nb:
            i, j = self.bonds[:, 0], self.bonds[:, 1]
            r = np.linalg.norm(pos_bohr[i] - pos_bohr[j], axis=1)
            rcov = self.rcov_bohr[i] + self.rcov_bohr[j]
            h[: self.off_a] = np.clip(0.3601 * np.exp(-1.944 * (r - rcov)), 0.02, 2.0)

        if self.na:
            h[self.off_a : self.off_l] = self._bend_hessian(self.angles, pos_bohr)

        if self.nl:
            h_l = self._bend_hessian(self.lin_angles, pos_bohr)
            h[self.off_l : self.off_l + self.nl] = h_l
            h[self.off_l + self.nl : self.off_d] = h_l

        # Dihedrals: At + Bt * L^Dt * exp(-Ct * (rbc - rcovbc)) / (rbc * rcovbc)^Et
        if self.nd:
            j, k = self.dihedrals[:, 1], self.dihedrals[:, 2]
            rbc = np.linalg.norm(pos_bohr[k] - pos_bohr[j], axis=1)
            rcovbc = self.rcov_bohr[j] + self.rcov_bohr[k]
            L = np.maximum(self.nbonds_per_atom[j] + self.nbonds_per_atom[k] - 2, 1).astype(
                np.float64
            )
            h_d = 0.0015 + 14.0 * (L**0.57) * np.exp(-2.85 * (rbc - rcovbc)) / (
                (rbc * rcovbc) ** 4.0
            )
            # Bridged dihedrals across linear groups have long lever arms; keep their
            # initial curvature >= 0.02 to avoid huge step-0 swings.
            h_d = np.where(self.dihedral_bridged, np.maximum(h_d, 0.02), h_d)
            h[self.off_d : self.off_tr] = np.clip(h_d, 0.002, 0.5)

        # TRIC fragment trans/rot
        if self.use_tric:
            h[self.off_tr : self.nprim] = 0.05

        return h


# --------------------------------------------------------------------------- #
# Linear algebra helpers (3N x 3N eigensolve instead of M x 3N SVD)
# --------------------------------------------------------------------------- #
def _subspace_from_B(B: np.ndarray, rcond: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal column basis U (M, r) of B (M, 3N) and V_inv (3N, r), with B^+ = V_inv U^T.

    Uses symmetric eigh on B^T B (3N x 3N) instead of full SVD on (M, 3N), which is
    3-5x faster when M >> 3N.
    """
    evals, evecs = np.linalg.eigh(B.T @ B)
    max_ev = float(evals[-1]) if len(evals) else 0.0
    keep = evals > (rcond * max(max_ev, 1e-12))
    V_inv = evecs[:, keep] * (1.0 / np.sqrt(evals[keep]))[None, :]
    return B @ V_inv, V_inv


def _lstsq_from_subspace(U: np.ndarray, V_inv: np.ndarray):
    """(solve, err) for B dx = r from a factored subspace: dx = B^+ r, err = ||U^T r||."""

    def solve(r: np.ndarray) -> np.ndarray:
        return V_inv @ (U.T @ r)

    def err(r: np.ndarray) -> float:
        return float(np.linalg.norm(U.T @ r))

    return solve, err


def _lstsq_from_gram(B: np.ndarray):
    """(solve, err) for B dx = r from a Cholesky factor of B^T B + lam I.

    A tiny ridge stands in for the pseudoinverse's cutoff of the rigid-body and pinned
    null directions, which B^T r has no component along anyway. One Cholesky costs a
    fraction of the eigendecomposition in ``_subspace_from_B``. err = sqrt(b . dx) is
    ||U^T r|| for the same B.
    """
    G = B.T @ B
    lam = 1e-8 * max(float(np.max(np.diag(G))), 1e-12)
    try:
        factor = cho_factor(G + lam * np.eye(len(G)), check_finite=False)
    except np.linalg.LinAlgError:
        return _lstsq_from_subspace(*_subspace_from_B(B))

    def solve(r: np.ndarray) -> np.ndarray:
        return cho_solve(factor, B.T @ r)

    def err(r: np.ndarray) -> float:
        b = B.T @ r
        return float(np.sqrt(max(float(np.dot(b, cho_solve(factor, b))), 0.0)))

    return solve, err


def _trust_region_step(
    evals: np.ndarray,
    evecs: np.ndarray,
    g_eig: np.ndarray,
    trust: float,
) -> tuple[np.ndarray, float]:
    """Level-shifted Newton step s(mu) = -(H + mu I)^-1 g with ||s|| <= trust.

    Takes the eigensystem of H (``evals``, ``evecs``) and the gradient in that basis
    (``g_eig``) so a retry at a smaller trust radius reuses the decomposition. Takes the
    pure Newton step (mu = 0) when H is positive definite and the step fits; otherwise
    solves the 1D secular equation ||s(mu)|| = trust for mu > max(0, -lam_min), with
    the hard case handled along the lowest mode.

    Returns:
        step: (n,) step vector
        dE_pred: predicted quadratic energy change g^T s + 0.5 s^T H s
    """
    if float(np.linalg.norm(g_eig)) < 1e-14:
        return np.zeros_like(g_eig), 0.0

    def finish(s_eig: np.ndarray) -> tuple[np.ndarray, float]:
        return evecs @ s_eig, float(np.dot(g_eig, s_eig) + 0.5 * np.dot(s_eig, evals * s_eig))

    def step_norm(mu: float) -> float:
        return float(np.linalg.norm(g_eig / (evals + mu)))

    lam_min = float(evals[0])
    mu_floor = max(0.0, -lam_min)

    if lam_min > 1e-10:
        s_newton = -g_eig / evals
        if float(np.linalg.norm(s_newton)) <= trust:
            return finish(s_newton)

    lo = mu_floor + 1e-12
    if step_norm(lo) <= trust and lam_min < 0.0:
        # Hard case (g has ~no component on the negative mode): fill the trust radius
        # along that mode.
        s_eig = np.where(evals + lo > 1e-12, -g_eig / (evals + lo), 0.0)
        s_eig[0] = 0.0
        rem = max(0.0, trust * trust - float(np.dot(s_eig, s_eig)))
        s_eig[0] = np.sqrt(rem) * (-1.0 if g_eig[0] >= 0 else 1.0)
        return finish(s_eig)

    # Bracket the root of ||s(mu)|| = trust and solve it.
    gnorm = float(np.linalg.norm(g_eig))
    hi = max(lo * 2.0, mu_floor + gnorm / max(trust, 1e-12) + 1.0)
    while step_norm(hi) > trust:
        hi *= 2.0
    while step_norm(lo) < trust and lo > mu_floor + 1e-15:
        lo = mu_floor + 0.1 * (lo - mu_floor)
    if step_norm(lo) <= trust:
        mu = lo
    else:
        mu = brentq(lambda m: step_norm(m) - trust, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=80)
    return finish(-g_eig / (evals + mu))


class _ReducedModel:
    """Quadratic model g.s + s.H s / 2 in the current delocalized subspace.

    Tries the Newton step from a Cholesky factorization first (the usual case: BFGS keeps
    H positive definite and most steps of a tight relaxation fit in the trust radius) and
    falls back to the eigendecomposition only for a trust-region-limited step. Both are
    cached, so a retry at a smaller trust radius costs no new factorization.
    """

    def __init__(self, H_red: np.ndarray, g: np.ndarray) -> None:
        self.H = 0.5 * (H_red + H_red.T)
        self.g = g
        self._eig = None
        try:
            self._newton = -cho_solve(cho_factor(self.H, check_finite=False), g)
        except np.linalg.LinAlgError:  # not positive definite
            self._newton = None

    def step(self, trust: float) -> tuple[np.ndarray, float]:
        """Step with ||s|| <= trust and its predicted energy change."""
        s = self._newton
        if s is not None and float(np.linalg.norm(s)) <= trust:
            return s, float(np.dot(self.g, s) + 0.5 * np.dot(s, self.H @ s))
        if self._eig is None:
            evals, evecs = np.linalg.eigh(self.H)
            self._eig = (evals, evecs, evecs.T @ self.g)
        return _trust_region_step(*self._eig, trust)


class _PrimitiveHessian:
    """Primitive-coordinate Hessian kept as diag(d) + sum_i c_i a_i a_i^T.

    Each BFGS update adds two rank-1 terms, so projecting onto the delocalized basis
    costs O(M r (r + k)) instead of the O(M^2 r) of a dense M x M matrix (M primitives,
    r = 3N-6, k = 2 x updates so far).
    """

    def __init__(self, d: np.ndarray) -> None:
        self.d = d
        self._A = np.empty((16, len(d)))  # rank-1 vectors a_i, grown as needed
        self._c = np.empty(16)
        self.k = 0

    def matvec(self, s: np.ndarray) -> np.ndarray:
        A, c = self._A[: self.k], self._c[: self.k]
        return self.d * s + A.T @ (c * (A @ s))

    def project(self, U: np.ndarray) -> np.ndarray:
        """U^T H U."""
        AU = self._A[: self.k] @ U
        return (U.T * self.d) @ U + AU.T @ (self._c[: self.k, None] * AU)

    def _append(self, a: np.ndarray, c: float) -> None:
        if self.k == len(self._c):
            self._A = np.concatenate([self._A, np.empty_like(self._A)])
            self._c = np.concatenate([self._c, np.empty_like(self._c)])
        self._A[self.k] = a
        self._c[self.k] = c
        self.k += 1

    def update(self, s: np.ndarray, y: np.ndarray) -> None:
        """Powell-damped BFGS: y is blended toward Hs when the curvature s.y is too
        small, so the update always keeps H positive definite instead of being skipped."""
        if float(np.linalg.norm(s)) < 1e-12 or float(np.linalg.norm(y)) < 1e-12:
            return
        Hs = self.matvec(s)
        sHs = float(np.dot(s, Hs))
        if sHs <= 1e-14:
            return
        sy = float(np.dot(s, y))
        if sy < 0.2 * sHs:
            theta = 0.8 * sHs / (sHs - sy)
            y = theta * y + (1.0 - theta) * Hs
            sy = float(np.dot(s, y))
        self._append(y, 1.0 / sy)
        self._append(Hs, -1.0 / sHs)


# --------------------------------------------------------------------------- #
# Optimizer class (ASE-compatible run(fmax, steps) + nsteps)
# --------------------------------------------------------------------------- #
class TRICOptimizer:
    """Pure-NumPy/SciPy TRIC + Fischer-Almlof + BFGS + trust-region Newton minimizer."""

    def __init__(
        self,
        atoms,
        trust0: float = 0.25,
        trust_min: float = 1e-4,
        trust_max: float = 0.75,
    ) -> None:
        self.atoms = atoms
        self.trust0 = trust0
        self.trust_min = trust_min
        self.trust_max = trust_max
        self.nsteps = 0
        self._accepted: np.ndarray | None = None  # last accepted positions (Bohr)

    def _extract_pins(self) -> list[tuple[float, tuple[int, int, int, int]]]:
        pins = [c for c in self.atoms.constraints if isinstance(c, FixInternals)]
        if not pins:
            return []
        # ASE FixInternals(dihedrals_deg=...) stores (target_deg, indices) in degrees.
        return [(float(entry[0]), tuple(int(i) for i in entry[1])) for entry in pins[0].dihedrals]

    @staticmethod
    def _enforce_constraints(
        ic: InternalCoords,
        pos_bohr: np.ndarray,
        tol_rad: float = 1e-10,
        max_iter: int = 20,
    ) -> tuple[np.ndarray, bool]:
        """Project pos_bohr onto the exact nonlinear dihedral constraint manifold.

        Returns the projected positions and whether every pin ends within PIN_TOL.
        """
        if len(ic.constrained_local_idx) == 0:
            return pos_bohr, True
        x = pos_bohr.copy()
        for it in range(max_iter + 1):
            vals, Bc = ic.calc_constrained_q_and_B(x)
            res = _wrap_angle(ic.constrained_targets - vals)
            worst = float(np.max(np.abs(res)))
            if worst < tol_rad or it == max_iter:
                break
            G = Bc @ Bc.T  # K x K, K = number of pinned dihedrals
            dx = Bc.T @ np.linalg.solve(G + 1e-12 * np.eye(len(G)), res)
            # Guard against huge jumps near singular angles
            dx_norm = float(np.linalg.norm(dx))
            if dx_norm > 0.5:
                dx *= 0.5 / dx_norm
            x = x + dx.reshape(-1, 3)
        return x, worst <= PIN_TOL

    @staticmethod
    def _project_out_pins(ic: InternalCoords, B: np.ndarray):
        """B_perp = B (I - Bc^+ Bc), plus Bc and G^-1 Bc for projecting gradients.

        Returns (B, None, None) when nothing is pinned.
        """
        if len(ic.constrained_idx) == 0:
            return B, None, None
        Bc = B[ic.constrained_idx]  # (K, 3N)
        G = Bc @ Bc.T
        # Projection Bc^T G^{-1} Bc applied without forming a 3N x 3N matrix
        G_inv_Bc = np.linalg.solve(G + 1e-12 * np.eye(len(G)), Bc)  # (K, 3N)
        return B - (B @ Bc.T) @ G_inv_Bc, Bc, G_inv_Bc

    @staticmethod
    def _project_B_and_grad(
        ic: InternalCoords,
        pos_bohr: np.ndarray,
        g_cart: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Compute q, the B_perp subspace (U, V_inv), projected internal grad, fmax."""
        q, B = ic.calc_q_and_B(pos_bohr)
        B_perp, Bc, G_inv_Bc = TRICOptimizer._project_out_pins(ic, B)
        g_perp = g_cart if Bc is None else g_cart - Bc.T @ (G_inv_Bc @ g_cart)

        U, V_inv = _subspace_from_B(B_perp)
        # Projected internal gradient (B_perp^+)^T g_perp = U @ (V_inv.T @ g_perp)
        g_red = V_inv.T @ g_perp  # (r,)
        g_q_perp = U @ g_red  # (M,)
        fmax_ha_bohr = float(np.linalg.norm(g_perp.reshape(-1, 3), axis=1).max())
        return q, U, V_inv, g_q_perp, g_red, fmax_ha_bohr

    @staticmethod
    def _backtransform(
        ic: InternalCoords,
        pos_bohr: np.ndarray,
        q0: np.ndarray,
        dq_target: np.ndarray,
        U0: np.ndarray,
        V_inv0: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        """Iterative damped Newton-Raphson back-transformation q0 + dq_target -> x_new.

        Works in the pin-projected subspace throughout (B_perp^+ = V_inv @ U.T): the
        pinned dihedrals are held by ``_enforce_constraints`` after every trial point,
        so their residual rows are left out of both the step and the error measure.
        """
        q_target = q0 + dq_target
        if len(ic.constrained_idx):
            q_target[ic.constrained_idx] = ic.constrained_targets

        def residual(x: np.ndarray) -> tuple[np.ndarray, float]:
            r = ic.diff_q(q_target, ic.calc_q(x))
            return r, err(r)

        # First-order predictor using the caller's already-factored subspace
        solve, err = _lstsq_from_subspace(U0, V_inv0)
        x, pins_ok = TRICOptimizer._enforce_constraints(
            ic, pos_bohr + solve(dq_target).reshape(-1, 3)
        )
        if not pins_ok:
            return x, False

        # In redundant internal coordinates, a finite tangent step dq lies O(||dq||^2) off
        # the nonlinear manifold q(x), so the nullspace component (I - U U^T) r cannot
        # vanish. Convergence is measured by ||dx|| (equivalently ||B^+ r||) AND we reject
        # any back-transform that moves an atom unreasonably far (> 0.6 Bohr).
        r, best_err = residual(x)
        converged = best_err < 1e-6

        if not converged:
            for it in range(15):
                if it in (3, 7, 11):
                    q_cur, B_cur = ic.calc_q_and_B(x)
                    solve, err = _lstsq_from_gram(TRICOptimizer._project_out_pins(ic, B_cur)[0])
                    r = ic.diff_q(q_target, q_cur)
                    best_err = err(r)
                dx_step = solve(r)
                step_norm = float(np.linalg.norm(dx_step))
                if step_norm < 1e-6:
                    converged = True
                    break
                if step_norm > 0.5:
                    dx_step *= 0.5 / step_norm
                # Try the full step, then half of it once if it overshoots
                for frac in (1.0, 0.5):
                    x_try, pins_ok = TRICOptimizer._enforce_constraints(
                        ic, x + frac * dx_step.reshape(-1, 3)
                    )
                    if not pins_ok:
                        continue
                    r_try, err_try = residual(x_try)
                    if err_try < best_err:
                        x, r, best_err = x_try, r_try, err_try
                        break
                else:
                    break
                if frac == 1.0 and best_err < 1e-6:
                    converged = True
                    break

        max_atom_disp = float(np.linalg.norm(x - pos_bohr, axis=1).max())
        ok = (converged or best_err < 1e-3) and (max_atom_disp <= 0.6)
        return x, ok

    def _eval_energy_and_grad(self, pos_bohr: np.ndarray) -> tuple[float, np.ndarray]:
        """Evaluate unconstrained energy (Ha) and Cartesian gradient (Ha/Bohr) via ASE calc."""
        self.atoms.positions[:] = pos_bohr * BOHR
        # Forces first: a calculator that computes only what is asked for then serves
        # the energy from the same calculation instead of running twice.
        forces_ev_ang = np.asarray(self.atoms.get_forces(apply_constraint=False), dtype=np.float64)
        energy_ev = float(self.atoms.get_potential_energy(apply_constraint=False))
        return energy_ev / HARTREE, (-forces_ev_ang.ravel()) * EV_ANG_TO_HA_BOHR

    def run(self, fmax: float = 1e-3, steps: int = 500) -> bool:
        """Minimize to projected Cartesian fmax (eV/A) within ``steps`` force calls.

        If anything raises (e.g. the calculator fails on a trial geometry), the atoms
        are put back at the last accepted geometry -- the input one if the starting
        point was never evaluated -- before the exception propagates, so a fallback
        optimizer starts from a geometry TRIC vouched for.
        """
        start = self.atoms.positions.copy()
        self._accepted = None
        try:
            return self._minimize(fmax, steps)
        except Exception:
            self.atoms.positions[:] = start if self._accepted is None else self._accepted * BOHR
            raise

    def _minimize(self, fmax: float, steps: int) -> bool:
        fmax_au = fmax * EV_ANG_TO_HA_BOHR
        pins = self._extract_pins()
        numbers = self.atoms.numbers
        pos = self.atoms.positions.copy() / BOHR

        ic = InternalCoords(pos, numbers, pinned_dihedrals=pins)
        pos, pins_ok = self._enforce_constraints(ic, pos)
        if not pins_ok:
            raise RuntimeError("TRIC could not move the structure onto its dihedral pins")
        H = _PrimitiveHessian(ic.guess_hessian_diag(pos))
        E, g_cart = self._eval_energy_and_grad(pos)
        q, U, V_inv, g_q, g_red, cur_fmax = self._project_B_and_grad(ic, pos, g_cart)
        self._accepted = pos

        trust = self.trust0
        self.nsteps = 0
        consecutive_rejects = 0
        model = None  # valid until H or U changes (after the next force call)

        # A retry after a failed back-transform costs no force call, so ``steps`` counts
        # force calls; the loop bound only guards against a retry cycle.
        for _ in range(20 * steps):
            if cur_fmax <= fmax_au or self.nsteps >= steps:
                break
            if model is None:
                model = _ReducedModel(H.project(U), g_red)
            dq_red, dE_pred = model.step(trust)
            step_len = float(np.linalg.norm(dq_red))
            if step_len < 1e-12:
                break

            pos_new, bt_ok = self._backtransform(ic, pos, q, U @ dq_red, U, V_inv)
            if not bt_ok:
                # Shrink trust radius and retry without wasting a force call
                trust = max(0.5 * trust, self.trust_min)
                if trust > self.trust_min * 1.01:
                    continue
                # Take a damped first-order Cartesian step, shorter if it leaves the pins
                dx = (V_inv @ dq_red).reshape(-1, 3)
                for frac in (0.5, 0.25, 0.125):
                    pos_new, pins_ok = self._enforce_constraints(ic, pos + frac * dx)
                    if pins_ok:
                        break
                else:
                    raise RuntimeError("TRIC could not keep a trial step on its dihedral pins")

            E_new, g_cart_new = self._eval_energy_and_grad(pos_new)
            self.nsteps += 1
            new_state = self._project_B_and_grad(ic, pos_new, g_cart_new)
            q_new, _, _, g_q_new, _, fmax_new = new_state

            # Actual displacement in primitive space (used for Hessian update even on reject)
            H.update(ic.diff_q(q_new, q), g_q_new - g_q)
            model = None

            dE_act = E_new - E
            rho = dE_act / dE_pred if dE_pred < -1e-14 else (1.0 if dE_act <= 0 else -1.0)
            if dE_act <= ENERGY_TOL:
                pos, E, g_cart = pos_new, E_new, g_cart_new
                q, U, V_inv, g_q, g_red, cur_fmax = new_state
                self._accepted = pos
                consecutive_rejects = 0
                if rho > 0.75 and step_len >= 0.75 * trust:
                    factor = 1.6 if (0.85 <= rho <= 1.15) else 1.35
                    trust = min(trust * factor, self.trust_max)
                elif rho < 0.25:
                    trust = max(trust * 0.5, self.trust_min)
                # A bend that has gone (near-)linear has a singular B row: rebuild the
                # coordinates so it becomes a linear-bend pair, and restart the Hessian.
                if ic.na and float(np.max(q[ic.off_a : ic.off_l])) > ic.linear_cutoff:
                    ic = InternalCoords(pos, numbers, pinned_dihedrals=pins)
                    H = _PrimitiveHessian(ic.guess_hessian_diag(pos))
                    q, U, V_inv, g_q, g_red, cur_fmax = self._project_B_and_grad(ic, pos, g_cart)
            else:
                consecutive_rejects += 1
                trust = max(min(0.5 * step_len, 0.5 * trust), self.trust_min)
                if consecutive_rejects >= 5:
                    # Reset Hessian to model guess if stuck
                    H = _PrimitiveHessian(ic.guess_hessian_diag(pos))
                    consecutive_rejects = 0

        self.atoms.positions[:] = pos * BOHR
        return cur_fmax <= fmax_au
