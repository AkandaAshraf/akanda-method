"""Array-module-generic (NumPy/CuPy) dense kernels for the similarity measures.

Every function takes the array module ``xp`` (``numpy`` or ``cupy``) as its
first argument and operates on dense arrays that already live on the chosen
device; NumPy and CuPy are API-compatible for everything used here
(``eigh``/``eigvalsh``, ``solve``, ``@``, ``where``, boolean masking).

Called with ``xp=numpy`` on float64 input these kernels reproduce the
historical per-measure NumPy implementations operation-for-operation, so the
dict-based :func:`akanda_method.similarity_scores` API (which now routes
through this module) returns bit-for-bit identical values.
"""

import numpy as np

_EPS = 1e-12


def lambda_max(xp, M):
    """Largest eigenvalue of the (symmetric) adjacency matrix ``M``."""
    if M.size == 0:
        return 0.0
    return float(xp.linalg.eigvalsh(M)[-1])


def _eye(xp, n, dtype):
    return xp.eye(n, dtype=dtype)


def pinv_hermitian(xp, A):
    """Moore-Penrose pseudoinverse of a symmetric (hermitian) matrix.

    On NumPy/float64 this defers to ``np.linalg.pinv(A, hermitian=True)``
    (the historical implementation, kept bit-for-bit). Otherwise (CuPy, or
    float32) an equivalent ``eigh``-based pseudoinverse is used with a
    dtype-aware cutoff ``sqrt(eps) * max|eigenvalue|`` -- float32 eigenvalue
    noise sits far above float64's ``rcond=1e-15``.
    """
    if xp is np and A.dtype == np.float64:
        return np.linalg.pinv(A, hermitian=True)
    if A.size == 0:
        return A.copy()
    w, v = xp.linalg.eigh(A)
    cutoff = float(xp.finfo(A.dtype).eps) ** 0.5 * float(xp.abs(w).max())
    large = xp.abs(w) > cutoff
    winv = xp.where(large, 1.0 / xp.where(large, w, 1.0), 0.0)
    return (v * winv[None, :]) @ v.T


# ---------------------------------------------------------------------------
# Local (neighbourhood) measures as matrix ops, Eqs. 6-9
# ---------------------------------------------------------------------------


def cn_matrix(xp, M):
    """Common Neighbours: ``S = M @ M`` (exact integer counts)."""
    return M @ M


def jaccard_matrix(xp, M):
    """Jaccard: ``CN / (deg_i + deg_j - CN)`` (0 where the union is empty).

    ``|Gamma_i | Gamma_j| = deg_i + deg_j - |Gamma_i & Gamma_j|`` holds for
    every pair; all quantities are exact small integers in floating point,
    so the division matches the per-pair set computation bit-for-bit.
    """
    CN = M @ M
    d = M.sum(axis=1)
    union = d[:, None] + d[None, :] - CN
    return xp.where(union > 0, CN / xp.where(union > 0, union, 1.0), 0.0)


def aa_matrix(xp, M):
    """AdamicAdar: ``S = M @ diag(w) @ M`` with ``w_k = 1/log(deg_k)``.

    Only nodes of degree >= 2 can be common neighbours, so ``w`` is zeroed
    for degree < 2 (guarding ``log(0)`` / ``log(1)``); those entries never
    contribute to the product.
    """
    d = M.sum(axis=1)
    safe = xp.where(d >= 2, d, 2.0)
    w = xp.where(d >= 2, 1.0 / xp.log(safe), 0.0)
    return (M * w[None, :]) @ M


def pa_matrix(xp, M):
    """Preferential Attachment: ``S = outer(deg, deg)``."""
    d = M.sum(axis=1)
    return d[:, None] * d[None, :]


# ---------------------------------------------------------------------------
# Matrix / global measures, Eqs. 10-15
# ---------------------------------------------------------------------------


def katz_matrix(xp, M, beta=0.001):
    """Katz index, Eq. 10: ``S = (I - beta*M)^{-1} - I``.

    Raises ``ValueError`` if ``beta >= 1/lambda_max(M)`` (series diverges).
    """
    lam = lambda_max(xp, M)
    if lam > 0 and beta >= 1.0 / lam:
        raise ValueError(
            f"Katz beta={beta} must be < 1/lambda_max = {1.0 / lam:.6g}"
        )
    n = M.shape[0]
    I = _eye(xp, n, M.dtype)
    return xp.linalg.solve(I - beta * M, I) - I


def rpr_matrix(xp, M, alpha=0.15):
    """Rooted PageRank: symmetrised stationary probabilities.

    Solves ``(I - (1-alpha) P^T) X = alpha I`` for all roots at once
    (``P`` row-stochastic; zero rows for isolated nodes) and returns
    ``S = X + X^T``.
    """
    n = M.shape[0]
    if n == 0:
        return M.copy()
    d = M.sum(axis=1)
    P = M / xp.where(d > 0, d, 1.0)[:, None]
    I = _eye(xp, n, M.dtype)
    X = xp.linalg.solve(I - (1.0 - alpha) * P.T, alpha * I)
    return X + X.T


def laplacian_pinv(xp, M):
    """``(L+, degree vector)`` for ``L = diag(deg) - M``."""
    d = M.sum(axis=1)
    L = xp.diag(d) - M
    return pinv_hermitian(xp, L), d


def act_matrix(xp, Lp, comp_mask):
    """Average Commute Time, Eqs. 11-12: ``1/(l+_ii + l+_jj - 2 l+_ij)``.

    ``comp_mask`` is True where two nodes share a connected component;
    cross-component pairs (infinite commute time) and non-positive
    denominators score 0.
    """
    diag = xp.diag(Lp)
    R = diag[:, None] + diag[None, :] - 2.0 * Lp
    S = xp.where(R > _EPS, 1.0 / xp.where(R > _EPS, R, 1.0), 0.0)
    return xp.where(comp_mask, S, 0.0)


def actn_matrix(xp, Lp, d, comp_mask):
    """Normalised Average Commute Time (see ``similarity._actn``)."""
    diag = xp.diag(Lp)
    denom = d[:, None] * (diag[:, None] - Lp) + d[None, :] * (diag[None, :] - Lp)
    S = xp.where(denom > _EPS, 1.0 / xp.where(denom > _EPS, denom, 1.0), 0.0)
    return xp.where(comp_mask, S, 0.0)


def lpi_matrix(xp, M, epsilon=0.01):
    """Local Path Index, Eq. 13: ``S = M^2 + epsilon * M^3``."""
    M2 = M @ M
    return M2 + epsilon * (M2 @ M)


def lgi_matrix(xp, M, theta=0.5):
    """Leicht-Holme-Newman Global Index, Eq. 14.

    ``S = B^{-1} (I - (theta/lambda1) M)^{-1} B^{-1}``; every pair scores 0
    on an (essentially) empty graph (``lambda1 <= eps``); isolated nodes
    take 0 in place of ``1/degree``.
    """
    n = M.shape[0]
    lam1 = lambda_max(xp, M)
    if lam1 <= _EPS:
        return xp.zeros((n, n), dtype=M.dtype)
    d = M.sum(axis=1)
    I = _eye(xp, n, M.dtype)
    K = xp.linalg.solve(I - (theta / lam1) * M, I)
    binv = xp.where(d > 0, 1.0 / xp.where(d > 0, d, 1.0), 0.0)
    return binv[:, None] * K * binv[None, :]


def mfi_matrix(xp, M):
    """Matrix Forest Index, Eq. 15: ``S = (I + L)^{-1}``."""
    n = M.shape[0]
    d = M.sum(axis=1)
    L = xp.diag(d) - M
    I = _eye(xp, n, M.dtype)
    return xp.linalg.solve(I + L, I)


def bfs_distance_matrix(xp, A):
    """All-pairs geodesic distances via level-synchronous BFS.

    ``A`` is the dense 0/1 adjacency matrix (float dtype). Each BFS level
    is one boolean frontier matmul (``O(diameter)`` matmuls total, ideal
    for GPUs). Unreachable pairs get ``inf``; the diagonal is 0. Distances
    are small integers, exact in float32 and float64 alike.
    """
    n = A.shape[0]
    D = xp.full((n, n), xp.inf, dtype=A.dtype)
    if n == 0:
        return D
    ar = xp.arange(n)
    D[ar, ar] = 0.0
    visited = xp.eye(n, dtype=bool)
    frontier = visited.copy()
    level = 0
    while True:
        reached = (frontier.astype(A.dtype) @ A) > 0
        nxt = reached & ~visited
        if not bool(nxt.any()):
            break
        level += 1
        D[nxt] = level
        visited |= nxt
        frontier = nxt
    return D
