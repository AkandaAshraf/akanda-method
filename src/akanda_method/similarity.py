"""Node-pair similarity measures inverted as "distance" in the model.

Section 4.2 of Wahid-Ul-Ashraf, Budka & Musial (Physica A 523, 2019),
Eqs. 6-15. Notation (matching ``docs/METHOD.md``): ``Gamma(v)`` is the
neighbour set of ``v``, ``M`` the adjacency matrix, ``B`` the diagonal
degree matrix, ``L = B - M`` the graph Laplacian, ``L+`` its Moore-Penrose
pseudoinverse and ``I`` the identity.

All matrix measures use dense numpy linear algebra (solves or ``pinv``,
never a per-pair inversion); the paper's graphs are <= ~10k nodes.
"""

import math

import networkx as nx
import numpy as np

from ._util import node_index, nonadjacent_pairs, simple_graph

_EPS = 1e-12

_ALIASES = {
    "common_neighbors": "common_neighbors",
    "cn": "common_neighbors",
    "jaccard": "jaccard",
    "jc": "jaccard",
    "adamic_adar": "adamic_adar",
    "aa": "adamic_adar",
    "preferential_attachment": "preferential_attachment",
    "pa": "preferential_attachment",
    "katz": "katz",
    "rpr": "rpr",
    "act": "act",
    "actn": "actn",
    "psinlap": "psinlap",
    "lpi": "lpi",
    "lgi": "lgi",
    "mfi": "mfi",
    "shortest_path": "shortest_path",
    "sp": "shortest_path",
}


def canonical_kind(kind):
    """Resolve a similarity kind or alias to its canonical name."""
    try:
        return _ALIASES[kind.lower()]
    except (KeyError, AttributeError):
        raise ValueError(
            f"unknown similarity kind {kind!r}; expected one of "
            f"{sorted(set(_ALIASES))}"
        ) from None


# ---------------------------------------------------------------------------
# Local (neighbourhood) measures, Eqs. 6-9
# ---------------------------------------------------------------------------


def _common_neighbors(H, pairs):
    """Common Neighbours (CN), Eq. 6: ``s = |Gamma(vi) & Gamma(vj)|``."""
    return {
        (u, v): float(len(set(H[u]) & set(H[v]))) for u, v in pairs
    }


def _jaccard(H, pairs):
    """Jaccard's Coefficient (JC), Eq. 7:
    ``s = |Gamma(vi) & Gamma(vj)| / |Gamma(vi) | Gamma(vj)|`` (0 if the
    union is empty)."""
    out = {}
    for u, v in pairs:
        gu, gv = set(H[u]), set(H[v])
        union = gu | gv
        out[(u, v)] = float(len(gu & gv)) / len(union) if union else 0.0
    return out


def _adamic_adar(H, pairs):
    """AdamicAdar (AA), Eq. 8:
    ``s = sum_{vk in Gamma(vi) & Gamma(vj)} 1 / log |Gamma(vk)|``.

    In a simple graph a common neighbour has degree >= 2, so the logarithm
    is always positive.
    """
    out = {}
    for u, v in pairs:
        out[(u, v)] = float(
            sum(1.0 / math.log(H.degree(k)) for k in set(H[u]) & set(H[v]))
        )
    return out


def _preferential_attachment(H, pairs):
    """Preferential Attachment (PA), Eq. 9:
    ``s = |Gamma(vi)| * |Gamma(vj)|`` (used standalone in the paper, not
    inverted as a distance)."""
    return {(u, v): float(H.degree(u) * H.degree(v)) for u, v in pairs}


# ---------------------------------------------------------------------------
# Matrix / global measures, Eqs. 10-15
# ---------------------------------------------------------------------------


def _adjacency(H):
    nodes, idx = node_index(H)
    M = nx.to_numpy_array(H, nodelist=nodes, dtype=float)
    return M, idx


def _from_matrix(S, idx, pairs):
    """Extract per-pair scores from a symmetric score matrix."""
    return {(u, v): float(S[idx[u], idx[v]]) for u, v in pairs}


def _lambda_max(M):
    """Largest eigenvalue of the (symmetric) adjacency matrix."""
    if M.size == 0:
        return 0.0
    return float(np.linalg.eigvalsh(M)[-1])


def _katz(H, pairs, beta=0.001):
    """Katz index, Eq. 10.

    ``S = beta*M + beta^2*M^2 + ... = (I - beta*M)^{-1} - I``, which
    converges only for ``beta < 1 / lambda_max(M)``. The paper used three
    beta values per dataset, e.g. {0.001, 0.0005, 0.00005}.

    Raises
    ------
    ValueError
        If ``beta >= 1 / lambda_max(M)`` (the series diverges).
    """
    M, idx = _adjacency(H)
    lam = _lambda_max(M)
    if lam > 0 and beta >= 1.0 / lam:
        raise ValueError(
            f"Katz beta={beta} must be < 1/lambda_max = {1.0 / lam:.6g}"
        )
    n = M.shape[0]
    I = np.eye(n)
    S = np.linalg.solve(I - beta * M, I) - I
    return _from_matrix(S, idx, pairs)


def _rpr(H, pairs, alpha=0.15):
    """Rooted PageRank (RPR).

    Random walk rooted at ``vi`` that returns to the root with probability
    ``alpha`` at each step and moves to a uniformly random neighbour with
    probability ``1 - alpha``; ``rpr_i(j)`` is the stationary probability
    of ``vj``. For undirected graphs the symmetrised score
    ``s(vi, vj) = rpr_i(j) + rpr_j(i)`` is used. The paper used
    ``alpha in {0.15, 0.25}``.

    All roots are solved at once via a dense linear solve of
    ``(I - (1-alpha) P^T) X = alpha I`` where ``P`` is the row-stochastic
    transition matrix (rows of isolated nodes are zero; their walk mass
    simply decays, which only affects a constant factor of the ranking).
    """
    M, idx = _adjacency(H)
    n = M.shape[0]
    if n == 0:
        return {}
    d = M.sum(axis=1)
    P = np.divide(M, d[:, None], out=np.zeros_like(M), where=d[:, None] > 0)
    X = np.linalg.solve(np.eye(n) - (1.0 - alpha) * P.T, alpha * np.eye(n))
    # X[:, i] is the stationary vector rooted at node i, so
    # rpr_i(j) + rpr_j(i) = X[j, i] + X[i, j].
    S = X + X.T
    return _from_matrix(S, idx, pairs)


def _laplacian_pinv(H):
    M, idx = _adjacency(H)
    d = M.sum(axis=1)
    L = np.diag(d) - M
    Lp = np.linalg.pinv(L, hermitian=True)
    return Lp, d, idx


def _component_mask(H, idx):
    """Boolean matrix, ``True`` where two nodes share a connected component.

    On a disconnected graph ``L+`` is block-diagonal (``l+_ij = 0`` across
    components), so the commute-time formulas would assign cross-component
    pairs a spurious *finite* similarity even though their true commute
    time is infinite. The mask lets ACT/ACTN zero those pairs out.
    """
    labels = np.empty(len(idx), dtype=np.intp)
    for c, comp in enumerate(nx.connected_components(H)):
        for v in comp:
            labels[idx[v]] = c
    return labels[:, None] == labels[None, :]


def _act(H, pairs):
    """Average Commute Time (ACT), Eqs. 11-12.

    Via the Laplacian pseudoinverse (constant volume factor dropped --
    ranking only): ``s(vi, vj) = 1 / (l+_ii + l+_jj - 2 l+_ij)``, the
    reciprocal of the effective resistance. Pairs in different connected
    components have infinite commute time and score 0 (the raw formula
    would give them a spurious finite value, since ``L+`` of a
    disconnected Laplacian is block-diagonal); non-positive denominators
    (the diagonal) also score 0.
    """
    Lp, _, idx = _laplacian_pinv(H)
    diag = np.diag(Lp)
    R = diag[:, None] + diag[None, :] - 2.0 * Lp
    with np.errstate(divide="ignore"):
        S = np.where(R > _EPS, 1.0 / np.where(R > _EPS, R, 1.0), 0.0)
    S = np.where(_component_mask(H, idx), S, 0.0)
    return _from_matrix(S, idx, pairs)


def _actn(H, pairs):
    """Average Commute Time Normalised (ACTN).

    Liben-Nowell & Kleinberg's commute time normalised by the stationary
    distribution ``pi = d / vol(G)``. With hitting time
    ``H(i,j) = vol(G) * (l+_jj - l+_ij)``:

        s(vi, vj) = 1 / (H(i,j) pi_j + H(j,i) pi_i)
                  = 1 / (d_i (l+_ii - l+_ij) + d_j (l+_jj - l+_ij)),

    the ``vol`` factors cancelling. Pairs in different connected
    components (infinite commute time) and non-positive denominators
    score 0.
    """
    Lp, d, idx = _laplacian_pinv(H)
    diag = np.diag(Lp)
    denom = d[:, None] * (diag[:, None] - Lp) + d[None, :] * (diag[None, :] - Lp)
    S = np.where(denom > _EPS, 1.0 / np.where(denom > _EPS, denom, 1.0), 0.0)
    S = np.where(_component_mask(H, idx), S, 0.0)
    return _from_matrix(S, idx, pairs)


def _psinlap(H, pairs):
    """Pseudoinverse of the Laplacian (PsInLap): ``s(vi, vj) = l+_ij``.

    ``L+`` is a graph kernel; off-diagonal entries can be *negative*
    (kernel-dissimilar pairs). The negative sign is kept as-is: when this
    measure is combined in the gravitational model, the signed square
    ``s * |s|`` is used in place of ``s^2`` so that negative-kernel pairs
    rank below every zero- or positive-similarity pair (see
    :func:`akanda_method.akanda_score`).
    """
    Lp, _, idx = _laplacian_pinv(H)
    return _from_matrix(Lp, idx, pairs)


def _lpi(H, pairs, epsilon=0.01):
    """Local Path Index (LPI), Eq. 13: ``S = M^2 + epsilon * M^3``,
    ``epsilon in {0.01, 0.02}`` in the paper."""
    M, idx = _adjacency(H)
    M2 = M @ M
    S = M2 + epsilon * (M2 @ M)
    return _from_matrix(S, idx, pairs)


def _lgi(H, pairs, theta=0.5):
    """Leicht-Holme-Newman Global Index (LGI), Eq. 14.

    ``S = B^{-1} (I - (theta/lambda1) M)^{-1} B^{-1}`` with ``lambda1`` the
    largest eigenvalue of ``M``; the paper used ``theta in {0.5, 0.7}``.
    Isolated nodes (degree 0) take 0 in place of ``1/degree``; an empty
    graph (``lambda1 = 0``) scores every pair 0.
    """
    M, idx = _adjacency(H)
    n = M.shape[0]
    lam1 = _lambda_max(M)
    if lam1 <= _EPS:
        return {p: 0.0 for p in pairs}
    d = M.sum(axis=1)
    K = np.linalg.solve(np.eye(n) - (theta / lam1) * M, np.eye(n))
    binv = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0)
    S = binv[:, None] * K * binv[None, :]
    return _from_matrix(S, idx, pairs)


def _mfi(H, pairs):
    """Matrix Forest Index (MFI), Eq. 15: ``S = (I + L)^{-1}``."""
    M, idx = _adjacency(H)
    n = M.shape[0]
    d = M.sum(axis=1)
    L = np.diag(d) - M
    S = np.linalg.solve(np.eye(n) + L, np.eye(n))
    return _from_matrix(S, idx, pairs)


def _shortest_path(H, pairs):
    """Shortest path (SP): geodesic distance ``d(vi, vj)``.

    Unlike the other measures this is a *distance*, used directly as ``D``
    in the gravitational model (not inverted). Disconnected pairs get
    ``inf`` (their model score is 0).
    """
    out = {}
    sources = {u for u, _ in pairs} | {v for _, v in pairs}
    lengths = {
        s: nx.single_source_shortest_path_length(H, s)
        for s in sources
        if s in H
    }
    for u, v in pairs:
        out[(u, v)] = float(lengths[u].get(v, float("inf")))
    return out


_LOCAL = {
    "common_neighbors": _common_neighbors,
    "jaccard": _jaccard,
    "adamic_adar": _adamic_adar,
    "preferential_attachment": _preferential_attachment,
    "act": _act,
    "actn": _actn,
    "psinlap": _psinlap,
    "mfi": _mfi,
    "shortest_path": _shortest_path,
}

_PARAMETRIC = {
    "katz": _katz,
    "rpr": _rpr,
    "lpi": _lpi,
    "lgi": _lgi,
}


def similarity_scores(G, kind, pairs=None, **params):
    """Compute a node-pair similarity (Section 4.2, Eqs. 6-15) for ``G``.

    Parameters
    ----------
    G : networkx graph
        Input graph; treated as simple undirected (multi-edges collapsed,
        self-loops ignored).
    kind : str
        One of (canonical name / alias): ``"common_neighbors"``/``"cn"``,
        ``"jaccard"``/``"jc"``, ``"adamic_adar"``/``"aa"``,
        ``"preferential_attachment"``/``"pa"``, ``"katz"``, ``"rpr"``,
        ``"act"``, ``"actn"``, ``"psinlap"``, ``"lpi"``, ``"lgi"``,
        ``"mfi"``, ``"shortest_path"``/``"sp"``.
    pairs : iterable of tuple, optional
        Node pairs to score. ``None`` (default) scores every non-adjacent
        pair of distinct nodes. Every node must be present in ``G``
        (``ValueError`` otherwise). Keys of the result preserve the given
        tuple order; every measure is symmetric.
    **params
        Measure parameters (canonical names): ``beta`` for Katz
        (default 0.001; must satisfy ``beta < 1/lambda_max`` or
        ``ValueError`` is raised), ``alpha`` for RPR (default 0.15),
        ``epsilon`` for LPI (default 0.01), ``theta`` for LGI
        (default 0.5). Parameters for other measures raise ``TypeError``.

    Returns
    -------
    dict
        Mapping ``(u, v) -> float``. Note that for ``"shortest_path"`` the
        value is a *distance* (``inf`` for disconnected pairs), not a
        similarity, and for ``"psinlap"`` values may be negative.

    Raises
    ------
    ValueError
        If ``kind`` is unknown, a pair contains a node absent from ``G``,
        or the Katz ``beta`` is out of range.
    """
    H = simple_graph(G)
    kind = canonical_kind(kind)
    if pairs is None:
        pairs = nonadjacent_pairs(H)
    else:
        pairs = [(u, v) for u, v in pairs]
        for u, v in pairs:
            if u not in H:
                raise ValueError(f"pair node {u!r} is not in the graph")
            if v not in H:
                raise ValueError(f"pair node {v!r} is not in the graph")
    if kind in _PARAMETRIC:
        return _PARAMETRIC[kind](H, pairs, **params)
    if params:
        raise TypeError(
            f"similarity kind {kind!r} takes no parameters, got "
            f"{sorted(params)}"
        )
    return _LOCAL[kind](H, pairs)
