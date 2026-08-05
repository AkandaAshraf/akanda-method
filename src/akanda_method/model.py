"""The gravitational combination model (Eqs. 1-3 of the paper).

Newton's law of universal gravitation ``F = G m1 m2 / r^2`` (Eq. 1) mapped
onto link prediction (Eq. 2):

    Score(vi, vj) = G * P(vi) * P(vj) / D(vi, vj)^2

with a vertex centrality ``P`` as mass and a node-pair dissimilarity ``D``
as distance -- either the geodesic distance (shortest path) or the inverse
of a similarity score, ``D = 1/s``.
"""

from .centrality import centrality_scores
from .similarity import canonical_kind, similarity_scores
from ._util import nonadjacent_pairs, simple_graph

_INF = float("inf")


def _inverse_square_distance(s, is_distance):
    """``1 / D^2`` for one pair.

    For similarity measures ``D = 1/s`` so ``1/D^2`` is the *signed* square
    ``s * |s|``: measures that can be negative (PsInLap) keep their sign, so
    kernel-dissimilar pairs rank below every zero-similarity pair. ``s = 0``
    means ``D = inf`` and contributes 0. For distance measures (shortest
    path) ``1/D^2 = 1/d^2``; ``d = inf`` (disconnected) contributes 0 and
    ``d = 0`` (should not occur for distinct non-adjacent nodes) yields
    ``inf`` per the spec's edge-case contract.
    """
    if is_distance:
        if s == _INF:
            return 0.0
        if s == 0.0:
            return _INF
        return 1.0 / (s * s)
    return s * abs(s)


def _normalized_G(pop, inv_d2):
    """Gravitational constant of Eq. 3, scaling scores into [0, 1]:

        G = min_{(i,j), i != j} D(vi, vj)^2 / (max_i P(vi) * max_{j != i} P(vj))

    ``min D^2`` is taken over the scored pairs with a positive finite
    ``D^2`` (i.e. ``s > 0``, or a finite geodesic distance); the mass
    denominator is the product of the two largest centrality values.
    Falls back to ``G = 1`` when either term is undefined (e.g. all
    similarities are 0, or fewer than two nodes).
    """
    finite_inv = [x for x in inv_d2.values() if 0.0 < x < _INF]
    if not finite_inv:
        return 1.0
    min_d2 = 1.0 / max(finite_inv)
    top = sorted(pop.values(), reverse=True)[:2]
    if len(top) < 2 or top[0] * top[1] <= 0.0:
        return 1.0
    return min_d2 / (top[0] * top[1])


def akanda_score(
    G,
    centrality="degree",
    similarity="mfi",
    pairs=None,
    gravitational_constant=1.0,
    **params,
):
    """Gravitational link-prediction score (Eq. 2) for node pairs of ``G``.

    ``Score(vi, vj) = G * P(vi) * P(vj) / D(vi, vj)^2`` where ``P`` is a
    vertex centrality (mass) and ``D`` a dissimilarity (distance): the
    geodesic distance for ``similarity="shortest_path"``, otherwise the
    inverse ``1/s`` of the chosen similarity measure, giving
    ``Score = G * P(vi) * P(vj) * s^2`` (the paper's ``DC1*DC2*MFI^2``
    naming, Section 4.4).

    Parameters
    ----------
    G : networkx graph
        Input graph; treated as simple undirected (multi-edges collapsed,
        self-loops ignored).
    centrality : str or None
        ``"degree"``/``"dc"``, ``"closeness"``/``"cc"`` or
        ``"betweenness"``/``"bc"`` (see
        :func:`akanda_method.centrality_scores`). ``None`` gives the
        standalone similarity predictor ``Score = s`` (for
        ``"shortest_path"``, which is a distance, ``Score = 1/d^2`` so
        that near pairs rank first).
    similarity : str
        Similarity kind (see :func:`akanda_method.similarity_scores`).
        ``"shortest_path"``/``"sp"`` uses the geodesic distance directly
        as ``D``.
    pairs : iterable of tuple, optional
        Node pairs to score; ``None`` (default) means all non-adjacent
        pairs of distinct nodes -- the paper's candidate set. Every node
        must be present in ``G`` (``ValueError`` otherwise).
    gravitational_constant : float or "normalized"
        ``G`` of Eq. 2. A float scales every score (the paper takes
        ``G = 1``: only the ranking matters). ``"normalized"`` applies
        Eq. 3, scaling scores into ``[0, 1]``.
    **params
        Forwarded to the similarity measure (``beta``, ``alpha``,
        ``epsilon``, ``theta``).

    Returns
    -------
    dict
        Mapping ``(u, v) -> float`` score.

    Notes
    -----
    Signed-square convention: for measures that can be negative (PsInLap),
    ``s * |s|`` replaces ``s^2`` in the score so that dissimilar
    (negative-kernel) pairs rank *below* zero rather than being promoted
    by squaring. ``s = 0`` always scores 0.0.
    """
    H = simple_graph(G)
    if pairs is None:
        pairs = nonadjacent_pairs(H)
    else:
        pairs = [(u, v) for u, v in pairs]
    kind = canonical_kind(similarity)
    is_distance = kind == "shortest_path"
    sim = similarity_scores(H, kind, pairs=pairs, **params)

    if centrality is None:
        if is_distance:
            raw = {p: _inverse_square_distance(sim[p], True) for p in pairs}
        else:
            raw = {p: sim[p] for p in pairs}
        if gravitational_constant == "normalized":
            peak = max((abs(x) for x in raw.values() if x != _INF), default=0.0)
            g = 1.0 / peak if peak > 0 else 1.0
        else:
            g = float(gravitational_constant)
        return {p: g * x for p, x in raw.items()}

    pop = centrality_scores(H, centrality)
    inv_d2 = {p: _inverse_square_distance(sim[p], is_distance) for p in pairs}
    if gravitational_constant == "normalized":
        g = _normalized_G(pop, inv_d2)
    else:
        g = float(gravitational_constant)
    return {(u, v): g * pop[u] * pop[v] * inv_d2[(u, v)] for u, v in pairs}


def rank_links(scores):
    """Rank scored pairs, best first.

    Parameters
    ----------
    scores : dict
        Mapping ``(u, v) -> float`` as returned by
        :func:`akanda_score` or :func:`akanda_method.similarity_scores`.

    Returns
    -------
    list of tuple
        ``[((u, v), score), ...]`` sorted by descending score (ties keep
        the dict's insertion order -- the predicted ranked list of links).
    """
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
