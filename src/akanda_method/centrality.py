"""Vertex centralities used as "mass" in the gravitational model.

Section 4.1 of Wahid-Ul-Ashraf, Budka & Musial (Physica A 523, 2019):
Degree Centrality (DC), Closeness Centrality (CC, Eq. 4) and Betweenness
Centrality (BC, Eq. 5). Any positive scaling of a centrality leaves the
final ranking unchanged, so raw (unnormalised) values are used throughout.
"""

import networkx as nx

from ._util import simple_graph

_ALIASES = {
    "degree": "degree",
    "dc": "degree",
    "closeness": "closeness",
    "cc": "closeness",
    "betweenness": "betweenness",
    "bc": "betweenness",
}


def _canonical(kind):
    try:
        return _ALIASES[kind.lower()]
    except (KeyError, AttributeError):
        raise ValueError(
            f"unknown centrality kind {kind!r}; expected one of "
            f"{sorted(set(_ALIASES))}"
        ) from None


def _closeness(H):
    """Closeness centrality, Eq. 4 of the paper.

    ``CC(vi) = 1 / sum_{n != i} d(vi, vn)`` with the igraph convention cited
    in the paper: if no path exists between two vertices, the total number of
    vertices ``|V|`` is used in place of the path length.
    """
    n = H.number_of_nodes()
    cc = {}
    for v in H:
        lengths = nx.single_source_shortest_path_length(H, v)
        total = sum(lengths.values())  # d(v, v) = 0 contributes nothing
        total += (n - len(lengths)) * n  # |V| substitute for unreachable
        cc[v] = 1.0 / total if total > 0 else 0.0
    return cc


def centrality_scores(G, kind):
    """Compute a vertex centrality for every node of ``G``.

    Parameters
    ----------
    G : networkx graph
        Input graph; treated as simple undirected (multi-edges collapsed,
        self-loops ignored).
    kind : str
        ``"degree"``/``"dc"`` -- raw degree (number of incident edges,
        not normalised);
        ``"closeness"``/``"cc"`` -- Eq. 4, ``1 / sum of geodesic distances``,
        with ``|V|`` substituted for the distance of disconnected pairs;
        ``"betweenness"``/``"bc"`` -- Eq. 5, unnormalised sum of the
        fractions of shortest paths passing through the vertex.

    Returns
    -------
    dict
        Mapping ``node -> float`` centrality value.

    Raises
    ------
    ValueError
        If ``kind`` is not recognised.
    """
    H = simple_graph(G)
    kind = _canonical(kind)
    if kind == "degree":
        return {v: float(d) for v, d in H.degree()}
    if kind == "closeness":
        return _closeness(H)
    # betweenness
    return {
        v: float(b)
        for v, b in nx.betweenness_centrality(H, normalized=False).items()
    }
