"""Shared helpers for the akanda_method package."""

from itertools import combinations

import networkx as nx


def simple_graph(G):
    """Return a simple undirected copy of ``G``.

    Multi-edges are collapsed and self-loops discarded, matching the
    "single snapshot topology" usage of the paper (Section 4; datasets
    ``hypertext`` and ``MITContact`` contain multi-edges that are ignored).
    Node labels are preserved as-is (arbitrary hashables).

    Parameters
    ----------
    G : networkx graph
        Any networkx graph type (Graph, DiGraph, MultiGraph, MultiDiGraph).

    Returns
    -------
    networkx.Graph
        Simple undirected graph with the same node set.
    """
    H = nx.Graph()
    H.add_nodes_from(G.nodes())
    H.add_edges_from((u, v) for u, v in G.edges() if u != v)
    return H


def nonadjacent_pairs(H):
    """All unordered pairs of distinct nodes of ``H`` that are not edges.

    These are the candidate pairs of the paper's protocol (Section 4.3):
    ``|V|(|V|-1)/2 - |E|`` pairs in total.

    Parameters
    ----------
    H : networkx.Graph
        Simple undirected graph.

    Returns
    -------
    list of tuple
        Node pairs ``(u, v)`` in the node iteration order of ``H``.
    """
    return [(u, v) for u, v in combinations(H.nodes(), 2) if not H.has_edge(u, v)]


def node_index(H):
    """Node list and node -> row-index mapping for matrix computations.

    Never assumes labels are ``0..n-1``.
    """
    nodes = list(H.nodes())
    return nodes, {v: i for i, v in enumerate(nodes)}
