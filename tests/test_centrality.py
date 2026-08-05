"""Hand-computed centrality expectations on tiny graphs."""

import networkx as nx
import pytest

from akanda_method import centrality_scores


def triangle():
    G = nx.Graph()
    G.add_edges_from([(0, 1), (1, 2), (0, 2)])
    return G


def path4():
    return nx.path_graph(4)  # 0-1-2-3


def test_degree_triangle():
    assert centrality_scores(triangle(), "degree") == {0: 2.0, 1: 2.0, 2: 2.0}


def test_degree_path4():
    assert centrality_scores(path4(), "degree") == {0: 1.0, 1: 2.0, 2: 2.0, 3: 1.0}


def test_degree_is_raw_not_normalised():
    # Star with 4 leaves: hub degree 4, not 1.0.
    G = nx.star_graph(4)
    assert centrality_scores(G, "dc")[0] == 4.0


def test_closeness_triangle():
    # Each node: distances 1 + 1 = 2 -> CC = 1/2.
    cc = centrality_scores(triangle(), "closeness")
    assert cc == pytest.approx({0: 0.5, 1: 0.5, 2: 0.5})


def test_closeness_path4():
    # Node 0: 1+2+3 = 6; node 1: 1+1+2 = 4.
    cc = centrality_scores(path4(), "closeness")
    assert cc == pytest.approx({0: 1 / 6, 1: 1 / 4, 2: 1 / 4, 3: 1 / 6})


def test_closeness_disconnected_substitutes_V():
    # Eq. 4 with the igraph convention: unreachable pairs count |V|.
    # Nodes {0,1,2,3}, single edge (0,1): CC(0) = 1/(1 + 4 + 4) = 1/9.
    G = nx.Graph()
    G.add_nodes_from([0, 1, 2, 3])
    G.add_edge(0, 1)
    cc = centrality_scores(G, "cc")
    assert cc[0] == pytest.approx(1 / 9)
    assert cc[1] == pytest.approx(1 / 9)
    # Isolated node 2: all 3 others unreachable -> 1/(3*4) = 1/12.
    assert cc[2] == pytest.approx(1 / 12)


def test_betweenness_path4():
    # Unnormalised: node 1 lies on shortest paths (0,2) and (0,3) -> 2.
    bc = centrality_scores(path4(), "betweenness")
    assert bc == pytest.approx({0: 0.0, 1: 2.0, 2: 2.0, 3: 0.0})


def test_betweenness_triangle_zero():
    bc = centrality_scores(triangle(), "bc")
    assert bc == pytest.approx({0: 0.0, 1: 0.0, 2: 0.0})


def test_aliases_agree():
    G = nx.karate_club_graph()
    for a, b in [("degree", "dc"), ("closeness", "cc"), ("betweenness", "bc")]:
        assert centrality_scores(G, a) == centrality_scores(G, b)


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        centrality_scores(triangle(), "eigenvector")


def test_multigraph_and_selfloops_collapsed():
    G = nx.MultiGraph()
    G.add_edges_from([(0, 1), (0, 1), (1, 1), (1, 2)])
    dc = centrality_scores(G, "degree")
    # Multi-edge collapsed, self-loop dropped: degrees 1, 2, 1.
    assert dc == {0: 1.0, 1: 2.0, 2: 1.0}


def test_arbitrary_node_labels():
    G = nx.Graph()
    G.add_edges_from([("a", "b"), ("b", ("t", 1))])
    dc = centrality_scores(G, "degree")
    assert dc["b"] == 2.0 and dc["a"] == 1.0 and dc[("t", 1)] == 1.0
