"""Hand-computed and cross-checked similarity expectations."""

import math

import networkx as nx
import numpy as np
import pytest

from akanda_method import similarity_scores


def path4():
    return nx.path_graph(4)  # 0-1-2-3


def cycle4():
    return nx.cycle_graph(4)  # 0-1-2-3-0


def triangle():
    G = nx.Graph()
    G.add_edges_from([(0, 1), (1, 2), (0, 2)])
    return G


def adjacency(G):
    # weight=None: binary adjacency -- the package treats graphs as simple
    # undirected and ignores edge weights (karate_club_graph carries some).
    nodes = list(G.nodes())
    M = nx.to_numpy_array(G, nodelist=nodes, weight=None)
    return M, {v: i for i, v in enumerate(nodes)}


# -- local measures, Eqs. 6-9 ------------------------------------------------


def test_common_neighbors_path4():
    s = similarity_scores(path4(), "cn")
    assert s == {(0, 2): 1.0, (0, 3): 0.0, (1, 3): 1.0}


def test_common_neighbors_triangle_explicit_pair():
    # Adjacent pair scored on request: Gamma(0) & Gamma(1) = {2}.
    s = similarity_scores(triangle(), "common_neighbors", pairs=[(0, 1)])
    assert s == {(0, 1): 1.0}


def test_jaccard_path4():
    # (0,2): {1} / {1,3} -> 1/2 ; (0,3): 0 ; (1,3): {2}/{0,2} -> 1/2.
    s = similarity_scores(path4(), "jaccard")
    assert s == pytest.approx({(0, 2): 0.5, (0, 3): 0.0, (1, 3): 0.5})


def test_jaccard_triangle_explicit_pair():
    # (0,1): {2} / {0,1,2} -> 1/3.
    s = similarity_scores(triangle(), "jc", pairs=[(0, 1)])
    assert s[(0, 1)] == pytest.approx(1 / 3)


def test_adamic_adar_path4():
    # (0,2): common neighbour 1 with degree 2 -> 1/log 2.
    s = similarity_scores(path4(), "aa")
    assert s[(0, 2)] == pytest.approx(1 / math.log(2))
    assert s[(0, 3)] == 0.0


def test_preferential_attachment_path4():
    s = similarity_scores(path4(), "pa")
    assert s == {(0, 2): 2.0, (0, 3): 1.0, (1, 3): 2.0}


# -- Katz, Eq. 10 ------------------------------------------------------------


def test_katz_matches_truncated_power_series():
    G = nx.karate_club_graph()
    beta = 0.05
    M, idx = adjacency(G)
    S = np.zeros_like(M)
    term = np.eye(M.shape[0])
    for _ in range(400):
        term = beta * (term @ M)
        S += term
    scores = similarity_scores(G, "katz", beta=beta)
    for (u, v), val in scores.items():
        assert val == pytest.approx(S[idx[u], idx[v]], abs=1e-10)


def test_katz_beta_validation():
    # lambda_max of P4 = 2 cos(pi/5) ~ 1.618 -> 1/lambda ~ 0.618.
    with pytest.raises(ValueError):
        similarity_scores(path4(), "katz", beta=0.7)


# -- Rooted PageRank ---------------------------------------------------------


def rpr_power_iteration(G, root, alpha, iters=3000):
    M, idx = adjacency(G)
    n = M.shape[0]
    d = M.sum(axis=1)
    P = np.divide(M, d[:, None], out=np.zeros_like(M), where=d[:, None] > 0)
    e = np.zeros(n)
    e[idx[root]] = 1.0
    x = e.copy()
    for _ in range(iters):
        x = alpha * e + (1 - alpha) * (P.T @ x)
    return x, idx


def test_rpr_matches_power_iteration():
    G = path4()
    alpha = 0.15
    pairs = [(0, 2), (0, 3), (1, 3)]
    scores = similarity_scores(G, "rpr", pairs=pairs, alpha=alpha)
    for u, v in pairs:
        xu, idx = rpr_power_iteration(G, u, alpha)
        xv, _ = rpr_power_iteration(G, v, alpha)
        expected = xu[idx[v]] + xv[idx[u]]
        assert scores[(u, v)] == pytest.approx(expected, abs=1e-9)


def test_rpr_symmetrised():
    s = similarity_scores(path4(), "rpr", pairs=[(0, 3), (3, 0)], alpha=0.25)
    assert s[(0, 3)] == pytest.approx(s[(3, 0)])


# -- commute times and Laplacian kernel --------------------------------------


def test_act_known_values_on_path():
    # s = 1 / effective resistance: R(0,2) = 2, R(0,3) = 3 on a unit path.
    s = similarity_scores(path4(), "act")
    assert s[(0, 2)] == pytest.approx(0.5)
    assert s[(0, 3)] == pytest.approx(1 / 3)


def test_act_symmetry():
    s = similarity_scores(path4(), "act", pairs=[(0, 3), (3, 0)])
    assert s[(0, 3)] == pytest.approx(s[(3, 0)])


def test_actn_on_regular_graph_is_half_act():
    # On a 2-regular graph the ACTN denominator is 2 * R_eff:
    # C4 opposite corners: R = 1 -> ACT = 1, ACTN = 1/2.
    act = similarity_scores(cycle4(), "act")
    actn = similarity_scores(cycle4(), "actn")
    assert act[(0, 2)] == pytest.approx(1.0)
    assert actn[(0, 2)] == pytest.approx(0.5)
    assert actn[(1, 3)] == pytest.approx(act[(1, 3)] / 2)


def test_act_actn_cross_component_pairs_score_zero():
    # Commute time across components is infinite -> s = 0. The raw
    # pseudoinverse formula would give 2.25 (act) / 1.125 (actn) here.
    G = nx.disjoint_union(nx.complete_graph(3), nx.complete_graph(3))
    for kind in ("act", "actn"):
        s = similarity_scores(G, kind, pairs=[(0, 3)])
        assert s[(0, 3)] == 0.0


def test_act_actn_connected_pairs_outrank_disconnected():
    # Regression: on Graph([(0,1),(1,2),(3,4)]) the unmasked formula gave
    # the cross-component pair (0,3) score 1.241 > same-component (0,2)
    # score 0.5, silently ranking impossible links first.
    G = nx.Graph([(0, 1), (1, 2), (3, 4)])
    for kind in ("act", "actn"):
        s = similarity_scores(G, kind)
        assert s[(0, 3)] == 0.0
        assert s[(0, 2)] > 0.0


def test_act_same_component_values_unchanged_by_other_components():
    # L+ is block-diagonal, so within-component effective resistances are
    # unaffected by a disjoint extra component.
    G = nx.path_graph(4)
    G.add_edge(10, 11)
    s = similarity_scores(G, "act", pairs=[(0, 2), (0, 3), (0, 10)])
    assert s[(0, 2)] == pytest.approx(0.5)
    assert s[(0, 3)] == pytest.approx(1 / 3)
    assert s[(0, 10)] == 0.0


def test_act_actn_isolated_nodes_score_zero():
    # An isolated node must never outrank pairs inside a component, and
    # two isolated nodes (all-zero L+ rows) score 0 as before.
    G = nx.path_graph(3)
    G.add_node("iso")
    I2 = nx.Graph()
    I2.add_nodes_from(["a", "b"])
    for kind in ("act", "actn"):
        s = similarity_scores(G, kind, pairs=[("iso", 0), ("iso", 1)])
        assert s == {("iso", 0): 0.0, ("iso", 1): 0.0}
        assert similarity_scores(I2, kind, pairs=[("a", "b")]) == {("a", "b"): 0.0}


def test_psinlap_matches_numpy_pinv_and_goes_negative():
    G = path4()
    M, idx = adjacency(G)
    L = np.diag(M.sum(axis=1)) - M
    Lp = np.linalg.pinv(L)
    s = similarity_scores(G, "psinlap")
    for (u, v), val in s.items():
        assert val == pytest.approx(Lp[idx[u], idx[v]], abs=1e-10)
    # Path endpoints are kernel-dissimilar: l+_03 < 0.
    assert s[(0, 3)] < 0


# -- LPI, LGI, MFI, Eqs. 13-15 ----------------------------------------------


def test_lpi_matches_direct_formula():
    G = path4()
    eps = 0.02
    M, idx = adjacency(G)
    S = M @ M + eps * (M @ M @ M)
    s = similarity_scores(G, "lpi", epsilon=eps)
    for (u, v), val in s.items():
        assert val == pytest.approx(S[idx[u], idx[v]], abs=1e-12)


def test_lgi_matches_direct_formula():
    G = nx.karate_club_graph()
    theta = 0.5
    M, idx = adjacency(G)
    n = M.shape[0]
    lam1 = np.linalg.eigvalsh(M)[-1]
    Binv = np.diag(1.0 / M.sum(axis=1))
    S = Binv @ np.linalg.inv(np.eye(n) - (theta / lam1) * M) @ Binv
    s = similarity_scores(G, "lgi", theta=theta)
    for (u, v), val in s.items():
        assert val == pytest.approx(S[idx[u], idx[v]], abs=1e-10)


def test_mfi_matches_direct_inverse():
    G = path4()
    M, idx = adjacency(G)
    L = np.diag(M.sum(axis=1)) - M
    S = np.linalg.inv(np.eye(4) + L)
    s = similarity_scores(G, "mfi")
    for (u, v), val in s.items():
        assert val == pytest.approx(S[idx[u], idx[v]], abs=1e-12)


def test_mfi_values_in_unit_interval():
    s = similarity_scores(nx.karate_club_graph(), "mfi")
    assert all(0.0 < v < 1.0 for v in s.values())


# -- shortest path -----------------------------------------------------------


def test_shortest_path_values():
    s = similarity_scores(path4(), "sp")
    assert s == {(0, 2): 2.0, (0, 3): 3.0, (1, 3): 2.0}


def test_shortest_path_disconnected_is_inf():
    G = nx.Graph()
    G.add_edge(0, 1)
    G.add_edge(2, 3)
    s = similarity_scores(G, "shortest_path", pairs=[(0, 2)])
    assert s[(0, 2)] == float("inf")


# -- interface ---------------------------------------------------------------


def test_default_pairs_are_nonadjacent():
    # 4-path: 6 pairs total, 3 edges -> 3 candidate pairs.
    s = similarity_scores(path4(), "cn")
    assert set(s) == {(0, 2), (0, 3), (1, 3)}


def test_barbell_common_neighbors():
    # barbell_graph(3, 0): two triangles {0,1,2}, {3,4,5} joined by (2,3).
    G = nx.barbell_graph(3, 0)
    s = similarity_scores(G, "cn")
    assert (0, 1) not in s  # edges are not candidate pairs
    assert s[(1, 4)] == 0.0  # opposite bells share nothing
    assert s[(2, 4)] == 1.0  # via node 3


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        similarity_scores(path4(), "simrank")


ALL_KINDS = [
    "cn", "jc", "aa", "pa", "katz", "rpr", "act", "actn",
    "psinlap", "lpi", "lgi", "mfi", "sp",
]


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_pair_with_unknown_node_raises_uniform_valueerror(kind):
    # Previously: bare KeyError for 12 kinds, NetworkXError for "pa", and
    # silent inf for "sp" with the unknown node in second position.
    with pytest.raises(ValueError, match="not in the graph"):
        similarity_scores(path4(), kind, pairs=[(0, 99)])
    with pytest.raises(ValueError, match="not in the graph"):
        similarity_scores(path4(), kind, pairs=[(99, 0)])


def test_params_on_parameterless_measure_raise():
    with pytest.raises(TypeError):
        similarity_scores(path4(), "cn", beta=0.1)
