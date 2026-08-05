"""Gravitational combination (Eq. 2-3) and ranking tests."""

import math

import networkx as nx
import pytest

from akanda_method import (
    akanda_score,
    centrality_scores,
    rank_links,
    similarity_scores,
)

CENTRALITIES = ["degree", "closeness", "betweenness"]
SIMILARITIES = [
    "common_neighbors",
    "jaccard",
    "adamic_adar",
    "preferential_attachment",
    "katz",
    "rpr",
    "act",
    "actn",
    "psinlap",
    "lpi",
    "lgi",
    "mfi",
    "shortest_path",
]


def path4():
    return nx.path_graph(4)


def cycle4():
    return nx.cycle_graph(4)


# -- Eq. 2 spot checks: Score = P1 * P2 * s^2 --------------------------------


def test_score_is_p1_p2_s_squared_dc_cn_path4():
    s = akanda_score(path4(), centrality="degree", similarity="cn")
    # (0,2): P = 1*2, s = 1 -> 2 ; (0,3): s = 0 -> 0 ; (1,3): P = 2*1, s = 1.
    assert s == pytest.approx({(0, 2): 2.0, (0, 3): 0.0, (1, 3): 2.0})


def test_score_is_p1_p2_s_squared_dc_jaccard_path4():
    s = akanda_score(path4(), centrality="dc", similarity="jc")
    # (0,2): 1*2 * (1/2)^2 = 0.5.
    assert s[(0, 2)] == pytest.approx(0.5)
    assert s[(0, 3)] == 0.0


def test_score_matches_components_for_all_centralities():
    G = nx.karate_club_graph()
    sim = similarity_scores(G, "mfi")
    for c in CENTRALITIES:
        pop = centrality_scores(G, c)
        scores = akanda_score(G, centrality=c, similarity="mfi")
        for (u, v), val in scores.items():
            expected = pop[u] * pop[v] * sim[(u, v)] ** 2
            assert val == pytest.approx(expected, rel=1e-12)


def test_shortest_path_used_directly_as_distance():
    s = akanda_score(path4(), centrality="degree", similarity="sp")
    # (0,2): 1*2 / 2^2 = 0.5 ; (0,3): 1*1 / 3^2 = 1/9 ; (1,3): 2*1 / 2^2.
    assert s == pytest.approx({(0, 2): 0.5, (0, 3): 1 / 9, (1, 3): 0.5})


def test_disconnected_pair_scores_zero_with_sp():
    G = nx.Graph()
    G.add_edges_from([(0, 1), (2, 3)])
    s = akanda_score(G, centrality="degree", similarity="sp", pairs=[(0, 2)])
    assert s[(0, 2)] == 0.0


def test_zero_similarity_scores_zero():
    s = akanda_score(path4(), centrality="degree", similarity="cn")
    assert s[(0, 3)] == 0.0


def test_psinlap_uses_signed_square():
    # Negative kernel entries must rank below zero, not be promoted by ^2.
    G = path4()
    sim = similarity_scores(G, "psinlap")
    pop = centrality_scores(G, "degree")
    scores = akanda_score(G, centrality="degree", similarity="psinlap")
    assert sim[(0, 3)] < 0
    assert scores[(0, 3)] < 0
    for (u, v), val in scores.items():
        s = sim[(u, v)]
        assert val == pytest.approx(pop[u] * pop[v] * s * abs(s), rel=1e-12)


# -- standalone similarity predictor (centrality=None) -----------------------


def test_centrality_none_returns_similarity():
    G = nx.karate_club_graph()
    assert akanda_score(G, centrality=None, similarity="cn") == similarity_scores(
        G, "cn"
    )
    mfi_direct = similarity_scores(G, "mfi")
    mfi_model = akanda_score(G, centrality=None, similarity="mfi")
    for p, v in mfi_model.items():
        assert v == pytest.approx(mfi_direct[p])


def test_centrality_none_shortest_path_prefers_near_pairs():
    s = akanda_score(path4(), centrality=None, similarity="sp")
    # 1/d^2 so nearer pairs rank first.
    assert s[(0, 2)] == pytest.approx(1 / 4)
    assert s[(0, 3)] == pytest.approx(1 / 9)
    assert s[(0, 2)] > s[(0, 3)]


# -- gravitational constant --------------------------------------------------


def test_float_G_scales_scores():
    base = akanda_score(path4(), centrality="degree", similarity="cn")
    doubled = akanda_score(
        path4(), centrality="degree", similarity="cn", gravitational_constant=2.0
    )
    for p in base:
        assert doubled[p] == pytest.approx(2.0 * base[p])


@pytest.mark.parametrize("sim", ["cn", "mfi", "act"])
def test_normalized_G_max_is_one_on_symmetric_graph(sim):
    # On C4 every candidate pair has identical P and D, so Eq. 3 puts
    # every (hence the max) score at exactly 1.0.
    s = akanda_score(
        cycle4(), centrality="degree", similarity=sim,
        gravitational_constant="normalized",
    )
    assert max(s.values()) == pytest.approx(1.0)


def test_normalized_G_bounds_scores_by_one_on_karate():
    s = akanda_score(
        nx.karate_club_graph(),
        centrality="degree",
        similarity="mfi",
        gravitational_constant="normalized",
    )
    vals = list(s.values())
    assert max(vals) <= 1.0 + 1e-9
    assert max(vals) > 0.0
    assert min(vals) >= 0.0


def test_normalized_G_preserves_ranking():
    G = nx.karate_club_graph()
    a = akanda_score(G, "degree", "mfi")
    b = akanda_score(G, "degree", "mfi", gravitational_constant="normalized")
    ra = [p for p, _ in rank_links(a)]
    rb = [p for p, _ in rank_links(b)]
    assert ra == rb


def test_normalized_G_standalone_max_is_one():
    s = akanda_score(
        nx.karate_club_graph(),
        centrality=None,
        similarity="mfi",
        gravitational_constant="normalized",
    )
    assert max(s.values()) == pytest.approx(1.0)


# -- interface ---------------------------------------------------------------


def test_pairs_argument_restricts_output():
    s = akanda_score(path4(), pairs=[(0, 2)])
    assert set(s) == {(0, 2)}


def test_pair_with_unknown_node_raises_valueerror():
    with pytest.raises(ValueError, match="not in the graph"):
        akanda_score(path4(), pairs=[(0, 99)])


def test_act_on_disconnected_graph_ranks_connected_pairs_first():
    # Regression: cross-component pairs used to take ALL top-4 rank
    # positions here via the block-diagonal L+; they must score 0.
    G = nx.Graph([(0, 1), (1, 2), (3, 4)])
    scores = akanda_score(G, centrality="degree", similarity="act")
    for p in [(0, 3), (0, 4), (1, 3), (1, 4), (2, 3), (2, 4)]:
        assert scores[p] == 0.0
    assert scores[(0, 2)] > 0.0
    assert rank_links(scores)[0][0] == (0, 2)


def test_rank_links_sorted_descending():
    scores = {("a", "b"): 0.1, ("a", "c"): 2.0, ("b", "c"): 1.0}
    ranked = rank_links(scores)
    assert ranked == [(("a", "c"), 2.0), (("b", "c"), 1.0), (("a", "b"), 0.1)]


def test_default_pairs_are_nonadjacent_pairs():
    G = path4()
    s = akanda_score(G)
    assert set(s) == {(0, 2), (0, 3), (1, 3)}


# -- karate-club smoke test: every similarity x every centrality --------------


@pytest.mark.parametrize("sim", SIMILARITIES)
@pytest.mark.parametrize("cent", CENTRALITIES + [None])
def test_karate_smoke(cent, sim):
    G = nx.karate_club_graph()
    scores = akanda_score(G, centrality=cent, similarity=sim)
    assert len(scores) == 34 * 33 // 2 - 78
    vals = list(scores.values())
    assert all(math.isfinite(v) for v in vals)
    assert max(vals) > min(vals)  # non-constant
