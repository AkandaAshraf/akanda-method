"""Splitting and AUC-PR evaluation tests (paper protocol, Sections 4.3-5)."""

import dataclasses

import networkx as nx
import pytest

from akanda_method import (
    EvaluationResult,
    evaluate,
    holdout_split,
    temporal_split,
)


# -- temporal_split ----------------------------------------------------------


def test_temporal_split_by_ratio():
    edges = [(2, 3, 30), (0, 1, 10), (3, 4, 40), (1, 2, 20)]  # unsorted input
    train_G, test = temporal_split(edges, ratio=0.5)
    assert sorted(map(tuple, map(sorted, train_G.edges()))) == [(0, 1), (1, 2)]
    assert test == [(2, 3), (3, 4)]


def test_temporal_split_by_threshold():
    edges = [(0, 1, 10), (1, 2, 20), (2, 3, 30), (3, 4, 40)]
    train_G, test = temporal_split(edges, t_split=20)
    assert train_G.number_of_edges() == 2  # timestamps <= 20
    assert test == [(2, 3), (3, 4)]


def test_temporal_split_dedupes_and_drops_selfloops():
    edges = [(0, 1, 1), (1, 2, 2), (2, 3, 3), (3, 2, 4), (4, 4, 5)]
    _, test = temporal_split(edges, ratio=0.4)
    # test part: (2,3), (3,2) duplicate, (4,4) self-loop.
    assert test == [(2, 3)]


def test_temporal_split_ratio_counts():
    edges = [(i, i + 1, i) for i in range(10)]
    train_G, test = temporal_split(edges, ratio=0.7)
    assert train_G.number_of_edges() == 7
    assert len(test) == 3


# -- holdout_split -----------------------------------------------------------


def test_holdout_split_counts_and_nodes():
    G = nx.karate_club_graph()  # 34 nodes, 78 edges
    train_G, test = holdout_split(G, fraction=0.2, seed=42)
    assert len(test) == 16  # round(0.2 * 78)
    assert train_G.number_of_edges() == 62
    assert train_G.number_of_nodes() == 34  # all nodes kept
    for u, v in test:
        assert G.has_edge(u, v)
        assert not train_G.has_edge(u, v)


def test_holdout_split_deterministic_with_seed():
    G = nx.karate_club_graph()
    _, t1 = holdout_split(G, fraction=0.2, seed=7)
    _, t2 = holdout_split(G, fraction=0.2, seed=7)
    assert t1 == t2


# -- evaluate ----------------------------------------------------------------


def test_evaluate_candidate_and_positive_counts():
    # Train = 4-path: |V|(|V|-1)/2 - |E| = 6 - 3 = 3 candidates.
    train_G = nx.path_graph(4)
    test_edges = [(0, 2), (4, 5), (0, 1)]
    # (4,5): unseen nodes -> excluded; (0,1): train edge -> excluded.
    res = evaluate(train_G, test_edges, centrality="degree", similarity="cn")
    assert res.n_candidates == 3
    assert res.n_positives == 1
    assert res.random_baseline == pytest.approx(1 / 3)
    assert set(res.scores) == {(0, 2), (0, 3), (1, 3)}


def test_evaluate_karate_holdout_counts():
    G = nx.karate_club_graph()
    train_G, test = holdout_split(G, fraction=0.2, seed=42)
    res = evaluate(train_G, test, centrality="degree", similarity="mfi")
    assert res.n_candidates == 34 * 33 // 2 - 62  # 499
    assert res.n_positives == 16
    assert res.random_baseline == pytest.approx(16 / 499)
    assert 0.0 <= res.auc_pr <= 1.0
    assert len(res.scores) == res.n_candidates


def test_evaluate_perfect_predictor_auc_is_one():
    # Triangle 0-1-2 plus leaves 3 (on 0) and 4 (on 1). DC*CN scores:
    # (0,4)=3, (1,3)=3, (2,3)=2, (2,4)=2, (3,4)=0 -- the two positives
    # are strictly the top-ranked pairs.
    train_G = nx.Graph()
    train_G.add_edges_from([(0, 1), (0, 2), (1, 2), (0, 3), (1, 4)])
    res = evaluate(train_G, [(0, 4), (1, 3)], centrality="degree", similarity="cn")
    assert res.n_candidates == 5
    assert res.n_positives == 2
    assert res.auc_pr == pytest.approx(1.0)


def test_evaluate_no_positives():
    res = evaluate(nx.path_graph(4), [(0, 1)], centrality="degree", similarity="cn")
    assert res.n_positives == 0
    assert res.auc_pr == 0.0
    assert res.random_baseline == 0.0


def test_evaluate_beats_random_on_easy_case():
    G = nx.karate_club_graph()
    train_G, test = holdout_split(G, fraction=0.2, seed=42)
    res = evaluate(train_G, test, centrality="degree", similarity="mfi")
    assert res.auc_pr > res.random_baseline


def test_evaluation_result_is_dataclass_with_fields():
    fields = {f.name for f in dataclasses.fields(EvaluationResult)}
    assert fields == {
        "auc_pr",
        "random_baseline",
        "n_candidates",
        "n_positives",
        "scores",
    }


def test_evaluate_forwards_params():
    G = nx.karate_club_graph()
    train_G, test = holdout_split(G, fraction=0.2, seed=1)
    res = evaluate(train_G, test, centrality="degree", similarity="rpr", alpha=0.25)
    assert 0.0 <= res.auc_pr <= 1.0


def test_evaluate_reversed_test_edge_orientation_counts():
    # Positives are matched as unordered pairs.
    train_G = nx.path_graph(4)
    res = evaluate(train_G, [(2, 0)], centrality="degree", similarity="cn")
    assert res.n_positives == 1
