"""Evaluation protocol of the paper (Sections 4.3-5).

Temporal (or random holdout) edge splitting, candidate-pair scoring and the
Area Under the Precision-Recall Curve (AUC-PR) against a random-predictor
baseline. The paper used the R package PRROC; this implementation uses
scikit-learn (``precision_recall_curve`` + ``auc``).
"""

import random
from dataclasses import dataclass, field
from itertools import combinations

import networkx as nx
from sklearn.metrics import auc, precision_recall_curve

from .model import akanda_score
from ._util import simple_graph


@dataclass
class EvaluationResult:
    """Outcome of :func:`evaluate` or :func:`evaluate_matrix`.

    Attributes
    ----------
    auc_pr : float
        Area under the precision-recall curve over the candidate pairs
        (0.0 when there are no positives to rank).
    random_baseline : float
        AUC-PR of a random predictor = class prevalence
        = ``n_positives / n_candidates``.
    n_candidates : int
        Number of candidate pairs: ``|V|(|V|-1)/2 - |E|`` over the
        training graph.
    n_positives : int
        Candidate pairs that appear as test edges.
    scores : dict or None
        Mapping ``(u, v) -> float`` model score for every candidate pair.
        ``None`` when produced by :func:`evaluate_matrix` -- the
        vectorized path never materialises the per-pair dict, which would
        be O(N^2) in memory and defeat its purpose.
    """

    auc_pr: float
    random_baseline: float
    n_candidates: int
    n_positives: int
    scores: dict = field(repr=False)


def temporal_split(edges, ratio=0.5, t_split=None):
    """Split timestamped edges into a training graph and test edges.

    The paper's protocol (Section 4.3): part 1 (training, where prediction
    is performed) and part 2 (ground truth), either by a timestamp
    threshold (year ranges for hep-th/hep-ph) or into approximately equal
    edge counts.

    Parameters
    ----------
    edges : iterable of tuple
        ``(u, v, timestamp)`` triples; timestamps must be orderable.
    ratio : float
        Fraction of the (time-ordered) edges that goes to training when
        ``t_split`` is not given; default 0.5 ("approximately equal
        edge counts").
    t_split : optional
        Timestamp threshold. If given, edges with ``timestamp <= t_split``
        form the training part and the rest the test part (``ratio`` is
        ignored).

    Returns
    -------
    (train_G, test_edges) : (networkx.Graph, list of tuple)
        Simple undirected training graph built from the training edges,
        and the deduplicated list of test pairs ``(u, v)`` (self-loops
        dropped; pairs also present in training are *not* removed here --
        :func:`evaluate` excludes them).
    """
    edges = sorted(edges, key=lambda e: e[2])
    if t_split is not None:
        train = [e for e in edges if e[2] <= t_split]
        test = [e for e in edges if e[2] > t_split]
    else:
        n_train = int(round(ratio * len(edges)))
        train, test = edges[:n_train], edges[n_train:]

    train_G = nx.Graph()
    train_G.add_edges_from((u, v) for u, v, _ in train if u != v)

    seen = set()
    test_edges = []
    for u, v, _ in test:
        if u == v:
            continue
        key = frozenset((u, v))
        if key not in seen:
            seen.add(key)
            test_edges.append((u, v))
    return train_G, test_edges


def holdout_split(G, fraction=0.2, seed=None):
    """Random edge holdout for untimestamped graphs.

    Removes a random ``fraction`` of the edges of ``G`` (treated as simple
    undirected) to serve as test positives; the training graph keeps *all*
    nodes and the remaining edges.

    Parameters
    ----------
    G : networkx graph
        Input graph.
    fraction : float
        Fraction of edges to hold out (default 0.2).
    seed : int, optional
        Seed for reproducible sampling.

    Returns
    -------
    (train_G, test_edges) : (networkx.Graph, list of tuple)
    """
    H = simple_graph(G)
    edge_list = list(H.edges())
    n_test = int(round(fraction * len(edge_list)))
    rng = random.Random(seed)
    test_edges = rng.sample(edge_list, n_test)
    train_G = H.copy()
    train_G.remove_edges_from(test_edges)
    return train_G, test_edges


def evaluate(
    train_G,
    test_edges,
    centrality="degree",
    similarity="mfi",
    gravitational_constant=1.0,
    **params,
):
    """Score all candidate pairs of ``train_G`` and measure AUC-PR.

    Protocol of Sections 4.3-5: candidates are all
    ``|V|(|V|-1)/2 - |E|`` node pairs absent from the training graph
    (nodes taken from the training graph); a candidate is labelled 1 if it
    appears in ``test_edges``, else 0. Test edges touching nodes unseen in
    training, and test edges already present as training edges, are
    excluded from the positives.

    Parameters
    ----------
    train_G : networkx graph
        Training graph (prediction is performed here).
    test_edges : iterable of tuple
        Ground-truth pairs ``(u, v)`` from the test period.
    centrality, similarity, gravitational_constant, **params
        Forwarded to :func:`akanda_method.akanda_score`.

    Returns
    -------
    EvaluationResult
        With ``auc_pr``, ``random_baseline`` (= class prevalence),
        ``n_candidates``, ``n_positives`` and the candidate ``scores``.
    """
    H = simple_graph(train_G)
    nodes = set(H.nodes())
    candidates = [
        (u, v) for u, v in combinations(H.nodes(), 2) if not H.has_edge(u, v)
    ]
    positives = {
        frozenset((u, v))
        for u, v in test_edges
        if u != v and u in nodes and v in nodes and not H.has_edge(u, v)
    }

    scores = akanda_score(
        H,
        centrality=centrality,
        similarity=similarity,
        pairs=candidates,
        gravitational_constant=gravitational_constant,
        **params,
    )

    n_candidates = len(candidates)
    n_positives = sum(1 for p in candidates if frozenset(p) in positives)
    if n_candidates == 0 or n_positives == 0:
        return EvaluationResult(0.0, 0.0, n_candidates, n_positives, scores)

    y_true = [1 if frozenset(p) in positives else 0 for p in candidates]
    y_score = [scores[p] for p in candidates]
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    return EvaluationResult(
        auc_pr=float(auc(recall, precision)),
        random_baseline=n_positives / n_candidates,
        n_candidates=n_candidates,
        n_positives=n_positives,
        scores=scores,
    )
