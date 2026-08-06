"""Equivalence suite: evaluate_matrix vs the dict-based evaluate reference.

For a battery of small random and structured graphs (including disconnected
graphs and string node labels), evaluate_matrix(dtype="float64",
device="cpu") must reproduce evaluate()'s auc_pr / random_baseline /
n_candidates / n_positives for every similarity kind x centrality
combination. GPU tests (skipped without CuPy) assert CPU-vs-GPU agreement.
"""

import networkx as nx
import pytest

from akanda_method import evaluate, evaluate_matrix, holdout_split

try:
    import cupy

    HAS_GPU = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:
    HAS_GPU = False

needs_gpu = pytest.mark.skipif(not HAS_GPU, reason="CuPy/CUDA unavailable")

REL = 1e-9

KINDS = [
    "cn",
    "jaccard",
    "aa",
    "pa",
    "katz",
    "rpr",
    "act",
    "actn",
    "psinlap",
    "lpi",
    "lgi",
    "mfi",
    "sp",
]

CENTRALITIES = [None, "degree", "closeness"]


def _string_case():
    G = nx.barbell_graph(6, 3)
    train, test = holdout_split(G, fraction=0.3, seed=3)
    mapping = {v: f"node_{v}" for v in G.nodes()}
    train = nx.relabel_nodes(train, mapping)
    test = [(mapping[u], mapping[v]) for u, v in test]
    return train, test


def _disconnected_case():
    G = nx.disjoint_union(nx.gnp_random_graph(12, 0.35, seed=2), nx.cycle_graph(6))
    G.add_node(99)  # isolated node
    return holdout_split(G, fraction=0.3, seed=2)


def _synthetic_case():
    # Test edges from an independent random graph: contains training edges
    # (must be excluded), pairs with unseen nodes 18..21 (excluded) and
    # reversed/duplicated orientations (deduplicated).
    train = nx.gnp_random_graph(18, 0.3, seed=4)
    test = list(nx.gnp_random_graph(22, 0.28, seed=5).edges())
    test += [(v, u) for u, v in test[:10]]
    return train, test


CASES = {
    "gnp20": holdout_split(nx.gnp_random_graph(20, 0.25, seed=1), 0.3, seed=1),
    "disconnected": _disconnected_case(),
    "barbell_str": _string_case(),
    "gnp18_synthetic": _synthetic_case(),
}


def _assert_matches(ref, res, rel=REL):
    assert res.n_candidates == ref.n_candidates
    assert res.n_positives == ref.n_positives
    assert res.random_baseline == pytest.approx(
        ref.random_baseline, rel=1e-12, abs=0.0
    )
    assert res.auc_pr == pytest.approx(ref.auc_pr, rel=rel, abs=1e-12)
    assert res.scores is None


# -- CPU float64 equivalence: every kind x centrality on every graph ---------


@pytest.mark.parametrize("centrality", CENTRALITIES, ids=str)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", sorted(CASES))
def test_matrix_matches_dict(case, kind, centrality):
    train, test = CASES[case]
    ref = evaluate(train, test, centrality=centrality, similarity=kind)
    res = evaluate_matrix(
        train, test, centrality=centrality, similarity=kind,
        dtype="float64", device="cpu",
    )
    assert ref.n_positives > 0  # the battery must actually rank something
    _assert_matches(ref, res)


@pytest.mark.parametrize("kind", ["cn", "mfi", "sp"])
def test_matrix_matches_dict_betweenness(kind):
    train, test = CASES["gnp20"]
    ref = evaluate(train, test, centrality="betweenness", similarity=kind)
    res = evaluate_matrix(
        train, test, centrality="betweenness", similarity=kind,
        dtype="float64", device="cpu",
    )
    _assert_matches(ref, res)


# -- measure parameters are forwarded ----------------------------------------


@pytest.mark.parametrize(
    "kind,params",
    [
        # Parameter values chosen so the AUC on the gnp20 case genuinely
        # moves away from the default (beta=0.01 / epsilon=0.02 leave the
        # candidate ranking, hence the AUC, unchanged on this graph).
        ("katz", {"beta": 0.05}),
        ("rpr", {"alpha": 0.25}),
        ("lpi", {"epsilon": 0.1}),
        ("lgi", {"theta": 0.7}),
    ],
)
def test_matrix_forwards_params(kind, params):
    train, test = CASES["gnp20"]
    ref = evaluate(train, test, centrality="degree", similarity=kind, **params)
    res = evaluate_matrix(
        train, test, centrality="degree", similarity=kind,
        dtype="float64", device="cpu", **params,
    )
    _assert_matches(ref, res)
    # and the parameter actually changes the outcome vs the default
    default = evaluate(train, test, centrality="degree", similarity=kind)
    assert default.auc_pr != pytest.approx(ref.auc_pr, rel=1e-12, abs=0.0)


# -- normalized gravitational constant (Eq. 3) -------------------------------


@pytest.mark.parametrize("centrality", [None, "degree"], ids=str)
@pytest.mark.parametrize("kind", ["cn", "rpr", "mfi", "psinlap", "sp"])
def test_matrix_matches_dict_normalized_g(kind, centrality):
    train, test = CASES["gnp20"]
    ref = evaluate(
        train, test, centrality=centrality, similarity=kind,
        gravitational_constant="normalized",
    )
    res = evaluate_matrix(
        train, test, centrality=centrality, similarity=kind,
        gravitational_constant="normalized", dtype="float64", device="cpu",
    )
    _assert_matches(ref, res)


# -- PsInLap sign semantics (signed square s*|s|) ----------------------------


@pytest.mark.parametrize("centrality", [None, "degree"], ids=str)
def test_psinlap_signed_square_semantics(centrality):
    # On a path graph the Laplacian kernel is negative for distant pairs,
    # so the signed square is load-bearing: plain squaring would promote
    # the most dissimilar pairs.
    train = nx.path_graph(8)
    test = [(0, 7), (1, 3), (2, 7)]
    ref = evaluate(train, test, centrality=centrality, similarity="psinlap")
    assert min(ref.scores.values()) < 0.0  # negative-kernel pairs exist
    res = evaluate_matrix(
        train, test, centrality=centrality, similarity="psinlap",
        dtype="float64", device="cpu",
    )
    _assert_matches(ref, res)


# -- degenerate inputs -------------------------------------------------------


def test_matrix_empty_graph():
    res = evaluate_matrix(nx.Graph(), [(0, 1)], device="cpu")
    assert (res.auc_pr, res.random_baseline) == (0.0, 0.0)
    assert (res.n_candidates, res.n_positives) == (0, 0)
    assert res.scores is None


def test_matrix_no_positives_matches_dict():
    train = nx.path_graph(5)
    ref = evaluate(train, [(0, 1)], centrality="degree", similarity="cn")
    res = evaluate_matrix(
        train, [(0, 1)], centrality="degree", similarity="cn", device="cpu"
    )
    _assert_matches(ref, res, rel=0.0)


def test_matrix_complete_graph_has_no_candidates():
    res = evaluate_matrix(nx.complete_graph(5), [(0, 1)], device="cpu")
    assert res.n_candidates == 0
    assert res.n_positives == 0
    assert res.auc_pr == 0.0


# -- argument validation -----------------------------------------------------


def test_matrix_unknown_device_raises():
    with pytest.raises(ValueError, match="device"):
        evaluate_matrix(nx.path_graph(4), [(0, 2)], device="tpu")


def test_matrix_bad_dtype_raises():
    with pytest.raises(ValueError, match="dtype"):
        evaluate_matrix(nx.path_graph(4), [(0, 2)], dtype="float16")


def test_matrix_unknown_similarity_raises():
    with pytest.raises(ValueError, match="unknown similarity kind"):
        evaluate_matrix(nx.path_graph(4), [(0, 2)], similarity="nope")


@pytest.mark.parametrize("kind", ["cn", "sp", "mfi", "act"])
def test_matrix_params_for_nonparametric_kind_raise(kind):
    with pytest.raises(TypeError, match="takes no parameters"):
        evaluate_matrix(
            nx.path_graph(4), [(0, 2)], similarity=kind, beta=0.1, device="cpu"
        )


def test_matrix_katz_invalid_beta_raises():
    train, test = CASES["gnp20"]
    with pytest.raises(ValueError, match="Katz beta"):
        evaluate_matrix(
            train, test, similarity="katz", beta=10.0, device="cpu"
        )


@pytest.mark.skipif(HAS_GPU, reason="CuPy is installed; ImportError untestable")
def test_matrix_gpu_without_cupy_raises_importerror():
    with pytest.raises(ImportError, match="CuPy"):
        evaluate_matrix(nx.path_graph(4), [(0, 2)], device="gpu")


# -- float32 CPU sanity ------------------------------------------------------


@pytest.mark.parametrize("kind", ["cn", "rpr", "mfi"])
def test_matrix_float32_cpu_close_to_float64(kind):
    train, test = CASES["gnp20"]
    a = evaluate_matrix(
        train, test, centrality="degree", similarity=kind,
        dtype="float64", device="cpu",
    )
    b = evaluate_matrix(
        train, test, centrality="degree", similarity=kind,
        dtype="float32", device="cpu",
    )
    assert b.n_candidates == a.n_candidates
    assert b.n_positives == a.n_positives
    assert b.auc_pr == pytest.approx(a.auc_pr, rel=1e-3)


# -- GPU (CuPy) agreement ----------------------------------------------------


@needs_gpu
@pytest.mark.parametrize("kind", KINDS)
def test_gpu_matches_cpu_float64(kind):
    train, test = CASES["gnp20"]
    a = evaluate_matrix(
        train, test, centrality="degree", similarity=kind,
        dtype="float64", device="cpu",
    )
    b = evaluate_matrix(
        train, test, centrality="degree", similarity=kind,
        dtype="float64", device="gpu",
    )
    assert b.n_candidates == a.n_candidates
    assert b.n_positives == a.n_positives
    assert b.auc_pr == pytest.approx(a.auc_pr, rel=1e-6)
    assert b.scores is None


def _float32_case():
    # Deliberately larger than the CASES battery: on a ~100-candidate graph
    # a single rank swap moves AUC-PR by ~1%, and float32 CPU-vs-GPU solves
    # legitimately reorder near-tied scores. With ~40k candidates the same
    # ulp-level noise perturbs the AUC by < 1e-4 relative.
    G = nx.disjoint_union(
        nx.gnp_random_graph(260, 0.04, seed=9), nx.cycle_graph(40)
    )
    return holdout_split(G, fraction=0.3, seed=9)


@needs_gpu
@pytest.mark.parametrize("kind", ["cn", "aa", "katz", "rpr", "act", "mfi", "sp"])
def test_gpu_matches_cpu_float32(kind):
    train, test = _float32_case()
    a = evaluate_matrix(
        train, test, centrality="degree", similarity=kind,
        dtype="float32", device="cpu",
    )
    b = evaluate_matrix(
        train, test, centrality="degree", similarity=kind,
        dtype="float32", device="gpu",
    )
    assert b.auc_pr == pytest.approx(a.auc_pr, rel=1e-3)


@needs_gpu
@pytest.mark.parametrize("centrality", [None, "degree"], ids=str)
def test_gpu_matches_dict_reference_float64(centrality):
    # End-to-end: GPU float64 against the original dict implementation.
    train, test = CASES["gnp20"]
    ref = evaluate(train, test, centrality=centrality, similarity="mfi")
    res = evaluate_matrix(
        train, test, centrality=centrality, similarity="mfi",
        dtype="float64", device="gpu",
    )
    assert res.auc_pr == pytest.approx(ref.auc_pr, rel=1e-6)


@needs_gpu
def test_gpu_auto_device_runs():
    train, test = CASES["gnp20"]
    res = evaluate_matrix(
        train, test, centrality="degree", similarity="cn", device="auto"
    )
    ref = evaluate(train, test, centrality="degree", similarity="cn")
    assert res.auc_pr == pytest.approx(ref.auc_pr, rel=1e-6)
