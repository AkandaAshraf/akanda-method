"""Fully vectorized evaluation with optional GPU (CuPy) backend.

:func:`evaluate_matrix` reproduces :func:`akanda_method.evaluate` -- same
candidate set, positives, AUC-PR and random baseline -- without ever
building a per-pair dict: the centrality vector, similarity matrix and
score matrix are dense device arrays (NumPy on CPU, CuPy on GPU), and only
the flattened candidate score/label vectors come back to the host for
scikit-learn's precision-recall computation.

Dense ``N x N`` matrices are used throughout, so memory is the practical
bound: roughly ``5 * N^2 * itemsize`` bytes at peak (about 6.5 GB at
N = 18k in float32) -- fine up to N of roughly 25k on a modern GPU or a
well-provisioned CPU.
"""

import networkx as nx
import numpy as np
from sklearn.metrics import auc, precision_recall_curve

from . import _xp_core as core
from ._util import node_index, simple_graph
from .centrality import centrality_scores
from .evaluation import EvaluationResult
from .similarity import _component_labels, canonical_kind

_PARAMETRIC = {"katz", "rpr", "lpi", "lgi"}

_MATRIX_FUNCS = {
    "common_neighbors": core.cn_matrix,
    "jaccard": core.jaccard_matrix,
    "adamic_adar": core.aa_matrix,
    "preferential_attachment": core.pa_matrix,
    "katz": core.katz_matrix,
    "rpr": core.rpr_matrix,
    "lpi": core.lpi_matrix,
    "lgi": core.lgi_matrix,
    "mfi": core.mfi_matrix,
}


def _preload_cuda_libs():
    """Best-effort preload of cuSOLVER/cuSPARSE/cuBLAS from pip wheels.

    With CUDA installed via the ``nvidia-*-cu12`` pip wheels (no system
    toolkit), CuPy on Windows cannot derive a CUDA root from the splayed
    wheel layout, so compiled extensions that link the toolkit DLLs
    directly (e.g. ``cupyx.cusolver``, used by ``eigvalsh``) fail to
    import. Loading the DLLs into the process first via
    ``cuda.pathfinder`` lets those imports bind to the already-loaded
    modules. Harmless no-op when pathfinder is absent or a system CUDA
    toolkit provides the DLLs.
    """
    try:
        from cuda.pathfinder import load_nvidia_dynamic_lib
    except Exception:
        return
    for lib in ("cublas", "cusparse", "cusolver"):
        try:
            load_nvidia_dynamic_lib(lib)
        except Exception:
            pass


def _resolve_device(device):
    """Resolve ``device`` to ``(array module, canonical name)``.

    ``"cpu"`` -> NumPy; ``"gpu"`` -> CuPy (ImportError if unavailable);
    ``"auto"`` -> CuPy when it imports and a CUDA device is present,
    NumPy otherwise.
    """
    if device == "cpu":
        return np, "cpu"
    if device == "gpu":
        try:
            import cupy
        except ImportError as exc:
            raise ImportError(
                "evaluate_matrix(device='gpu') requires CuPy, which is not "
                "installed. Install the GPU extra (pip install "
                "akanda-method[gpu]) or CuPy directly (pip install "
                "cupy-cuda12x), or use device='cpu'/'auto'."
            ) from exc
        _preload_cuda_libs()
        return cupy, "gpu"
    if device == "auto":
        try:
            import cupy

            if cupy.cuda.runtime.getDeviceCount() > 0:
                _preload_cuda_libs()
                return cupy, "gpu"
        except Exception:
            pass
        return np, "cpu"
    raise ValueError(
        f"unknown device {device!r}; expected 'auto', 'cpu' or 'gpu'"
    )


def _resolve_dtype(dtype):
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.float64), np.dtype(np.float32)):
        raise ValueError(
            f"dtype must be 'float64' or 'float32', got {dtype!r}"
        )
    return dt


def _to_host(x):
    """Bring a device array back to a NumPy array (no-op on NumPy input)."""
    return x.get() if hasattr(x, "get") else x


def _adjacency_device(H, idx, n, xp, dt):
    """Dense 0/1 adjacency of ``H`` as an ``n x n`` device array."""
    A = xp.zeros((n, n), dtype=dt)
    m = H.number_of_edges()
    if m:
        e = np.empty((m, 2), dtype=np.int64)
        for k, (u, v) in enumerate(H.edges()):
            e[k, 0] = idx[u]
            e[k, 1] = idx[v]
        r = xp.asarray(e[:, 0])
        c = xp.asarray(e[:, 1])
        A[r, c] = 1.0
        A[c, r] = 1.0
    return A


def _similarity_matrix(xp, A, H, idx, kind, params):
    """Full similarity matrix for ``kind`` on the device holding ``A``."""
    if kind in ("act", "actn", "psinlap"):
        if params:
            raise TypeError(
                f"similarity kind {kind!r} takes no parameters, got "
                f"{sorted(params)}"
            )
        Lp, d = core.laplacian_pinv(xp, A)
        if kind == "psinlap":
            return Lp
        lab = xp.asarray(_component_labels(H, idx))
        mask = lab[:, None] == lab[None, :]
        if kind == "act":
            return core.act_matrix(xp, Lp, mask)
        return core.actn_matrix(xp, Lp, d, mask)
    func = _MATRIX_FUNCS[kind]
    if kind in _PARAMETRIC:
        return func(xp, A, **params)
    if params:
        raise TypeError(
            f"similarity kind {kind!r} takes no parameters, got "
            f"{sorted(params)}"
        )
    return func(xp, A)


def evaluate_matrix(
    train_G,
    test_edges,
    centrality="degree",
    similarity="mfi",
    gravitational_constant=1.0,
    dtype="float64",
    device="auto",
    **params,
):
    """Vectorized :func:`akanda_method.evaluate` (optionally on the GPU).

    Semantics are identical to :func:`akanda_method.evaluate` -- the same
    candidate pairs (all distinct non-adjacent node pairs of ``train_G``),
    the same positives (test edges between training nodes that are not
    training edges, deduplicated) and the same scikit-learn AUC-PR -- but
    computed with dense matrix algebra instead of per-pair dicts, which is
    orders of magnitude faster on large graphs and can run on a CUDA GPU
    via CuPy. In float64 on the CPU the returned ``auc_pr`` matches
    :func:`evaluate` to ~1e-9 relative.

    Parameters
    ----------
    train_G : networkx graph
        Training graph (treated as simple undirected).
    test_edges : iterable of tuple
        Ground-truth pairs ``(u, v)`` from the test period.
    centrality : str or None
        ``"degree"``, ``"closeness"``, ``"betweenness"`` (or aliases), or
        ``None`` for the standalone similarity predictor.
    similarity : str
        Any similarity kind of :func:`akanda_method.similarity_scores`,
        including ``"shortest_path"`` (BFS distance matrix on the device).
    gravitational_constant : float or "normalized"
        As in :func:`akanda_method.akanda_score` (Eq. 3 for
        ``"normalized"``).
    dtype : str
        ``"float64"`` (default) or ``"float32"`` (halves memory; use for
        large graphs / GPU).
    device : str
        ``"auto"`` (default; CuPy if installed and a CUDA device exists,
        else NumPy), ``"cpu"``, or ``"gpu"`` (raises ImportError without
        CuPy).
    **params
        Forwarded to the similarity measure (``beta``, ``alpha``,
        ``epsilon``, ``theta``).

    Returns
    -------
    EvaluationResult
        As from :func:`evaluate`, except ``scores`` is ``None`` (the
        per-pair dict would be O(N^2) and defeat the point of the
        vectorized path).
    """
    xp, _ = _resolve_device(device)
    dt = _resolve_dtype(dtype)
    kind = canonical_kind(similarity)
    is_distance = kind == "shortest_path"
    if is_distance and params:
        raise TypeError(
            f"similarity kind {kind!r} takes no parameters, got "
            f"{sorted(params)}"
        )

    H = simple_graph(train_G)
    nodes, idx = node_index(H)
    n = len(nodes)
    if n == 0:
        return EvaluationResult(0.0, 0.0, 0, 0, None)

    A = _adjacency_device(H, idx, n, xp, dt)

    # Candidate mask: strict upper triangle (i < j in node order, matching
    # itertools.combinations in evaluate()) of the non-adjacent pairs.
    cand = xp.triu(A == 0, k=1)
    n_candidates = int(cand.sum())

    # Positives, exactly as in evaluate(): test pairs between training
    # nodes that are not training edges, deduplicated as unordered pairs.
    pos = set()
    for u, v in test_edges:
        if u != v and u in idx and v in idx and not H.has_edge(u, v):
            pos.add(frozenset((u, v)))
    n_positives = len(pos)

    # Pair term: similarity matrix S, or 1/D^2 from the BFS distance
    # matrix for shortest_path (D=inf -> 0 exactly, as 1/inf^2 == 0).
    if is_distance:
        D = core.bfs_distance_matrix(xp, A)
        del A
        with np.errstate(divide="ignore"):
            pair_raw = 1.0 / (D * D)
        del D
        S = None
    else:
        S = _similarity_matrix(xp, A, H, idx, kind, params)
        del A
        pair_raw = S

    if centrality is None:
        if gravitational_constant == "normalized":
            vals = pair_raw[cand]
            vals = vals[vals != xp.inf]
            peak = float(xp.abs(vals).max()) if vals.size else 0.0
            g = 1.0 / peak if peak > 0.0 else 1.0
        else:
            g = float(gravitational_constant)
        score = pair_raw
        score *= g
    else:
        pop = centrality_scores(H, centrality)
        p = xp.asarray(np.array([pop[v] for v in nodes], dtype=dt))
        # Signed square s*|s| (== s^2 for non-negative measures; keeps
        # PsInLap's negative-kernel pairs below zero) or 1/d^2 for the
        # shortest-path distance.
        sq = pair_raw if is_distance else S * xp.abs(S)
        if gravitational_constant == "normalized":
            # Eq. 3, exactly as model._normalized_G: min positive finite
            # D^2 over the candidates / product of the two largest masses.
            vals = sq[cand]
            finite = vals[(vals > 0) & (vals != xp.inf)]
            if finite.size == 0:
                g = 1.0
            else:
                min_d2 = 1.0 / float(finite.max())
                top = sorted(pop.values(), reverse=True)[:2]
                if len(top) < 2 or top[0] * top[1] <= 0.0:
                    g = 1.0
                else:
                    g = min_d2 / (top[0] * top[1])
        else:
            g = float(gravitational_constant)
        gp = g * p
        # inf (sp diagonal) * 0 (zero-mass node) -> nan on entries that the
        # candidate mask excludes anyway; silence the NumPy warning.
        with np.errstate(invalid="ignore"):
            score = gp[:, None] * p[None, :]
            score *= sq

    if n_candidates == 0 or n_positives == 0:
        return EvaluationResult(0.0, 0.0, n_candidates, n_positives, None)

    y_score = _to_host(score[cand])

    P = xp.zeros((n, n), dtype=bool)
    pi = np.empty(n_positives, dtype=np.int64)
    pj = np.empty(n_positives, dtype=np.int64)
    for k, fs in enumerate(pos):
        u, v = tuple(fs)
        i, j = idx[u], idx[v]
        if i > j:
            i, j = j, i
        pi[k] = i
        pj[k] = j
    P[xp.asarray(pi), xp.asarray(pj)] = True
    y_true = _to_host(P[cand])

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    return EvaluationResult(
        auc_pr=float(auc(recall, precision)),
        random_baseline=n_positives / n_candidates,
        n_candidates=n_candidates,
        n_positives=n_positives,
        scores=None,
    )
