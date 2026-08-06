"""GCN augmentation with node-similarity matrices, tested on Cora.

Implements the augmentation technique of the companion paper

    A. Wahid-Ul-Ashraf, M. Budka, K. Musial, "Simulation and Augmentation
    of Social Networks for Building Deep Learning Models",
    arXiv:1905.09087 (Sections 8.2 and 9.1),

which replaces the adjacency matrix inside the GCN's symmetric-normalised
Laplacian with an *augmented node-similarity matrix*:

- Katz     (Eq. 17, truncated at A^5, beta = 0.005)
- RPR      (rooted PageRank; the paper's alpha corresponds to the standard
            0.85 damping, i.e. restart probability 0.15)
- GG       "Graph Gravity" (Eq. 22) -- the Akanda method with degree
            centrality as mass and shortest path as distance:
            S(i,j) = DC(i)*DC(j)/SP(i,j)^2

followed by the Section-9.1 preprocessing: (for GG) min-max-normalised
non-link scores added to A; L2 row normalisation of non-zero entries; and
a (t1, t2) threshold pair -- entries <= t1 become 0, entries > t2 become 1,
the rest are unchanged; "auto" thresholds at the mean non-zero value.

The paper evaluated this on 30 simulated social networks (augmented
variants beat vanilla GCN on 27). Here we test the same technique on a
real, openly available dataset the paper did not use: the Cora citation
network (2708 nodes, 5429 undirected edges, 1433 binary features,
7 classes). Protocol: 2-layer GCN (Kipf & Welling defaults: 16 hidden
units, dropout 0.5, Adam lr 0.01, weight decay 5e-4, 200 epochs, test
accuracy at the best-validation epoch), 10 random splits with 20 training
nodes per class, 500 validation, 1000 test. Mean +/- std over the splits.

Requires torch (CUDA build recommended: pip install torch --index-url
https://download.pytorch.org/whl/cu128). Downloads Cora (~170 kB) into
data/ on first run. Results are checkpointed per model to
benchmarks/gcn-augmentation-cora.json; the table is written to
benchmarks/gcn-augmentation-cora.md.
"""

import argparse
import io
import json
import pathlib
import ssl
import tarfile
import time
import urllib.request

import networkx as nx
import numpy as np

from akanda_method._xp_core import bfs_distance_matrix  # tested BFS kernel

CORA_URL = "https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz"
ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
STATE_PATH = ROOT / "benchmarks" / "gcn-augmentation-cora.json"
MD_PATH = ROOT / "benchmarks" / "gcn-augmentation-cora.md"


# ----------------------------------------------------------------- data --


def load_cora():
    """Return (A, X, y): adjacency, row-normalised features, labels."""
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / "cora.tgz"
    if not path.exists():
        print(f"downloading {CORA_URL} ...")
        ctx = ssl.create_default_context()
        ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
        with urllib.request.urlopen(CORA_URL, context=ctx) as r:
            path.write_bytes(r.read())
    with tarfile.open(path) as tar:
        content = tar.extractfile("cora/cora.content").read().decode()
        cites = tar.extractfile("cora/cora.cites").read().decode()

    ids, feats, labels = [], [], []
    for line in content.strip().splitlines():
        parts = line.split()
        ids.append(parts[0])
        feats.append([int(x) for x in parts[1:-1]])
        labels.append(parts[-1])
    idx = {p: i for i, p in enumerate(ids)}
    classes = {c: i for i, c in enumerate(sorted(set(labels)))}
    X = np.asarray(feats, dtype=np.float32)
    X /= np.maximum(X.sum(1, keepdims=True), 1)  # row-normalise
    y = np.asarray([classes[c] for c in labels], dtype=np.int64)

    n = len(ids)
    A = np.zeros((n, n), dtype=np.float32)
    for line in cites.strip().splitlines():
        a, b = line.split()
        if a in idx and b in idx and a != b:
            A[idx[a], idx[b]] = A[idx[b], idx[a]] = 1.0
    return A, X, y


def make_split(y, seed, per_class=20, n_val=500, n_test=1000):
    rng = np.random.default_rng(seed)
    train = []
    for c in np.unique(y):
        train.extend(rng.choice(np.where(y == c)[0], per_class, replace=False))
    train = np.asarray(train)
    rest = rng.permutation(np.setdiff1d(np.arange(len(y)), train))
    return train, rest[:n_val], rest[n_val:n_val + n_test]


# ------------------------------------------- similarity representatives --


def sim_katz(A, beta=0.005, max_power=5):
    """Paper Eq. 17 truncated at A^5, beta = 0.005."""
    S = np.zeros_like(A)
    P = np.eye(len(A), dtype=A.dtype)
    b = 1.0
    for _ in range(max_power):
        P = P @ A
        b *= beta
        S += b * P  # sum_{l=1..5} beta^l A^l
    np.fill_diagonal(S, 0.0)
    return S


def sim_rpr(A, restart=0.15):
    """Rooted PageRank matrix, symmetrised. Damping 0.85 = restart 0.15."""
    d = np.maximum(A.sum(1), 1)
    W = A / d[:, None]  # row-stochastic
    n = len(A)
    S = restart * np.linalg.inv(np.eye(n, dtype=A.dtype) - (1 - restart) * W.T)
    S = (S + S.T) / 2
    np.fill_diagonal(S, 0.0)
    return S.astype(A.dtype)


def sim_gg(A):
    """Graph Gravity (paper Eq. 22): DC(i)*DC(j)/SP(i,j)^2 for non-links,
    min-max normalised to [0, 1] and added to A (Section 9.1)."""
    deg = A.sum(1)
    D = bfs_distance_matrix(np, A.astype(np.float64)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.outer(deg, deg) / (D * D)
    S[~np.isfinite(S)] = 0.0
    np.fill_diagonal(S, 0.0)
    nonlink = (A == 0) & (S > 0)
    vals = S[nonlink]
    if vals.size:
        lo, hi = vals.min(), vals.max()
        S[nonlink] = (S[nonlink] - lo) / (hi - lo) if hi > lo else 0.0
    S[A > 0] = 0.0
    return A + S


def preprocess(S, thresholds):
    """Section 9.1: L2 row normalisation of non-zeros, then (t1, t2)."""
    S = S.copy()
    norms = np.sqrt((S * S).sum(1, keepdims=True))
    S = np.divide(S, norms, out=np.zeros_like(S), where=norms > 0)
    S = (S + S.T) / 2  # keep symmetric for the Laplacian
    if thresholds == "auto":
        nz = S[S > 0]
        t = nz.mean() if nz.size else 0.0
        S = (S > t).astype(S.dtype)
    else:
        t1, t2 = thresholds
        S[S <= t1] = 0.0
        S[S > t2] = 1.0
    return S


def sym_laplacian(A_hat):
    """G = D^-1/2 (A_hat + I) D^-1/2 (paper Eqs. 11-12, 18-24)."""
    A_t = A_hat + np.eye(len(A_hat), dtype=A_hat.dtype)
    dinv = 1.0 / np.sqrt(np.maximum(A_t.sum(1), 1e-12))
    return (A_t * dinv[:, None]) * dinv[None, :]


# ------------------------------------------------------------------ GCN --


def train_gcn(G, X, y, split, weighted_features, device, seed,
              hidden=16, epochs=200, lr=0.01, weight_decay=5e-4, dropout=0.5):
    import torch

    torch.manual_seed(seed)
    tr, va, te = (torch.as_tensor(s, device=device) for s in split)
    G_t = torch.as_tensor(G, device=device)
    X_t = torch.as_tensor(X, device=device)
    y_t = torch.as_tensor(y, device=device)
    n_class = int(y.max()) + 1

    W0 = torch.nn.Parameter(torch.empty(X.shape[1], hidden, device=device))
    W1 = torch.nn.Parameter(torch.empty(hidden, n_class, device=device))
    torch.nn.init.xavier_uniform_(W0)
    torch.nn.init.xavier_uniform_(W1)
    params = [W0, W1]
    if weighted_features:  # Eq. 25: learnable per-feature weight vector
        s_vec = torch.nn.Parameter(torch.ones(X.shape[1], device=device))
        params.append(s_vec)
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    drop = torch.nn.Dropout(dropout)

    def forward(training):
        H = X_t * s_vec if weighted_features else X_t
        H = drop(H) if training else H
        H = torch.relu(G_t @ (H @ W0))
        H = drop(H) if training else H
        return G_t @ (H @ W1)

    best_val, best_test = 0.0, 0.0
    for _ in range(epochs):
        opt.zero_grad()
        out = forward(training=True)
        torch.nn.functional.cross_entropy(out[tr], y_t[tr]).backward()
        opt.step()
        with torch.no_grad():
            logits = forward(training=False)
            val = (logits[va].argmax(1) == y_t[va]).float().mean().item()
            if val >= best_val:
                best_val = val
                best_test = (logits[te].argmax(1) == y_t[te]).float().mean().item()
    return best_test


# ----------------------------------------------------------------- main --


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    A, X, y = load_cora()
    n_edges = int(A.sum() / 2)
    print(f"Cora: {len(A)} nodes, {n_edges} edges, "
          f"{X.shape[1]} features, {y.max() + 1} classes")

    print("building similarity representatives ...")
    S_katz = sim_katz(A)
    S_rpr = sim_rpr(A)
    S_gg = sim_gg(A)

    # (name, base matrix, thresholds, weighted feature matrix)
    models = [
        ("FTvanilla (original GCN)", None, None, False),
        ("SFTvanilla", None, None, True),
        ("FTGG 0.0-1.0", S_gg, (0.0, 1.0), False),
        ("FTGG auto", S_gg, "auto", False),
        ("SFTGG auto", S_gg, "auto", True),
        ("FTkatz 0.0-0.5", S_katz, (0.0, 0.5), False),
        ("FTkatz auto", S_katz, "auto", False),
        ("SFTkatz auto", S_katz, "auto", True),
        ("FTRPR 0.0-0.5", S_rpr, (0.0, 0.5), False),
        ("FTRPR auto", S_rpr, "auto", False),
    ]

    state = {"results": {}}
    if STATE_PATH.exists() and not args.fresh:
        state = json.loads(STATE_PATH.read_text())

    splits = [make_split(y, seed) for seed in range(args.seeds)]
    print(f"\n{'model':<28}{'accuracy':>16}{'vs vanilla':>12}{'sec':>7}")
    print("-" * 63)
    vanilla_mean = None
    for name, S, thr, weighted in models:
        if name in state["results"]:
            r = state["results"][name]
        else:
            G = sym_laplacian(A if S is None else preprocess(S, thr))
            t0 = time.perf_counter()
            accs = [
                train_gcn(G, X, y, sp, weighted, device, seed=i,
                          epochs=args.epochs)
                for i, sp in enumerate(splits)
            ]
            r = {
                "mean": float(np.mean(accs)),
                "std": float(np.std(accs)),
                "seconds": time.perf_counter() - t0,
                "nnz": int((G > 0).sum()),
            }
            state["results"][name] = r
            STATE_PATH.parent.mkdir(exist_ok=True)
            STATE_PATH.write_text(json.dumps(state, indent=1))
        if vanilla_mean is None:
            vanilla_mean = r["mean"]
        delta = r["mean"] - vanilla_mean
        print(f"{name:<28}{r['mean']:>8.4f} +/- {r['std']:.4f}"
              f"{delta:>+11.4f}{r['seconds']:>7.0f}")

    lines = [
        "# GCN augmentation on Cora",
        "",
        f"Protocol: 2-layer GCN (16 hidden, dropout 0.5, Adam lr 0.01, wd 5e-4, "
        f"{args.epochs} epochs, test acc at best val epoch), {args.seeds} random "
        "splits (20 train/class, 500 val, 1000 test). Augmentation per "
        "arXiv:1905.09087 Sections 8.2/9.1.",
        "",
        "| model | accuracy (mean ± std) | Δ vs vanilla |",
        "|---|---|---|",
    ]
    for name, *_ in models:
        r = state["results"][name]
        lines.append(f"| {name} | {r['mean']:.4f} ± {r['std']:.4f} "
                     f"| {r['mean'] - vanilla_mean:+.4f} |")
    MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nresults table: {MD_PATH}")


if __name__ == "__main__":
    main()
