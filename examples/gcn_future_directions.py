"""Future directions of arXiv:1905.09087, tested on Cora.

Tests two directions stated in the paper's conclusions:

1. **Validation-based threshold selection** ("a more effective way to
   select optimal thresholds is another future direction"): for each
   split, every (t1, t2) candidate in a grid (plus the paper's "auto"
   mean threshold) is trained and scored on the validation set; the best
   is then evaluated on the test set. Compared against vanilla GCN and
   the fixed thresholds used in the paper.

2. **Depth**: the paper argues similarity-based graph representatives
   decouple layer count from neighbourhood order, so augmented models
   should hold up better than vanilla GCN as depth grows (and do well
   shallow). We sweep 2-5 layers for vanilla and augmented variants.

Reuses the data/similarity/GCN machinery of gcn_augmentation_demo.py;
same protocol (Cora, 10 random splits, 20 train/class, 500 val, 1000
test). Results: benchmarks/gcn-future-directions.md.
"""

import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gcn_augmentation_demo as base  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / "benchmarks" / "gcn-future-directions.json"
MD_PATH = ROOT / "benchmarks" / "gcn-future-directions.md"

N_SEEDS = 10
EPOCHS = 200

THRESH_GRID = [(t1, t2) for t1 in (0.0, 0.05, 0.1) for t2 in (0.3, 0.5, 0.7, 1.0)]
THRESH_GRID.append("auto")


def train_gcn_deep(G, X, y, split, device, seed, n_layers=2, hidden=16,
                   epochs=EPOCHS, lr=0.01, weight_decay=5e-4, dropout=0.5):
    """n-layer GCN; returns (best-val, test-at-best-val) accuracies."""
    import torch

    torch.manual_seed(seed)
    tr, va, te = (torch.as_tensor(s, device=device) for s in split)
    G_t = torch.as_tensor(G, device=device)
    X_t = torch.as_tensor(X, device=device)
    y_t = torch.as_tensor(y, device=device)
    n_class = int(y.max()) + 1

    dims = [X.shape[1]] + [hidden] * (n_layers - 1) + [n_class]
    Ws = []
    for i in range(n_layers):
        W = torch.nn.Parameter(torch.empty(dims[i], dims[i + 1], device=device))
        torch.nn.init.xavier_uniform_(W)
        Ws.append(W)
    opt = torch.optim.Adam(Ws, lr=lr, weight_decay=weight_decay)
    drop = torch.nn.Dropout(dropout)

    def forward(training):
        H = X_t
        for i, W in enumerate(Ws):
            H = drop(H) if training else H
            H = G_t @ (H @ W)
            if i < len(Ws) - 1:
                H = torch.relu(H)
        return H

    best_val, best_test = 0.0, 0.0
    for _ in range(epochs):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(
            forward(training=True)[tr], y_t[tr]
        ).backward()
        opt.step()
        with torch.no_grad():
            logits = forward(training=False)
            val = (logits[va].argmax(1) == y_t[va]).float().mean().item()
            if val >= best_val:
                best_val = val
                best_test = (logits[te].argmax(1) == y_t[te]).float().mean().item()
    return best_val, best_test


def main():
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    A, X, y = base.load_cora()
    splits = [base.make_split(y, seed) for seed in range(N_SEEDS)]

    print("building similarity matrices ...")
    sims = {
        "GG": base.sim_gg(A),
        "katz": base.sim_katz(A),
        "RPR": base.sim_rpr(A),
    }
    # Pre-build every thresholded Laplacian once (shared across splits).
    G_van = base.sym_laplacian(A)
    G_cache = {
        (name, str(thr)): base.sym_laplacian(base.preprocess(S, thr))
        for name, S in sims.items()
        for thr in THRESH_GRID
    }

    state = {"results": {}}
    if STATE_PATH.exists():
        state = json.loads(STATE_PATH.read_text())
    res = state["results"]

    def record(key, fn):
        if key not in res:
            t0 = time.perf_counter()
            res[key] = fn()
            res[key]["seconds"] = time.perf_counter() - t0
            STATE_PATH.parent.mkdir(exist_ok=True)
            STATE_PATH.write_text(json.dumps(state, indent=1))
        r = res[key]
        print(f"{key:<42}{r['mean']:>8.4f} +/- {r['std']:.4f}"
              f"{r['seconds']:>8.0f}s")
        return r

    # ---- Direction 1: validation-selected thresholds ---------------------
    print("\n== Direction 1: threshold selection by validation accuracy ==")

    def run_fixed(G):
        accs = [train_gcn_deep(G, X, y, sp, device, seed=i)[1]
                for i, sp in enumerate(splits)]
        return {"mean": float(np.mean(accs)), "std": float(np.std(accs))}

    record("vanilla GCN (2 layers)", lambda: run_fixed(G_van))

    for name in sims:
        def run_valsel(name=name):
            tests = []
            picked = []
            for i, sp in enumerate(splits):
                best = (-1.0, None)
                for thr in THRESH_GRID:
                    val, test = train_gcn_deep(
                        G_cache[(name, str(thr))], X, y, sp, device, seed=i)
                    if val > best[0]:
                        best = (val, test)
                        chosen = thr
                tests.append(best[1])
                picked.append(str(chosen))
            return {"mean": float(np.mean(tests)), "std": float(np.std(tests)),
                    "picked": picked}
        record(f"{name}: val-selected threshold", run_valsel)

    # ---- Direction 2: depth ---------------------------------------------
    print("\n== Direction 2: depth (layers 2-5) ==")
    depth_models = {
        "vanilla": G_van,
        "RPR 0.0-0.5": G_cache[("RPR", str((0.0, 0.5)))],
        "katz auto": G_cache[("katz", "auto")],
        "GG 0.0-1.0": G_cache[("GG", str((0.0, 1.0)))],
    }
    for n_layers in (2, 3, 4, 5):
        for name, G in depth_models.items():
            def run_depth(G=G, n_layers=n_layers):
                accs = [train_gcn_deep(G, X, y, sp, device, seed=i,
                                       n_layers=n_layers)[1]
                        for i, sp in enumerate(splits)]
                return {"mean": float(np.mean(accs)), "std": float(np.std(accs))}
            record(f"depth {n_layers}: {name}", run_depth)

    # ---- write markdown --------------------------------------------------
    lines = [
        "# Future directions of arXiv:1905.09087 on Cora",
        "",
        f"Protocol as in gcn-augmentation-cora.md ({N_SEEDS} splits, "
        f"{EPOCHS} epochs). Direction 1 selects the threshold pair per split "
        "on the validation set from a grid of "
        f"{len(THRESH_GRID)} candidates (incl. 'auto').",
        "",
        "| experiment | accuracy (mean ± std) |",
        "|---|---|",
    ]
    for key, r in res.items():
        lines.append(f"| {key} | {r['mean']:.4f} ± {r['std']:.4f} |")
    picked_counts = {}
    for name in sims:
        for p in res[f"{name}: val-selected threshold"].get("picked", []):
            picked_counts[f"{name} {p}"] = picked_counts.get(f"{name} {p}", 0) + 1
    lines += ["", "Thresholds picked by validation (measure threshold: count): " +
              ", ".join(f"{k}: {v}" for k, v in sorted(picked_counts.items()))]
    MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nresults table: {MD_PATH}")


if __name__ == "__main__":
    main()
