"""Temporal t -> t+1 benchmark on TGB's tgbl-flight dataset.

tgbl-flight (Temporal Graph Benchmark, tgb.complexdatalab.com) is a crowd
sourced international flight network: ~18k airports, ~67M timestamped
flight events over 2019-2022. It is a modern, non-bipartite temporal
network -- a good stress test for the Akanda method at the upper end of
the dense-matrix regime, ideally on a GPU.

Protocol is the paper's (docs/METHOD.md Section 5): first half of events
by time forms the training graph, the second half is ground truth; AUC of
the Precision-Recall curve over ALL unlinked training-node pairs. Note
this differs from TGB's official leaderboard protocol (MRR over sampled
negatives), so numbers here are not comparable with the TGB leaderboard.

Requires pandas (pip install pandas). Downloads ~1.3 GB into data/ on
first run (resumes partial downloads). Results are checkpointed per
predictor to benchmarks/tgbl-flight.json, so an interrupted run continues
where it stopped; the human-readable table is benchmarks/tgbl-flight.md.

Usage:
    python examples/tgbl_flight_demo.py                # full run
    python examples/tgbl_flight_demo.py --sample 800   # quick smoke run
    python examples/tgbl_flight_demo.py --device cpu   # force CPU
"""

import argparse
import io
import json
import pathlib
import ssl
import time
import urllib.request
import zipfile

import networkx as nx
import numpy as np

from akanda_method import evaluate_matrix

URL = "https://object-arbutus.cloud.computecanada.ca/tgb/tgbl-flight-v2.zip"
ROOT = pathlib.Path(__file__).resolve().parent.parent
ZIP_PATH = ROOT / "data" / "tgbl-flight-v2.zip"
STATE_PATH = ROOT / "benchmarks" / "tgbl-flight.json"
MD_PATH = ROOT / "benchmarks" / "tgbl-flight.md"

TIME_COLS = ("timestamp", "ts", "time", "day")
SRC_COLS = ("src", "source", "u")
DST_COLS = ("dst", "destination", "target", "v")


def download():
    """Fetch the dataset zip, resuming a partial download if present."""
    ZIP_PATH.parent.mkdir(exist_ok=True)
    ctx = ssl.create_default_context()
    ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
    total = int(
        urllib.request.urlopen(
            urllib.request.Request(URL, method="HEAD"), context=ctx
        ).headers["Content-Length"]
    )
    have = ZIP_PATH.stat().st_size if ZIP_PATH.exists() else 0
    if have > total:
        raise RuntimeError(
            f"{ZIP_PATH} is larger ({have}) than the upstream file ({total}); "
            "delete it and rerun."
        )
    while have < total:
        print(f"downloading {URL} ({have / 1e6:.0f}/{total / 1e6:.0f} MB) ...")
        req = urllib.request.Request(URL, headers={"Range": f"bytes={have}-"})
        with urllib.request.urlopen(req, context=ctx) as resp, open(
            ZIP_PATH, "ab"
        ) as out:
            while chunk := resp.read(1 << 22):
                out.write(chunk)
        have = ZIP_PATH.stat().st_size
    print(f"dataset ready: {ZIP_PATH.name}, {total / 1e6:.0f} MB")


def load_events():
    """Return (t, u, v) int64 arrays of events, stably sorted by time."""
    import pandas as pd

    with zipfile.ZipFile(ZIP_PATH) as z:
        name = next(n for n in z.namelist() if "edgelist" in n.lower())
        print(f"reading {name} ...")
        with z.open(name) as fh:
            df = pd.read_csv(io.BufferedReader(fh, 1 << 22))
    df.columns = [c.strip().lower() for c in df.columns]
    tcol = next(c for c in TIME_COLS if c in df.columns)
    scol = next(c for c in SRC_COLS if c in df.columns)
    dcol = next(c for c in DST_COLS if c in df.columns)

    codes, _ = pd.factorize(
        pd.concat([df[scol], df[dcol]], ignore_index=True), sort=False
    )
    n = len(df)
    u = codes[:n].astype(np.int64)
    v = codes[n:].astype(np.int64)
    t = df[tcol].to_numpy()
    keep = u != v
    order = np.argsort(t[keep], kind="stable")
    return t[keep][order], u[keep][order], v[keep][order]


def unique_pairs(u, v):
    """Collapse events to unique undirected pairs (2-column int64 array)."""
    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    return np.unique(np.stack([lo, hi], axis=1), axis=0)


def build_split(t, u, v, sample=None, seed=42):
    """Paper protocol: 50/50 event split -> (train graph, test pair list)."""
    if sample:
        rng = np.random.default_rng(seed)
        keep_nodes = rng.choice(
            np.unique(np.concatenate([u, v])), size=sample, replace=False
        )
        mask = np.isin(u, keep_nodes) & np.isin(v, keep_nodes)
        t, u, v = t[mask], u[mask], v[mask]
        print(f"--sample {sample}: {mask.sum()} events kept")
    cut = round(len(t) / 2)
    train = unique_pairs(u[:cut], v[:cut])
    test = unique_pairs(u[cut:], v[cut:])
    G = nx.Graph()
    G.add_edges_from(train.tolist())
    return G, [tuple(p) for p in test.tolist()]


def katz_beta(G):
    """A safe Katz beta: min(0.001, half the spectral bound 1/lambda_max)."""
    A = nx.to_numpy_array(G, dtype=np.float32)
    x = np.ones(len(A), dtype=np.float32)
    for _ in range(30):
        x = A @ x
        x /= np.linalg.norm(x)
    lam = float(x @ (A @ x))
    return min(0.001, 0.5 / lam)


def run_predictor(train_G, test_edges, cent, sim, params, device, dtype):
    """Evaluate one predictor; on GPU OOM fall back to CPU."""
    t0 = time.perf_counter()
    try:
        r = evaluate_matrix(
            train_G, test_edges, centrality=cent, similarity=sim,
            dtype=dtype, device=device, **params,
        )
        dev = device
    except Exception as exc:  # cupy OOM or missing GPU -> CPU retry
        if device == "cpu" or "memory" not in str(exc).lower():
            raise
        print(f"  GPU failed ({type(exc).__name__}), retrying on CPU ...")
        r = evaluate_matrix(
            train_G, test_edges, centrality=cent, similarity=sim,
            dtype=dtype, device="cpu", **params,
        )
        dev = "cpu"
    return r, dev, time.perf_counter() - t0


def write_md(state, header, md_path):
    md_path.parent.mkdir(exist_ok=True)
    lines = [
        "# tgbl-flight benchmark",
        "",
        header,
        "",
        "| predictor | AUC-PR | baseline | lift | device | seconds |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in state["results"].items():
        lines.append(
            f"| {name} | {r['auc_pr']:.4f} | {r['baseline']:.5f} "
            f"| {r['auc_pr'] / r['baseline']:.1f}x | {r['device']} "
            f"| {r['seconds']:.0f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--fresh", action="store_true", help="ignore checkpoints")
    args = ap.parse_args()

    if args.device == "auto":
        try:
            import cupy

            args.device = "gpu" if cupy.cuda.runtime.getDeviceCount() else "cpu"
        except Exception:
            args.device = "cpu"
        print(f"device: {args.device}")

    download()
    t, u, v = load_events()
    train_G, test_edges = build_split(t, u, v, sample=args.sample)
    print(
        f"training graph: {train_G.number_of_nodes()} nodes, "
        f"{train_G.number_of_edges()} edges; "
        f"{len(test_edges)} unique test-period pairs"
    )

    beta = katz_beta(train_G)
    predictors = [
        ("RPR0.25 (standalone)", None, "rpr", {"alpha": 0.25}),
        ("DC1*DC2*RPR0.25^2", "degree", "rpr", {"alpha": 0.25}),
        ("MFI (standalone)", None, "mfi", {}),
        ("DC1*DC2*MFI^2", "degree", "mfi", {}),
        (f"Katz b={beta:.2e} (standalone)", None, "katz", {"beta": beta}),
        (f"DC1*DC2*Katz^2", "degree", "katz", {"beta": beta}),
        ("CN (standalone)", None, "cn", {}),
        ("DC1*DC2*CN^2", "degree", "cn", {}),
        ("DC1*DC2*1/sp^2", "degree", "shortest_path", {}),
    ]

    # Checkpointed results; sample runs use their own files so a smoke run
    # never clobbers full-run results.
    key = f"sample={args.sample or 'full'},dtype={args.dtype}"
    if args.sample:
        state_path = STATE_PATH.with_name(f"tgbl-flight-sample{args.sample}.json")
        md_path = MD_PATH.with_name(f"tgbl-flight-sample{args.sample}.md")
    else:
        state_path, md_path = STATE_PATH, MD_PATH
    state = {"key": key, "results": {}}
    if state_path.exists() and not args.fresh:
        prev = json.loads(state_path.read_text())
        if prev.get("key") == key:
            state = prev

    header = (
        f"Dataset: tgbl-flight-v2 ({key}). Protocol: paper Section 4.4 "
        f"(50/50 temporal event split, AUC-PR over all unlinked pairs; NOT "
        f"the TGB leaderboard protocol)."
    )
    print(f"\n{'predictor':<30}{'AUC-PR':>8}{'baseline':>10}{'lift':>7}"
          f"{'device':>8}{'sec':>7}")
    print("-" * 70)
    last = None
    for name, cent, sim, params in predictors:
        if name in state["results"]:
            r = state["results"][name]
            print(f"{name:<30}{r['auc_pr']:>8.4f}{r['baseline']:>10.5f}"
                  f"{r['auc_pr'] / r['baseline']:>6.1f}x{r['device']:>8}"
                  f"{r['seconds']:>7.0f}  (checkpoint)")
            continue
        res, dev, secs = run_predictor(
            train_G, test_edges, cent, sim, params, args.device, args.dtype
        )
        last = res
        state["results"][name] = {
            "auc_pr": res.auc_pr,
            "baseline": res.random_baseline,
            "device": dev,
            "seconds": secs,
        }
        state_path.parent.mkdir(exist_ok=True)
        state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
        write_md(state, header, md_path)
        print(f"{name:<30}{res.auc_pr:>8.4f}{res.random_baseline:>10.5f}"
              f"{res.auc_pr / res.random_baseline:>6.1f}x{dev:>8}"
              f"{secs:>7.0f}")

    if last is not None:
        print(f"\n({last.n_positives} new links among {last.n_candidates} "
              f"candidate pairs.)")
    print(f"results table: {md_path}")


if __name__ == "__main__":
    main()
