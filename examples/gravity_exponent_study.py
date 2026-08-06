"""Multi-dataset study of the optimal distance exponent.

Extends examples/gravity_exponent_demo.py (single dataset) to the study
proposed in Section 6 of the Physica A paper: is the optimal order n of

    Score_n(u, v) = DC(u) * DC(v) * s(u, v)^n      (n = 2 is Eq. 2)

universal across networks, or a per-network geometric property? Note the
two-exponent family (DC(u)*DC(v))^m * s^n is ranking-equivalent to m = 1
with exponent n/m, so this one-dimensional sweep covers it entirely.

Datasets (spanning the genres of the 2019 paper): Zachary's karate club
(random holdouts), email-Eu-core-temporal (SNAP), CollegeMsg (SNAP -- a
dataset of the original paper), soc-sign-bitcoin-otc (SNAP trust
network), SocioPatterns infectious (face-to-face contacts, netzschleuder
mirror), and TGB tgbl-flight. Temporal datasets use the paper protocol
at ratios 0.4/0.5/0.6 (robustness); AUC-PR over all unlinked pairs.
Measures: RPR(0.25) and MFI, the strongest combinations from the
link-prediction benchmarks.

Every (dataset, measure, ratio, n) cell is checkpointed to
benchmarks/gravity-exponent-study.json; rerunning resumes. Results table:
benchmarks/gravity-exponent-study.md.
"""

import argparse
import gzip
import io
import json
import pathlib
import ssl
import sys
import time
import urllib.request
import zipfile

import networkx as nx
import numpy as np
from sklearn.metrics import auc, precision_recall_curve

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from akanda_method import holdout_split, temporal_split  # noqa: E402
from akanda_method._xp_core import mfi_matrix, rpr_matrix  # noqa: E402
from akanda_method._util import node_index, simple_graph  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
STATE_PATH = ROOT / "benchmarks" / "gravity-exponent-study.json"
MD_PATH = ROOT / "benchmarks" / "gravity-exponent-study.md"

EXPONENTS = [round(x, 1) for x in np.arange(1.0, 8.5, 0.5)]
EXPONENTS_BIG = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]  # tgbl-flight
RATIOS = (0.4, 0.5, 0.6)
MEASURES = {"rpr": lambda xp, A: rpr_matrix(xp, A, alpha=0.25),
            "mfi": lambda xp, A: mfi_matrix(xp, A)}


def _ctx():
    ctx = ssl.create_default_context()
    ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
    return ctx


def _fetch(url, fname):
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / fname
    if not path.exists():
        print(f"  downloading {url} ...")
        with urllib.request.urlopen(url, context=_ctx()) as r:
            path.write_bytes(r.read())
    return path


# --------------------------------------------------------------- loaders --
# Each returns a list of (u, v, t) events, or None for untimestamped.


def load_email():
    import email_eu_temporal_demo as d
    return d.load_edges()


def load_collegemsg():
    path = _fetch("https://snap.stanford.edu/data/CollegeMsg.txt.gz",
                  "CollegeMsg.txt.gz")
    out = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            u, v, t = line.split()
            if u != v:
                out.append((int(u), int(v), int(t)))
    return out


def load_bitcoin_otc():
    path = _fetch("https://snap.stanford.edu/data/soc-sign-bitcoinotc.csv.gz",
                  "soc-sign-bitcoinotc.csv.gz")
    out = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            u, v, _rating, t = line.strip().split(",")
            if u != v:
                out.append((int(u), int(v), float(t)))
    return out


def load_infectious():
    url = ("https://networks.skewed.de/net/sp_infectious/files/"
           "sp_infectious.csv.zip")
    path = _fetch(url, "sp_infectious.csv.zip")
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if "edges" in n.lower())
        text = z.read(name).decode()
    out = []
    for line in text.strip().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = [p for p in line.replace(",", " ").split() if p]
        if len(parts) < 2 or not parts[0].lstrip("-").isdigit():
            continue
        u, v = int(parts[0]), int(parts[1])
        t = float(parts[2]) if len(parts) > 2 else 0.0
        if u != v:
            out.append((u, v, t))
    return out


def load_flight():
    import tgbl_flight_demo as d
    d.download()
    t, u, v = d.load_events()
    return list(zip(u.tolist(), v.tolist(), t.tolist()))


DATASETS = {
    # name: (loader, genre, exponents, use_gpu)
    "karate": (None, "friendship (classic)", EXPONENTS, False),
    "email-Eu-core": (load_email, "institution email", EXPONENTS, False),
    "CollegeMsg": (load_collegemsg, "online social messages", EXPONENTS, False),
    "bitcoin-otc": (load_bitcoin_otc, "trust network", EXPONENTS, True),
    "infectious": (load_infectious, "face-to-face contact", EXPONENTS, False),
    "tgbl-flight": (load_flight, "flight network", EXPONENTS_BIG, True),
}


# ----------------------------------------------------------------- sweep --


def get_xp(use_gpu):
    if use_gpu:
        try:
            import cupy
            if cupy.cuda.runtime.getDeviceCount():
                return cupy
        except Exception:
            pass
    return np


def _prepare(train_G, test_edges, use_gpu):
    """Shared setup: (xp, A, cand mask, host y_true, mass-on-candidates)."""
    xp = get_xp(use_gpu)
    H = simple_graph(train_G)
    nodes, idx = node_index(H)
    n = len(nodes)
    dt = np.float32 if n > 3000 else np.float64

    A_np = np.zeros((n, n), dtype=dt)
    for u, v in H.edges():
        A_np[idx[u], idx[v]] = A_np[idx[v], idx[u]] = 1.0
    A = xp.asarray(A_np)
    cand = xp.triu(A == 0, k=1)

    pos = {frozenset((u, v)) for u, v in test_edges
           if u != v and u in idx and v in idx and not H.has_edge(u, v)}
    P = np.zeros((n, n), dtype=bool)
    for fs in pos:
        u, v = tuple(fs)
        i, j = sorted((idx[u], idx[v]))
        P[i, j] = True
    y_true = xp.asarray(P)[cand]
    y_true = y_true.get() if hasattr(y_true, "get") else y_true

    deg = A.sum(1)
    mass = (deg[:, None] * deg[None, :])[cand]
    return xp, A, cand, y_true, mass


def _auc_pr(y_true, y):
    y = y.get() if hasattr(y, "get") else y
    y = np.nan_to_num(y, posinf=0.0, neginf=0.0)
    precision, recall, _ = precision_recall_curve(y_true, y)
    return float(auc(recall, precision))


def sweep_curve(train_G, test_edges, exponents, use_gpu):
    """AUC-PR per (measure, n) for DC*DC*s^n over all unlinked pairs."""
    xp, A, cand, y_true, mass = _prepare(train_G, test_edges, use_gpu)
    if not y_true.any():
        return None, 0.0
    out = {}
    for mname, func in MEASURES.items():
        S = func(xp, A)[cand]
        for expo in exponents:
            out[(mname, expo)] = _auc_pr(y_true, mass * S**expo)
        del S
    return out, float(y_true.mean())


def baseline_curve(train_G, test_edges, use_gpu):
    """Family-endpoint baselines: PA (n=0, mass only) and standalone s
    (the n -> infinity limit)."""
    xp, A, cand, y_true, mass = _prepare(train_G, test_edges, use_gpu)
    if not y_true.any():
        return None
    out = {"pa": _auc_pr(y_true, mass)}
    for mname, func in MEASURES.items():
        out[f"{mname}_alone"] = _auc_pr(y_true, func(xp, A)[cand])
    return out


def net_stats(G):
    n, m = G.number_of_nodes(), G.number_of_edges()
    deg = np.array([d for _, d in G.degree()], dtype=float)
    het = float((deg**2).mean() / max(deg.mean() ** 2, 1e-12))
    if n <= 6000:
        clust = nx.average_clustering(G)
    else:
        from networkx.algorithms.approximation import average_clustering
        clust = average_clustering(G, trials=2000, seed=1)
    rng = np.random.default_rng(1)
    giant = G.subgraph(max(nx.connected_components(G), key=len))
    src = rng.choice(list(giant.nodes()), size=min(80, len(giant)), replace=False)
    plens = [np.mean(list(nx.single_source_shortest_path_length(giant, s).values()))
             for s in src]
    return {"nodes": n, "edges": m, "density": 2 * m / (n * (n - 1)),
            "clustering": round(float(clust), 3),
            "avg_path": round(float(np.mean(plens)), 2),
            "deg_het": round(het, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    args = ap.parse_args()

    state = {"cells": {}, "stats": {}, "baselines": {}}
    if STATE_PATH.exists():
        state = json.loads(STATE_PATH.read_text())

    def save():
        STATE_PATH.parent.mkdir(exist_ok=True)
        STATE_PATH.write_text(json.dumps(state, indent=1))

    for name in args.datasets:
        loader, genre, exponents, use_gpu = DATASETS[name]
        done_key = f"{name}|done"
        tags = ([f"seed{s}" for s in range(10)] if name == "karate"
                else [f"r{r}" for r in RATIOS])
        sweep_needed = state["cells"].get(done_key) is not True
        base_needed = any(f"{name}|{t}|base" not in state["cells"] for t in tags)
        if not sweep_needed and not base_needed:
            print(f"{name}: checkpointed, skipping")
            continue
        print(f"== {name} ({genre}) ==")
        t0 = time.perf_counter()
        try:
            if name == "karate":
                splits = [holdout_split(nx.karate_club_graph(), 0.2, seed=s)
                          for s in range(10)]
            else:
                events = loader()
                splits = [temporal_split(events, ratio=r) for r in RATIOS]
        except Exception as exc:
            print(f"  SKIPPED (load failed: {type(exc).__name__}: {exc})")
            state["cells"][done_key] = f"skipped: {exc}"
            save()
            continue

        state["stats"][name] = {**net_stats(splits[0][0]), "genre": genre}
        for (train_G, test_edges), tag in zip(splits, tags):
            cell_key = f"{name}|{tag}"
            if cell_key not in state["cells"]:
                curve, baseline = sweep_curve(
                    train_G, test_edges, exponents, use_gpu)
                state["cells"][cell_key] = (
                    {f"{m}|{e}": v for (m, e), v in curve.items()}
                    if curve else None)
                state["baselines"][cell_key] = baseline
                save()
                print(f"  {tag}: done ({time.perf_counter() - t0:.0f}s elapsed)")
            if f"{cell_key}|base" not in state["cells"]:
                state["cells"][f"{cell_key}|base"] = baseline_curve(
                    train_G, test_edges, use_gpu)
                save()
                print(f"  {tag} baselines: done "
                      f"({time.perf_counter() - t0:.0f}s elapsed)")
        state["cells"][done_key] = True
        save()

    # ------------------------------------------------------------ report --
    lines = ["# Optimal distance exponent across datasets",
             "",
             "Score_n = DC*DC*s^n (paper Eq. 2 has n = 2). AUC-PR over all "
             "unlinked pairs, paper protocol; temporal datasets at split "
             "ratios 0.4/0.5/0.6, karate over 10 random holdouts. Optimal n "
             "is the argmax of the mean curve; 'n=2 -> best' shows the "
             "AUC-PR gain of the optimum over the paper's quadratic form.",
             ""]
    summary = []
    for name in DATASETS:
        cells = [v for k, v in state["cells"].items()
                 if k.startswith(f"{name}|") and not k.endswith("|base")
                 and isinstance(v, dict)]
        bases = [v for k, v in state["cells"].items()
                 if k.startswith(f"{name}|") and k.endswith("|base")
                 and isinstance(v, dict)]
        if not cells:
            continue
        st = state["stats"].get(name, {})
        pa = (round(float(np.mean([b["pa"] for b in bases])), 4)
              if bases else None)
        for mname in MEASURES:
            grids = {}
            for c in cells:
                for key, v in c.items():
                    m, e = key.split("|")
                    if m == mname:
                        grids.setdefault(float(e), []).append(v)
            mean_curve = {e: float(np.mean(v)) for e, v in sorted(grids.items())}
            best_n = max(mean_curve, key=mean_curve.get)
            alone = (round(float(np.mean([b[f"{mname}_alone"] for b in bases])), 4)
                     if bases else None)
            summary.append({
                "dataset": name, "measure": mname, **st,
                "best_n": best_n, "pa": pa, "alone": alone,
                "auc_n2": round(mean_curve.get(2.0, float("nan")), 4),
                "auc_best": round(mean_curve[best_n], 4),
                "curve": {str(e): round(v, 4) for e, v in mean_curve.items()},
            })
    lines += ["| dataset | genre | nodes | clustering | deg het | measure "
              "| PA (n=0) | AUC n=2 | AUC best | best n | s alone (n=inf) "
              "| gain vs n=2 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        gain = (r["auc_best"] / r["auc_n2"] - 1) * 100 if r["auc_n2"] else 0
        lines.append(
            f"| {r['dataset']} | {r.get('genre','')} | {r.get('nodes','')} "
            f"| {r.get('clustering','')} | {r.get('deg_het','')} "
            f"| {r['measure']} | {r['pa']} | {r['auc_n2']} "
            f"| **{r['auc_best']}** | **{r['best_n']:g}** | {r['alone']} "
            f"| {gain:+.1f}% |")
    lines += ["", "## Full mean curves", ""]
    for r in summary:
        lines.append(f"- **{r['dataset']} / {r['measure']}**: " + ", ".join(
            f"n={e}: {v}" for e, v in r["curve"].items()))
    MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nresults table: {MD_PATH}")


if __name__ == "__main__":
    main()
