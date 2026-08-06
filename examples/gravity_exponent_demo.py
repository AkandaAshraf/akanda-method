"""Optimal distance exponent -- future work of the Physica A paper.

The Physica A paper (Section 6) notes that the squared distance in
Eq. 2 comes from the three spatial dimensions of the physical world and
asks whether "an order of one, three, four" might predict better, the
optimal order being "learnt from the ground truth of the data".

This script tests exactly that on the email-Eu-core-temporal network
(50/50 temporal split, paper protocol, AUC-PR over all unlinked pairs):
Score_n(u, v) = DC(u) * DC(v) * s(u, v)^n  for n in {1, 2, 3, 4}
(equivalently P*P/D^n with D = 1/s), for the two best similarity
measures from the link-prediction benchmarks (RPR 0.25 and MFI) and the
shortest-path distance. n = 2 is the paper's gravitational form.

Requires the email dataset (downloaded by email_eu_temporal_demo.py on
first run). Results: benchmarks/gravity-exponent.md.
"""

import itertools
import pathlib
import sys

import numpy as np
from sklearn.metrics import auc, precision_recall_curve

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import email_eu_temporal_demo as data  # noqa: E402

from akanda_method import centrality_scores, similarity_scores, temporal_split

ROOT = pathlib.Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "benchmarks" / "gravity-exponent.md"

EXPONENTS = (1, 2, 3, 4, 6, 8, 12)


def main():
    edges = data.load_edges()
    train_G, test_edges = temporal_split(edges, ratio=0.5)
    nodes = list(train_G.nodes())
    candidates = [
        (u, v) for u, v in itertools.combinations(nodes, 2)
        if not train_G.has_edge(u, v)
    ]
    pos = {
        frozenset((u, v)) for u, v in test_edges
        if u != v and train_G.has_node(u) and train_G.has_node(v)
        and not train_G.has_edge(u, v)
    }
    y_true = np.fromiter(
        (frozenset(p) in pos for p in candidates), bool, len(candidates)
    )
    print(f"email-Eu-core: {train_G.number_of_nodes()} nodes, "
          f"{len(candidates)} candidates, {int(y_true.sum())} positives "
          f"(baseline {y_true.mean():.5f})")

    deg = centrality_scores(train_G, "degree")
    mass = np.array([deg[u] * deg[v] for u, v in candidates])

    measures = {
        "DC*DC*RPR0.25^n": ("rpr", {"alpha": 0.25}, False),
        "DC*DC*MFI^n": ("mfi", {}, False),
        "DC*DC/sp^n": ("shortest_path", {}, True),
    }
    results = {}
    for label, (kind, params, is_distance) in measures.items():
        s = similarity_scores(train_G, kind, pairs=candidates, **params)
        vals = np.array([s[p] for p in candidates])
        results[label] = {}
        for n in EXPONENTS:
            with np.errstate(divide="ignore"):
                score = mass / vals**n if is_distance else mass * vals**n
            score[~np.isfinite(score)] = 0.0
            precision, recall, _ = precision_recall_curve(y_true, score)
            results[label][n] = float(auc(recall, precision))
        best = max(results[label], key=results[label].get)
        print(f"{label:<18}" + "".join(
            f"  n={n}: {results[label][n]:.4f}" for n in EXPONENTS
        ) + f"   best: n={best}")

    lines = [
        "# Optimal distance exponent (Physica A future work)",
        "",
        "Score_n = DC*DC*s^n on email-Eu-core-temporal (paper protocol, "
        "AUC-PR over all unlinked pairs; n=2 is the paper's gravitational "
        f"form; random baseline {y_true.mean():.5f}).",
        "",
        "| predictor | " + " | ".join(f"n={n}" for n in EXPONENTS) + " | best |",
        "|---|" + "---|" * (len(EXPONENTS) + 1),
    ]
    for label, r in results.items():
        best = max(r, key=r.get)
        row = " | ".join(
            (f"**{r[n]:.4f}**" if n == best else f"{r[n]:.4f}")
            for n in EXPONENTS
        )
        lines.append(f"| {label} | {row} | n={best} |")
    MD_PATH.parent.mkdir(exist_ok=True)
    MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"results table: {MD_PATH}")


if __name__ == "__main__":
    main()
