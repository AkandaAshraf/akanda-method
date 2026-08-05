"""Karate-club walkthrough of the Akanda method.

Holds out 20% of Zachary's karate club edges, then evaluates a handful of
gravitational predictors (paper naming: ``DC1*DC2*MFI^2`` etc.) by AUC-PR
against the random-predictor baseline.

Run with:

    python examples/karate_demo.py
"""

import networkx as nx

from akanda_method import evaluate, holdout_split

PREDICTORS = [
    ("MFI (standalone)", None, "mfi", {}),
    ("DC1*DC2*MFI^2", "degree", "mfi", {}),
    ("CC1*CC2*MFI^2", "closeness", "mfi", {}),
    ("DC1*DC2*RPR0.25^2", "degree", "rpr", {"alpha": 0.25}),
    ("DC1*DC2*1/sp^2", "degree", "shortest_path", {}),
    ("Katz0.05 (standalone)", None, "katz", {"beta": 0.05}),
]


def main():
    G = nx.karate_club_graph()
    train_G, test_edges = holdout_split(G, fraction=0.2, seed=42)
    print(
        f"Karate club: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges; "
        f"training on {train_G.number_of_edges()}, "
        f"predicting {len(test_edges)} held-out edges.\n"
    )

    header = f"{'predictor':<24} {'AUC-PR':>8} {'baseline':>9} {'lift':>6}"
    print(header)
    print("-" * len(header))
    for name, cent, sim, params in PREDICTORS:
        res = evaluate(
            train_G, test_edges, centrality=cent, similarity=sim, **params
        )
        lift = res.auc_pr / res.random_baseline if res.random_baseline else float("nan")
        print(
            f"{name:<24} {res.auc_pr:>8.4f} {res.random_baseline:>9.4f} "
            f"{lift:>5.1f}x"
        )
    print(
        f"\n({res.n_positives} positives among {res.n_candidates} candidate "
        f"pairs; random baseline = positives / candidates.)"
    )


if __name__ == "__main__":
    main()
