"""Temporal t -> t+1 evaluation on a modern dataset: email-Eu-core-temporal.

The network records 332k timestamped emails between 986 members of a European
research institution over ~803 days (SNAP: snap.stanford.edu/data/email-Eu-core-temporal.html).
The first half of the events (by time) forms the training graph at time t; the
task is to predict which unlinked pairs gain an edge in the second half (t+1)
-- the protocol of Section 4.4 of the paper.

Downloads the dataset (~10 MB) into data/ on first run.
"""

import gzip
import pathlib
import shutil
import ssl
import urllib.request

from akanda_method import evaluate, temporal_split

URL = "https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz"
DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"


def load_edges():
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / "email-Eu-core-temporal.txt.gz"
    if not path.exists():
        print(f"downloading {URL} ...")
        # snap.stanford.edu's CA certificate fails the strict X.509 checks
        # that Python 3.13+ enables by default; keep verification on but
        # drop only the strictness flag.
        ctx = ssl.create_default_context()
        ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
        with urllib.request.urlopen(URL, context=ctx) as resp, open(path, "wb") as out:
            shutil.copyfileobj(resp, out)
    edges = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            u, v, t = line.split()
            if u != v:  # drop self-emails
                edges.append((int(u), int(v), int(t)))
    return edges


def main():
    edges = load_edges()
    train_G, test_edges = temporal_split(edges, ratio=0.5)
    print(
        f"email-Eu-core-temporal: {len(edges)} timestamped events; "
        f"training graph {train_G.number_of_nodes()} nodes / "
        f"{train_G.number_of_edges()} edges, {len(test_edges)} test-period pairs."
    )

    # Standalone similarity vs. its gravitational combination, per the paper's
    # Inequality (18) comparison, plus the centrality/shortest-path baseline.
    predictors = [
        ("RPR0.25 (standalone)", None, "rpr", {"alpha": 0.25}),
        ("DC1*DC2*RPR0.25^2", "degree", "rpr", {"alpha": 0.25}),
        ("MFI (standalone)", None, "mfi", {}),
        ("DC1*DC2*MFI^2", "degree", "mfi", {}),
        ("Katz b=0.001 (standalone)", None, "katz", {"beta": 0.001}),
        ("DC1*DC2*Katz^2", "degree", "katz", {"beta": 0.001}),
        ("DC1*DC2*1/sp^2", "degree", "shortest_path", {}),
    ]

    print(f"\n{'predictor':<28}{'AUC-PR':>8}{'baseline':>10}{'lift':>7}")
    print("-" * 53)
    result = None
    for name, cent, sim, params in predictors:
        result = evaluate(train_G, test_edges, centrality=cent, similarity=sim, **params)
        lift = result.auc_pr / result.random_baseline
        print(
            f"{name:<28}{result.auc_pr:>8.4f}{result.random_baseline:>10.4f}"
            f"{lift:>6.1f}x"
        )

    print(
        f"\n({result.n_positives} new links among {result.n_candidates} "
        f"candidate pairs; random baseline = positives / candidates.)"
    )


if __name__ == "__main__":
    main()
