# Using the Akanda method

A practical guide to installing and using `akanda-method`, the reference
implementation of the physics-inspired link-prediction method

    Score(vi, vj) ∝ P(vi) · P(vj) / D(vi, vj)²

where `P` is a vertex centrality (the "mass" of a node) and `D` a
dissimilarity between two nodes (the "distance"): the shortest path length, or
the inverse of a similarity score such as Katz or Rooted PageRank. The
gravitational "attraction" between two unlinked nodes ranks how likely they
are to become connected. See [METHOD.md](METHOD.md) for the exact formulas.

## The papers

| | |
|---|---|
| **Journal paper** | A. Wahid-Ul-Ashraf, M. Budka, K. Musial, *How to predict social relationships — Physics-inspired approach to link prediction*, **Physica A** 523 (2019) 1110–1129 — [DOI 10.1016/j.physa.2019.04.246](https://doi.org/10.1016/j.physa.2019.04.246) · [open access (CC BY) at ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0378437119306193) |
| **Conference paper** | A. Wahid-Ul-Ashraf, M. Budka, K. Musial-Gabrys, *Newton's gravitational law for link prediction in social networks*, **COMPLEX NETWORKS 2017**, Springer, pp. 93–104 — [DOI 10.1007/978-3-319-72150-7_8](https://doi.org/10.1007/978-3-319-72150-7_8) · [Springer chapter](https://link.springer.com/chapter/10.1007/978-3-319-72150-7_8) |
| **Companion paper (GNN augmentation)** | A. Wahid-Ul-Ashraf, M. Budka, K. Musial, *Simulation and Augmentation of Social Networks for Building Deep Learning Models* — [arXiv:1905.09087](https://arxiv.org/abs/1905.09087). Uses the gravity similarity ("Graph Gravity", its Eq. 22) and Katz/RPR to augment the graph fed to a graph neural network (a GCN), improving node-classification accuracy; reproduced on Cora in [examples/gcn_augmentation_demo.py](../examples/gcn_augmentation_demo.py), and packaged as [gnn-augment](https://github.com/AkandaAshraf/gnn-augment) |
| **Open-access repository copies** | Bournemouth University research repository: [eprints 30084](https://eprints.bournemouth.ac.uk/30084/), [eprints 32191](https://eprints.bournemouth.ac.uk/32191/) |
| **PDFs in this repository** | [docs/paper/](paper/) — the CC-BY published Physica A article, the COMPLEX NETWORKS 2017 accepted manuscript, and the arXiv companion paper |

BibTeX entries are at the [end of this document](#citing).

## Installation

### CPU (all platforms)

From a clone of this repository:

```bash
pip install -e .                  # development install
```

or build and install a wheel:

```bash
pip install build
python -m build                   # writes dist/akanda_method-<version>-py3-none-any.whl
pip install dist/akanda_method-*.whl
```

Requires Python ≥ 3.10. Dependencies: `networkx`, `numpy`, `scikit-learn`
(installed automatically). Verify:

```bash
python -c "import akanda_method; print(akanda_method.__version__)"
```

### GPU (optional, NVIDIA CUDA 12)

The vectorized evaluator `evaluate_matrix` can run on a CUDA GPU through
[CuPy](https://cupy.dev):

```bash
pip install -e .[gpu]             # adds cupy-cuda12x
```

CuPy needs CUDA 12 libraries at runtime. If you have a **CUDA 12 toolkit**
installed system-wide, nothing more is needed. If you have **no toolkit, or an
older one** (CUDA ≤ 11 — common on machines with older TensorFlow/PyTorch
setups), install the self-contained CUDA 12 runtime wheels into the same
environment; they take priority over the system toolkit:

```bash
pip install nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 \
            nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-curand-cu12 \
            nvidia-cufft-cu12 nvidia-nvjitlink-cu12
```

Symptom of the version clash this fixes: an `NVRTC_ERROR_COMPILATION` /
`"CUDA versions below 12 are not supported"` error on the first CuPy
operation. A `UserWarning: CUDA path could not be detected` at import time is
harmless with the pip wheels. Verify the GPU works:

```bash
python -c "import cupy; x = cupy.random.rand(1000, 1000); print(cupy.linalg.inv(x).shape)"
```

`akanda-method` never *requires* the GPU: `device="auto"` silently falls back
to NumPy when CuPy is missing, and everything is importable and correct on
CPU-only machines.

## Scoring links

```python
import networkx as nx
from akanda_method import akanda_score, rank_links

G = nx.karate_club_graph()

# All unlinked pairs, degree centrality as mass, inverse MFI as distance
scores = akanda_score(G, centrality="degree", similarity="mfi")
for (u, v), s in rank_links(scores)[:10]:
    print(u, v, s)
```

- `pairs=[(u, v), ...]` scores an explicit list of pairs instead of all
  unlinked pairs.
- `centrality=None` gives the *standalone* similarity predictor (no mass term).
- `gravitational_constant="normalized"` applies Eq. 3 of the paper, scaling
  scores into [0, 1]; the default `1.0` leaves rankings unchanged.
- Graphs are treated as **simple and undirected**: parallel edges collapse,
  self-loops and edge weights are ignored. Node labels can be any hashable.

### Centralities (mass)

| kind | aliases | notes |
|---|---|---|
| `"degree"` | `"dc"` | raw degree |
| `"closeness"` | `"cc"` | paper/igraph convention: unreachable pairs count as \|V\| (differs from NetworkX's default) |
| `"betweenness"` | `"bc"` | expensive on large graphs (see performance notes) |

### Similarities (inverse → distance)

| kind | aliases | parameters | notes |
|---|---|---|---|
| `"common_neighbors"` | `"cn"` | — | Eq. 6 |
| `"jaccard"` | `"jc"` | — | Eq. 7 |
| `"adamic_adar"` | `"aa"` | — | Eq. 8 |
| `"preferential_attachment"` | `"pa"` | — | Eq. 9; used standalone in the paper |
| `"katz"` | — | `beta` (must be < 1/λ_max, else `ValueError`) | Eq. 10 |
| `"rpr"` | — | `alpha` (restart probability; paper used 0.15, 0.25) | Rooted PageRank, symmetrised |
| `"act"` | — | — | average commute time; cross-component pairs score 0 |
| `"actn"` | — | — | ACT normalised by the stationary distribution |
| `"psinlap"` | — | — | Laplacian pseudoinverse kernel; can be negative — such pairs rank below zero (signed square) |
| `"lpi"` | — | `epsilon` (paper: 0.01, 0.02) | Local Path Index, Eq. 13 |
| `"lgi"` | — | `theta` (paper: 0.5, 0.7) | Leicht–Holme–Newman Global Index, Eq. 14 |
| `"mfi"` | — | — | Matrix Forest Index, Eq. 15 |
| `"shortest_path"` | `"sp"` | — | used *directly* as distance (not inverted) |

Parameters are passed as keyword arguments wherever a similarity kind is
accepted: `akanda_score(G, similarity="rpr", alpha=0.25)`. Individual measures
are also available directly via `similarity_scores(G, kind, ...)` and
`centrality_scores(G, kind)`.

In the paper's notation, `akanda_score(G, centrality="degree",
similarity="mfi")` is the predictor `DC1*DC2*MFI^2`, and
`similarity="shortest_path"` gives `DC1*DC2*1/sp^2`.

## Evaluating predictors

The paper's protocol: split a timestamped network in two, train on part 1,
and measure the Area Under the Precision–Recall Curve over **all** unlinked
node pairs, with part 2 as ground truth.

```python
from akanda_method import evaluate, temporal_split, holdout_split

# edges = iterable of (u, v, timestamp)
train_G, test_edges = temporal_split(edges, ratio=0.5)     # by time
# or, for untimestamped graphs:
train_G, test_edges = holdout_split(G, fraction=0.2, seed=42)

result = evaluate(train_G, test_edges,
                  centrality="degree", similarity="rpr", alpha=0.25)
print(result.auc_pr, result.random_baseline,
      result.n_positives, result.n_candidates)
```

`random_baseline` is the AUC-PR of a random predictor (= class prevalence);
report lifts (`auc_pr / random_baseline`) when comparing across datasets.

### CPU vs GPU: which evaluator to use

Two evaluators, **identical protocol and results** (verified to ~1e-9
relative in float64):

| | `evaluate` | `evaluate_matrix` |
|---|---|---|
| implementation | per-pair dicts | dense matrix algebra |
| devices | CPU | CPU (NumPy) or GPU (CuPy) |
| returns per-pair `scores` dict | yes | no (`scores=None`) |
| comfortable graph size | ≲ 2–3k nodes | ≲ 25k nodes (float32) |
| typical use | small graphs, inspecting individual scores | benchmarks, large graphs |

```python
from akanda_method import evaluate_matrix

result = evaluate_matrix(
    train_G, test_edges,
    centrality="degree", similarity="rpr", alpha=0.25,
    dtype="float32",    # halves memory vs the float64 default
    device="auto",      # "auto" | "cpu" | "gpu"
)
```

Memory guidance for `evaluate_matrix`: peak ≈ `5 · N² · itemsize` bytes
(≈ 6.5 GB at N = 18k in float32) — an 8 GB GPU or well-provisioned CPU
handles ~25k nodes. Beyond that, subsample, or score selected `pairs=` with
the dict API.

## Examples

All examples download their datasets automatically into `data/` (gitignored)
and run from the repository root:

Link prediction:

```bash
python examples/karate_demo.py            # instant; Zachary's karate club
python examples/email_eu_temporal_demo.py # ~1 min; 986-node email network (SNAP)
python examples/tgbl_flight_demo.py       # ~15 min GPU; 1.3 GB download; 16.7k airports
python examples/tgbl_flight_demo.py --sample 800 --device cpu   # quick CPU smoke run
```

GCN augmentation (the companion paper, arXiv:1905.09087; these two
additionally require PyTorch — `pip install torch`, or the CUDA build from
[pytorch.org](https://pytorch.org) for GPU training):

```bash
python examples/gcn_augmentation_demo.py   # Katz/RPR/Graph-Gravity GCN variants on Cora
python examples/gcn_future_directions.py   # validation threshold selection + depth sweep
```

Distance-exponent studies (Physica A §6's open question):

```bash
python examples/gravity_exponent_demo.py   # ~1 min; exponent sweep on email-Eu-core
python examples/gravity_exponent_study.py  # six-dataset study (~1 h full, GPU for flight)
```

The long-running scripts (`tgbl_flight_demo`, `gcn_*`, `gravity_exponent_study`)
checkpoint results to `benchmarks/*.json`, so an interrupted run resumes
where it stopped.

## Results

All runs use the paper's protocol (temporal or holdout split, AUC-PR over all
unlinked pairs; "lift" = AUC-PR / random baseline). Full tables live in
[../benchmarks/](../benchmarks/).

### Zachary's karate club (34 nodes; 20% random holdout, seed 42)

| predictor | AUC-PR | lift |
|---|---|---|
| MFI (standalone) | 0.0604 | 1.9× |
| DC1\*DC2\*MFI² | 0.1474 | 4.6× |
| CC1\*CC2\*MFI² | 0.0816 | 2.5× |
| **DC1\*DC2\*RPR0.25²** | **0.2104** | **6.6×** |
| DC1\*DC2\*1/sp² | 0.1227 | 3.8× |
| Katz 0.05 (standalone) | 0.0982 | 3.1× |

### email-Eu-core-temporal (SNAP; 865 training nodes, 332k timestamped emails, 50/50 temporal split)

| predictor | AUC-PR | lift |
|---|---|---|
| RPR0.25 (standalone) | 0.0979 | 8.5× |
| **DC1\*DC2\*RPR0.25²** | **0.1217** | **10.6×** |
| MFI (standalone) | 0.0745 | 6.5× |
| DC1\*DC2\*MFI² | 0.0978 | 8.5× |
| Katz β=0.001 (standalone) | 0.1308 | 11.4× |
| DC1\*DC2\*Katz² | 0.1132 | 9.9× |
| DC1\*DC2\*1/sp² | 0.0752 | 6.6× |

### tgbl-flight (Temporal Graph Benchmark; 16,705 airports, 1.05M training routes, 2019–2022; 138.5M candidate pairs per predictor; RTX 3070 Laptop, float32)

| predictor | AUC-PR | lift | seconds |
|---|---|---|---|
| RPR0.25 (standalone) | 0.1028 | 22.4× | 57 |
| **DC1\*DC2\*RPR0.25²** | **0.1452** | **31.7×** | 59 |
| MFI (standalone) | 0.0357 | 7.8× | 54 |
| DC1\*DC2\*MFI² | 0.0813 | 17.7× | 57 |
| Katz β=9.2e-4 (standalone) | 0.1220 | 26.6× | 190 |
| DC1\*DC2\*Katz² | 0.1043 | 22.7× | 180 |
| CN (standalone) | 0.1439 | 31.4× | 19 |
| DC1\*DC2\*CN² | 0.1175 | 25.6× | 24 |
| DC1\*DC2\*1/sp² | 0.0611 | 13.3× | 44 |

### GNN (GCN) augmentation on Cora (companion paper, arXiv:1905.09087)

Replacing the graph convolutional network (GCN, a graph neural network)
adjacency with an augmented node-similarity matrix
(paper §8.2/§9.1) on the Cora citation network — 2-layer Kipf–Welling GCN,
10 random splits ([examples/gcn_augmentation_demo.py](../examples/gcn_augmentation_demo.py)):

| model | accuracy | Δ vs vanilla |
|---|---|---|
| FTvanilla (original GCN) | 0.8004 ± 0.0108 | — |
| **FTRPR 0.0–0.5** | **0.8089 ± 0.0131** | **+0.0085** (t(9)=2.88, p<0.05, 8/10 splits) |
| SFTkatz auto | 0.8009 ± 0.0138 | +0.0005 |
| FTGG 0.0–1.0 | 0.7897 ± 0.0092 | −0.0107 |

The RPR-augmented representative significantly beats the original GCN on
Cora; the gravity (GG) variant does not transfer to this citation network —
matching the companion paper's finding that the best similarity measure is
network-dependent (its wins were on friendship-style simulated graphs).
Full table: [../benchmarks/gcn-augmentation-cora.md](../benchmarks/gcn-augmentation-cora.md).

Follow-ups to both papers' stated future directions are also implemented and
measured: validation-based threshold selection and a depth sweep
([../benchmarks/gcn-future-directions.md](../benchmarks/gcn-future-directions.md)),
and the optimal distance exponent of the gravity formula — a six-dataset
study confirming the paper's §6 conjecture: the optimal order is a
**per-network property (n ≈ 1–5.5), guided by the clustering coefficient**
([../benchmarks/gravity-exponent-study.md](../benchmarks/gravity-exponent-study.md)).

**Consistent pattern across all three datasets** — and it mirrors the paper's
findings on data that did not exist when the paper was written: the
gravitational combination improves Rooted PageRank and MFI substantially
(`DC1*DC2*RPR0.25^2` is the best predictor everywhere), while the Katz
combination does *not* beat standalone Katz, exactly as reported in
Section 5.1.1 of the Physica A paper.

## Performance notes

- Similarity matrices are dense: O(N²) memory, O(N³) time for the spectral
  measures (Katz, MFI, ACT/ACTN/PsInLap, LGI). The GPU path accelerates these
  10–50×; at N = 16.7k each predictor above evaluated in 19–190 s.
- `betweenness`/`closeness` centralities are computed exactly on the CPU
  (O(V·E)); on graphs beyond ~10k nodes prefer `degree` — which is also the
  mass in the paper's strongest combinations.
- Million-node graphs do not fit any dense representation (a 1M×1M float64
  matrix is 8 TB); a sparse, sampled-negatives evaluation mode is the natural
  extension for those.

## Reproducibility

The original experiment code is lost; this package was re-implemented from
the papers. Qualitative findings reproduce (see the results above); the exact
AUC values in the paper's Tables 2–13 are not expected to, for reasons
detailed in [METHOD.md §7](METHOD.md#7-reproducibility-of-the-papers-exact-numbers).

## Citing

```bibtex
@article{WahidUlAshraf2019gravity,
  title   = {How to predict social relationships --- Physics-inspired
             approach to link prediction},
  author  = {Wahid-Ul-Ashraf, Akanda and Budka, Marcin and Musial, Katarzyna},
  journal = {Physica A: Statistical Mechanics and its Applications},
  volume  = {523},
  pages   = {1110--1129},
  year    = {2019},
  doi     = {10.1016/j.physa.2019.04.246}
}

@inproceedings{WahidUlAshraf2018newton,
  title     = {Newton's Gravitational Law for Link Prediction in Social
               Networks},
  author    = {Wahid-Ul-Ashraf, Akanda and Budka, Marcin and
               Musial-Gabrys, Katarzyna},
  booktitle = {Complex Networks \& Their Applications VI (COMPLEX NETWORKS
               2017)},
  publisher = {Springer},
  pages     = {93--104},
  year      = {2018},
  doi       = {10.1007/978-3-319-72150-7_8}
}
```
