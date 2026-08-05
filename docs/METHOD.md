# The Akanda Method — Specification

This document transcribes the method from:

> A. Wahid-Ul-Ashraf, M. Budka, K. Musial,
> *"How to predict social relationships — Physics-inspired approach to link prediction"*,
> Physica A 523 (2019) 1110–1129. DOI: [10.1016/j.physa.2019.04.246](https://doi.org/10.1016/j.physa.2019.04.246)

It is the authoritative reference for this implementation. Equation numbers below
refer to the paper.

## 1. Core model (Eq. 1–3)

Newton's law of universal gravitation:

    F = G * (m1 * m2) / r^2                                   (Eq. 1)

is mapped onto link prediction in an undirected graph G(V, E):

    Score(vi, vj) ∝ P(vi) * P(vj) / D(vi, vj)^2               (Eq. 2)

where

- **P** (mass) is a node *popularity* measure: a vertex centrality.
- **D** (distance) is a node-pair *dissimilarity*: either a path distance
  (shortest path) or the **inverse of a similarity score**, D = 1 / s(vi, vj).
- **G** (gravitational constant) is taken as **G = 1** — predictions are a
  ranked list, so absolute values are irrelevant. Optionally (Eq. 3), to scale
  scores to [0, 1]:

      G = min_{(i,j), i≠j} D(vi, vj)^2  /  ( max_i P(vi) * max_{j≠i} P(vj) )   (Eq. 3)

Interpretation: Preferential-Attachment-style product of centralities, weighted
by inverse squared distance — combining *popularity* and *similarity*.

Edge cases (implementation contract):
- If s(vi, vj) = 0 then D = ∞ and Score = 0.
- If D(vi, vj) = 0 (should not occur for distinct non-adjacent nodes with the
  measures used) treat Score as +∞ ranking-wise; implementations may return
  `inf` or the maximum finite score.
- Graphs with multi-edges (paper datasets `hypertext`, `MITContact`) are
  collapsed to simple undirected graphs before computing measures; multiplicity
  is ignored in the current implementation (matches the "single snapshot
  topology" usage in the paper).

## 2. Centralities used as mass (Section 4.1)

1. **Degree Centrality (DC)** — number of edges attached to the vertex (raw
   degree, not normalised).
2. **Closeness Centrality (CC)** (Eq. 4):

       CC(vi) = 1 / Σ_{n≠i} d(vi, vn)

   where d is geodesic distance. **If no path exists between two vertices, the
   total number of vertices |V| is used instead of the path length** (igraph
   convention cited in the paper).
3. **Betweenness Centrality (BC)** (Eq. 5):

       BC(vi) = Σ_{s≠vi≠t} σ_st(vi) / σ_st

   (fraction of shortest paths passing through vi; unnormalised sum — but note
   any positive scaling of a centrality leaves the ranking unchanged).

In combinations the mass product is P(vi) * P(vj), e.g. `DC1*DC2`.

## 3. Similarity measures inverted as distance (Section 4.2)

Γ(v) = set of neighbours of v; M = adjacency matrix; B = diagonal degree
matrix; L = B − M (graph Laplacian); L+ = Moore–Penrose pseudoinverse of L;
I = identity.

1. **Common Neighbours (CN)** (Eq. 6): `s = |Γ(vi) ∩ Γ(vj)|`
2. **Jaccard's Coefficient (JC)** (Eq. 7): `s = |Γ(vi) ∩ Γ(vj)| / |Γ(vi) ∪ Γ(vj)|`
3. **AdamicAdar (AA)** (Eq. 8): `s = Σ_{vk ∈ Γ(vi) ∩ Γ(vj)} 1 / log |Γ(vk)|`
4. **Preferential Attachment (PA)** (Eq. 9): `s = |Γ(vi)| * |Γ(vj)|`
   (PA is the special case of Eq. 2's numerator with DC and no denominator; it
   is used standalone, not inverted as a distance.)
5. **Katz** (Eq. 10): `S = β M + β² M² + β³ M³ + … = (I − β M)^{-1} − I`,
   requiring `β < 1 / λ_max(M)`. Paper used three β values per dataset
   (e.g. {0.001, 0.0005, 0.00005}).
6. **Rooted PageRank (RPR)**: random walk rooted at vi that returns to vi with
   probability α at each step and moves to a random neighbour with probability
   1 − α; s(vi, vj) is the stationary probability of vj. For undirected use the
   symmetrised score `s(vi,vj) = rpr_i(j) + rpr_j(i)`. Paper used α ∈ {0.15, 0.25}.
7. **Average Commute Time (ACT)** (Eq. 11–12): average random-walk steps
   vi→vj→vi; via the Laplacian pseudoinverse:

       s(vi, vj) = 1 / ( l+_ii + l+_jj − 2 l+_ij )

   (constant factor dropped — ranking only). *Implementation contract*: pairs
   in different connected components have infinite commute time and score
   s = 0 (so D = ∞, Score = 0). The pseudoinverse formula alone would give
   such pairs a spurious finite similarity, because L+ of a disconnected
   Laplacian is block-diagonal (l+_ij = 0 across components); the
   implementation therefore masks cross-component pairs to 0.
8. **Average Commute Time Normalised (ACTN)**: ACT normalised by the stationary
   distribution π = d / Σ_v d_v (Liben-Nowell & Kleinberg's normalised
   commute/hitting time). With hitting time H(i,j) = vol(G) * (l+_jj − l+_ij):

       s(vi, vj) = 1 / ( H(i,j) π_j + H(j,i) π_i )

    Cross-component pairs score 0, as for ACT above.

9. **Pseudoinverse of the Laplacian (PsInLap)**: `s(vi, vj) = l+_ij`
   (L+ is a graph kernel). Note l+_ij can be negative; negative similarity is
   kept as-is and such pairs rank below any positive-similarity pair
   (inverse gives a negative "distance"; implementations should rank by score
   with D² keeping sign semantics documented — see implementation notes).
10. **Local Path Index (LPI)** (Eq. 13): `S = M² + ε M³`, ε ∈ {0.01, 0.02}.
11. **Leicht–Holme–Newman Global Index (LGI)** (Eq. 14):

        S = B^{-1} ( I − (θ/λ1) M )^{-1} B^{-1}

    θ ∈ {0.5, 0.7}; λ1 = largest eigenvalue of M.
12. **Matrix Forest Index (MFI)** (Eq. 15): `S = (I + L)^{-1}`
13. **Shortest path (SP)**: used directly as distance D (not inverted).

## 4. Predictor naming convention (paper Tables 2–13)

- Standalone similarity: `Katz1`, `AA`, `CN`, `JC`, `ACT`, `ACTN`, `RPR0.15`,
  `PsInLap`, `LPIeps0.01`, `LGI0.5`, `MFI`, …
- Combination via Eq. 2 (D = 1/s, so Score = P1*P2*s²):
  `DC1*DC2*MFI^2`, `BC1*BC2*JC^2`, `CC1*CC2*Katz1^2`, …
- Centrality with shortest path: `DC1*DC2*1/sp^2`, etc.

## 5. Evaluation protocol (Sections 4.3–5)

- **Temporal split**: each timestamped dataset is split into part 1 (training —
  where prediction is performed) and part 2 (ground truth), either by year
  ranges (hep-th, hep-ph) or into approximately equal edge counts.
- **Candidate pairs**: all `|V|(|V|−1)/2 − |E|` node pairs absent from the
  training graph (nodes taken from the training graph).
- **Label**: 1 if the pair appears as an edge in part 2, else 0.
- **Metric**: Area Under the Precision–Recall Curve (AUC-PR); paper used the R
  package PRROC; this implementation uses scikit-learn.
- **Baseline**: AUC-PR of a random predictor (≈ class prevalence =
  positives / candidates).

## 6. Headline findings to sanity-check against (Section 5–6)

- Best overall combinations: `CC1*CC2*MFI^2` (top summed AUC), `DC1*DC2*RPR0.25^2`,
  `CC1*CC2*1/sp^2`; RPR+DC, MFI+DC, LGI+DC, DC+SP satisfy the paper's
  improvement criterion (Inequality 18) on the most datasets.
- ACTN standalone is the worst predictor but jumps ~40 ranks when combined
  with DC — the combination itself, not its parts, carries the signal.

## 7. Reproducibility of the paper's exact numbers

The original experiment code is lost; this package is a re-implementation from
the paper text. The **qualitative findings are expected to reproduce**
(combinations satisfying Inequality 18; the strong RPR+DC / MFI+DC / LGI+DC /
DC+SP families; ACTN's rank jump when combined with DC). The **exact AUC values
in Tables 2–13 are not expected to match to the printed precision**, because:

1. **Split details** (largest factor). Five datasets are split "into two parts
   with approximately equal number of edges" over unequal timespans; the exact
   boundary event, tie-breaking between same-timestamp edges, and whether
   multi-edges were counted per event or per pair when equalising the halves
   are not specified in the paper. A different boundary changes both the
   training graph and the positive set, and AUC-PR is sensitive to both.
2. **Dataset snapshots.** The KONECT collection has been re-hosted since
   2017–2019 (konect.uni-koblenz.de is defunct); current downloads may differ
   slightly from the counts in Table 1.
3. **Multi-edge handling.** `hypertext` and `MITContact` contain parallel
   edges (density > 1 in Table 1). This implementation collapses to simple
   graphs; where in the pipeline the original code collapsed (or whether
   degrees counted multiplicities) is unknown.
4. **AUC-PR estimator.** The paper used R's PRROC (continuous interpolation;
   random baseline from an ensemble of 1000 random predictors); this package
   uses scikit-learn's step-wise `precision_recall_curve` + `auc` and the
   analytic prevalence as baseline. On identical scores the two estimators can
   differ in the 2nd–3rd decimal place.
5. **Library conventions.** The paper used igraph; documented conventions are
   replicated (e.g. closeness's |V| substitute), but unstated defaults (e.g.
   isolated-vertex treatment, tie ordering in ranked lists) may differ.
6. **Deliberate deviations in this package** (documented above): ACT/ACTN
   cross-component masking, the PsInLap signed square, edge weights ignored.

Practical implication: a re-run on the paper's datasets should be compared at
the level of *rankings and improvement patterns*, not decimal-exact AUC values.
