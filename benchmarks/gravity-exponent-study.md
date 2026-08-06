# Optimal distance exponent across datasets

Score_n = DC*DC*s^n (paper Eq. 2 has n = 2). AUC-PR over all unlinked pairs, paper protocol; temporal datasets at split ratios 0.4/0.5/0.6, karate over 10 random holdouts. Optimal n is the argmax of the mean curve; 'n=2 -> best' shows the AUC-PR gain of the optimum over the paper's quadratic form.

| dataset | genre | nodes | clustering | deg het | measure | PA (n=0) | AUC n=2 | AUC best | best n | s alone (n=inf) | gain vs n=2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| karate | friendship (classic) | 34 | 0.369 | 1.85 | rpr | 0.0808 | 0.1772 | **0.2349** | **8** | 0.2198 | +32.6% |
| karate | friendship (classic) | 34 | 0.369 | 1.85 | mfi | 0.0808 | 0.1393 | **0.1562** | **3.5** | 0.0851 | +12.1% |
| email-Eu-core | institution email | 850 | 0.369 | 2.21 | rpr | 0.0729 | 0.1212 | **0.1285** | **3.5** | 0.0961 | +6.0% |
| email-Eu-core | institution email | 850 | 0.369 | 2.21 | mfi | 0.0729 | 0.0992 | **0.1194** | **4.5** | 0.0734 | +20.4% |
| CollegeMsg | online social messages | 1116 | 0.105 | 3.58 | rpr | 0.0165 | 0.0158 | **0.0164** | **1** | 0.0114 | +3.8% |
| CollegeMsg | online social messages | 1116 | 0.105 | 3.58 | mfi | 0.0165 | 0.0167 | **0.0168** | **2.5** | 0.0083 | +0.6% |
| bitcoin-otc | trust network | 2637 | 0.14 | 6.65 | rpr | 0.0223 | 0.0239 | **0.0275** | **1** | 0.0052 | +15.1% |
| bitcoin-otc | trust network | 2637 | 0.14 | 6.65 | mfi | 0.0223 | 0.0172 | **0.0312** | **1.5** | 0.0015 | +81.4% |
| infectious | face-to-face contact | 4370 | 0.432 | 1.63 | rpr | 0.0 | 0.0004 | **0.0048** | **4** | 0.0027 | +1100.0% |
| infectious | face-to-face contact | 4370 | 0.432 | 1.63 | mfi | 0.0 | 0.0017 | **0.143** | **5.5** | 0.0213 | +8311.8% |
| tgbl-flight | flight network | 16238 | 0.464 | 4.67 | rpr | 0.0582 | 0.1444 | **0.15** | **3** | 0.1023 | +3.9% |
| tgbl-flight | flight network | 16238 | 0.464 | 4.67 | mfi | 0.0582 | 0.081 | **0.0844** | **5** | 0.0357 | +4.2% |

## Analysis

**Framing.** The Physica A paper adopted n = 2 by deliberate physical
analogy and explicitly anticipated (§6) that other orders might predict
better, the optimal order being learnable from ground truth. This study
confirms that conjecture and characterises *how* the optimal order varies.

**1. The tuned combination beats both family endpoints.** The exponent
family runs from pure popularity (n = 0, which is exactly Preferential
Attachment) to pure similarity (n → ∞, standalone s). In 10 of 12
(dataset, measure) cases the tuned interior exponent beats *both*
endpoints — decisively so where it matters (bitcoin-otc/MFI: 0.0312 vs
PA 0.0223 and s-alone 0.0015; tgbl-flight/RPR: 0.1500 vs 0.0582 and
0.1023). The two exceptions are CollegeMsg (both measures ≈ tie with PA),
where the 2019 paper already observed near-random structure — there,
popularity alone is all the signal there is. Notably, even on
bitcoin-otc, whose optimum leans popularity-ward (n ≈ 1–1.5), the
combination clearly outperforms pure PA: low optimal n is not "PA in
disguise".

**2. Optimal n is a per-network property that tracks clustering.**
Optima range from n ≈ 1–1.5 (bitcoin-otc, CollegeMsg/RPR) to n ≈ 3.5–5.5
(karate/MFI, email, infectious, tgbl-flight), correlating with the
clustering coefficient (Spearman ρ = 0.89 for MFI, 0.49 for RPR) and
inversely with degree heterogeneity (ρ = −0.60 MFI). Since rankings of
(P₁P₂)ᵐ·sⁿ depend only on n/m, the exponent is precisely the
popularity-vs-similarity balance: clustered networks reward similarity,
hub-dominated ones reward popularity.

**3. Network metrics can guide the choice of n — no blind brute force
needed.** A useful finding for practitioners:

- *As a regime selector, clustering is 12-for-12 on these data*:
  clustering ≲ 0.2 → optimum lies at n ≤ 2.5 (popularity side);
  clustering ≳ 0.3 → optimum at n ≥ 3 (similarity side). No exceptions
  across six datasets × two measures.
- *A regime-restricted validation search retains 100% of the brute-force
  gain* on all twelve cases while halving the sweep (and the saving grows
  with grid resolution): read the clustering coefficient, then search
  only the indicated half of the range.
- *A point-estimate regression from clustering alone is not yet reliable*:
  leave-one-out prediction of n retains only 13–21% of the gain on
  average with six datasets. Fitting a usable n-from-metrics formula
  needs the 15–20-network extension.

**4. Caveats.** karate/RPR's n = 8 is a boundary value on a 34-node
graph (monotone curve to the grid edge), not an interior optimum. The
infectious network's very large relative gains rest on only 21/5/0
positives across the three splits (this multi-month snapshot has almost
no repeat pairs among training nodes) — directionally consistent, but
under-powered; treat as suggestive. Six datasets make the clustering
correlation suggestive rather than conclusive.

## Full mean curves

- **karate / rpr**: n=1.0: 0.1526, n=1.5: 0.1689, n=2.0: 0.1772, n=2.5: 0.1913, n=3.0: 0.2028, n=3.5: 0.2131, n=4.0: 0.218, n=4.5: 0.2218, n=5.0: 0.2242, n=5.5: 0.2313, n=6.0: 0.2322, n=6.5: 0.2334, n=7.0: 0.2338, n=7.5: 0.234, n=8.0: 0.2349
- **karate / mfi**: n=1.0: 0.1317, n=1.5: 0.141, n=2.0: 0.1393, n=2.5: 0.1432, n=3.0: 0.1543, n=3.5: 0.1562, n=4.0: 0.1438, n=4.5: 0.1323, n=5.0: 0.1281, n=5.5: 0.1244, n=6.0: 0.1215, n=6.5: 0.1211, n=7.0: 0.1171, n=7.5: 0.1153, n=8.0: 0.1124
- **email-Eu-core / rpr**: n=1.0: 0.1041, n=1.5: 0.1141, n=2.0: 0.1212, n=2.5: 0.1257, n=3.0: 0.128, n=3.5: 0.1285, n=4.0: 0.1279, n=4.5: 0.1267, n=5.0: 0.1252, n=5.5: 0.1237, n=6.0: 0.1222, n=6.5: 0.1208, n=7.0: 0.1196, n=7.5: 0.1184, n=8.0: 0.1174
- **email-Eu-core / mfi**: n=1.0: 0.0841, n=1.5: 0.091, n=2.0: 0.0992, n=2.5: 0.108, n=3.0: 0.1143, n=3.5: 0.1177, n=4.0: 0.1192, n=4.5: 0.1194, n=5.0: 0.1188, n=5.5: 0.1179, n=6.0: 0.1168, n=6.5: 0.1155, n=7.0: 0.1141, n=7.5: 0.1127, n=8.0: 0.1113
- **CollegeMsg / rpr**: n=1.0: 0.0164, n=1.5: 0.0161, n=2.0: 0.0158, n=2.5: 0.0154, n=3.0: 0.0151, n=3.5: 0.0148, n=4.0: 0.0145, n=4.5: 0.0143, n=5.0: 0.0141, n=5.5: 0.0139, n=6.0: 0.0137, n=6.5: 0.0136, n=7.0: 0.0135, n=7.5: 0.0133, n=8.0: 0.0132
- **CollegeMsg / mfi**: n=1.0: 0.0166, n=1.5: 0.0166, n=2.0: 0.0167, n=2.5: 0.0168, n=3.0: 0.0167, n=3.5: 0.0164, n=4.0: 0.016, n=4.5: 0.0156, n=5.0: 0.0151, n=5.5: 0.0147, n=6.0: 0.0143, n=6.5: 0.0139, n=7.0: 0.0135, n=7.5: 0.0132, n=8.0: 0.0129
- **bitcoin-otc / rpr**: n=1.0: 0.0275, n=1.5: 0.0266, n=2.0: 0.0239, n=2.5: 0.0203, n=3.0: 0.0168, n=3.5: 0.0142, n=4.0: 0.0126, n=4.5: 0.0114, n=5.0: 0.0105, n=5.5: 0.0098, n=6.0: 0.0092, n=6.5: 0.0088, n=7.0: 0.0085, n=7.5: 0.0082, n=8.0: 0.008
- **bitcoin-otc / mfi**: n=1.0: 0.0299, n=1.5: 0.0312, n=2.0: 0.0172, n=2.5: 0.0099, n=3.0: 0.0074, n=3.5: 0.006, n=4.0: 0.0051, n=4.5: 0.0045, n=5.0: 0.0041, n=5.5: 0.0037, n=6.0: 0.0035, n=6.5: 0.0033, n=7.0: 0.0031, n=7.5: 0.0029, n=8.0: 0.0028
- **infectious / rpr**: n=1.0: 0.0001, n=1.5: 0.0001, n=2.0: 0.0004, n=2.5: 0.0014, n=3.0: 0.0035, n=3.5: 0.0048, n=4.0: 0.0048, n=4.5: 0.0047, n=5.0: 0.0044, n=5.5: 0.0043, n=6.0: 0.0041, n=6.5: 0.0039, n=7.0: 0.0038, n=7.5: 0.0036, n=8.0: 0.0036
- **infectious / mfi**: n=1.0: 0.0001, n=1.5: 0.0003, n=2.0: 0.0017, n=2.5: 0.0113, n=3.0: 0.1153, n=3.5: 0.1329, n=4.0: 0.1366, n=4.5: 0.143, n=5.0: 0.143, n=5.5: 0.143, n=6.0: 0.1393, n=6.5: 0.1394, n=7.0: 0.1306, n=7.5: 0.1306, n=8.0: 0.1064
- **tgbl-flight / rpr**: n=1.0: 0.1182, n=2.0: 0.1444, n=3.0: 0.15, n=4.0: 0.1459, n=5.0: 0.1404, n=6.0: 0.1356, n=8.0: 0.1285
- **tgbl-flight / mfi**: n=1.0: 0.0685, n=2.0: 0.081, n=3.0: 0.0822, n=4.0: 0.0844, n=5.0: 0.0844, n=6.0: 0.0816, n=8.0: 0.0744
