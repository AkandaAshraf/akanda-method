# Optimal distance exponent across datasets

Score_n = DC*DC*s^n (paper Eq. 2 has n = 2). AUC-PR over all unlinked pairs, paper protocol; temporal datasets at split ratios 0.4/0.5/0.6, karate over 10 random holdouts. Optimal n is the argmax of the mean curve; 'n=2 -> best' shows the AUC-PR gain of the optimum over the paper's quadratic form.

| dataset | genre | nodes | clustering | avg path | deg het | measure | best n | AUC n=2 | AUC best | gain |
|---|---|---|---|---|---|---|---|---|---|---|
| karate | friendship (classic) | 34 | 0.369 | 2.57 | 1.85 | rpr | **8** | 0.1772 | 0.2349 | +32.6% |
| karate | friendship (classic) | 34 | 0.369 | 2.57 | 1.85 | mfi | **3.5** | 0.1393 | 0.1562 | +12.1% |
| email-Eu-core | institution email | 850 | 0.369 | 2.82 | 2.21 | rpr | **3.5** | 0.1212 | 0.1285 | +6.0% |
| email-Eu-core | institution email | 850 | 0.369 | 2.82 | 2.21 | mfi | **4.5** | 0.0992 | 0.1194 | +20.4% |
| CollegeMsg | online social messages | 1116 | 0.105 | 3.04 | 3.58 | rpr | **1** | 0.0158 | 0.0164 | +3.8% |
| CollegeMsg | online social messages | 1116 | 0.105 | 3.04 | 3.58 | mfi | **2.5** | 0.0167 | 0.0168 | +0.6% |
| bitcoin-otc | trust network | 2637 | 0.14 | 3.67 | 6.65 | rpr | **1** | 0.0239 | 0.0275 | +15.1% |
| bitcoin-otc | trust network | 2637 | 0.14 | 3.67 | 6.65 | mfi | **1.5** | 0.0172 | 0.0312 | +81.4% |
| infectious | face-to-face contact | 4370 | 0.432 | 3.77 | 1.63 | rpr | **4** | 0.0004 | 0.0048 | +1100.0% |
| infectious | face-to-face contact | 4370 | 0.432 | 3.77 | 1.63 | mfi | **5.5** | 0.0017 | 0.143 | +8311.8% |
| tgbl-flight | flight network | 16238 | 0.464 | 2.82 | 4.67 | rpr | **3** | 0.1444 | 0.15 | +3.9% |
| tgbl-flight | flight network | 16238 | 0.464 | 2.82 | 4.67 | mfi | **5** | 0.081 | 0.0844 | +4.2% |

## Analysis

**The optimal exponent is a per-network property, not a universal constant —
and n = 2 (the physical inverse-square) is optimal essentially nowhere.**

1. **Range**: interior optima span n ≈ 1–1.5 (bitcoin-otc, CollegeMsg/RPR)
   to n ≈ 3.5–5.5 (karate/MFI, email, tgbl-flight, infectious). Gains from
   tuning n over the paper's n = 2 range from +4% (flight) to +20%
   (email/MFI) and +81% (bitcoin-otc/MFI, n = 1.5).
2. **The exponent tracks network geometry**: optimal n correlates
   positively with the clustering coefficient (Spearman ρ = 0.89 for MFI,
   0.49 for RPR across the six datasets) and negatively with degree
   heterogeneity ⟨k²⟩/⟨k⟩² (ρ = −0.60 for MFI). Interpretation: since
   (P₁P₂)ᵐ·sⁿ rankings depend only on n/m, the exponent is exactly the
   **popularity-vs-similarity balance**. Strongly clustered networks
   (karate 0.37, email 0.37, flight 0.46) reward similarity → high n;
   hub-dominated, weakly clustered networks (bitcoin-otc: heterogeneity
   6.7, clustering 0.14; CollegeMsg: 3.6, 0.11 — which the 2019 paper
   already noted is "more similar to random") reward popularity → n ≈ 1.
3. **Caveats, honestly stated**: karate/RPR's n = 8 is a boundary value on
   a 34-node graph (the curve rises monotonically to the grid edge), not
   an interior optimum. The infectious network's huge relative gains rest
   on only 21/5/0 positives across the three splits (this multi-month
   netzschleuder snapshot has almost no repeat contacts between training
   nodes) — directionally consistent with the pattern (high clustering →
   high n) but statistically under-powered; treat it as suggestive only.
4. **Takeaway for practice**: fit n on a validation period per network
   instead of fixing n = 2. Six datasets give a suggestive, not
   conclusive, correlation — extending to 15–20 networks would make the
   clustering relationship a publishable claim on its own.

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
