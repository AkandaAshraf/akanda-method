# Future directions of arXiv:1905.09087 on Cora

Protocol as in gcn-augmentation-cora.md (10 splits, 200 epochs). Direction 1 selects the threshold pair per split on the validation set from a grid of 13 candidates (incl. 'auto').

| experiment | accuracy (mean ± std) |
|---|---|
| vanilla GCN (2 layers) | 0.8004 ± 0.0108 |
| GG: val-selected threshold | 0.7989 ± 0.0103 |
| katz: val-selected threshold | 0.8004 ± 0.0126 |
| RPR: val-selected threshold | 0.8081 ± 0.0082 |
| depth 2: vanilla | 0.8004 ± 0.0108 |
| depth 2: RPR 0.0-0.5 | 0.8089 ± 0.0131 |
| depth 2: katz auto | 0.7986 ± 0.0114 |
| depth 2: GG 0.0-1.0 | 0.7897 ± 0.0092 |
| depth 3: vanilla | 0.7881 ± 0.0142 |
| depth 3: RPR 0.0-0.5 | 0.7889 ± 0.0129 |
| depth 3: katz auto | 0.7740 ± 0.0182 |
| depth 3: GG 0.0-1.0 | 0.7780 ± 0.0203 |
| depth 4: vanilla | 0.7366 ± 0.0370 |
| depth 4: RPR 0.0-0.5 | 0.7544 ± 0.0273 |
| depth 4: katz auto | 0.7352 ± 0.0443 |
| depth 4: GG 0.0-1.0 | 0.7182 ± 0.0360 |
| depth 5: vanilla | 0.6684 ± 0.0780 |
| depth 5: RPR 0.0-0.5 | 0.6495 ± 0.1077 |
| depth 5: katz auto | 0.6794 ± 0.0769 |
| depth 5: GG 0.0-1.0 | 0.6067 ± 0.1070 |

Thresholds picked by validation (measure threshold: count): GG (0.0, 0.3): 4, GG (0.0, 0.5): 1, GG (0.0, 1.0): 1, GG (0.05, 0.3): 2, GG (0.1, 0.3): 2, RPR (0.0, 0.5): 2, RPR (0.0, 1.0): 2, RPR (0.05, 0.3): 1, RPR (0.05, 0.5): 1, RPR (0.05, 0.7): 2, RPR (0.05, 1.0): 1, RPR (0.1, 0.7): 1, katz (0.0, 0.3): 2, katz (0.0, 0.5): 1, katz (0.0, 0.7): 2, katz auto: 5
