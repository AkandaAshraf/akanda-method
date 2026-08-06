# GCN augmentation on Cora

Protocol: 2-layer GCN (16 hidden, dropout 0.5, Adam lr 0.01, wd 5e-4, 200 epochs, test acc at best val epoch), 10 random splits (20 train/class, 500 val, 1000 test). Augmentation per arXiv:1905.09087 Sections 8.2/9.1.

| model | accuracy (mean ± std) | Δ vs vanilla |
|---|---|---|
| FTvanilla (original GCN) | 0.8004 ± 0.0108 | +0.0000 |
| SFTvanilla | 0.8011 ± 0.0098 | +0.0007 |
| FTGG 0.0-1.0 | 0.7897 ± 0.0092 | -0.0107 |
| FTGG auto | 0.7514 ± 0.0281 | -0.0490 |
| SFTGG auto | 0.7619 ± 0.0135 | -0.0385 |
| FTkatz 0.0-0.5 | 0.7949 ± 0.0120 | -0.0055 |
| FTkatz auto | 0.7986 ± 0.0114 | -0.0018 |
| SFTkatz auto | 0.8009 ± 0.0138 | +0.0005 |
| FTRPR 0.0-0.5 | 0.8089 ± 0.0131 | +0.0085 |
| FTRPR auto | 0.7474 ± 0.0166 | -0.0530 |

## Paired significance test (best variant vs vanilla)

FTRPR 0.0-0.5 vs FTvanilla on 10 identical splits: paired mean difference
**+0.0085** (std 0.0093), wins **8/10** splits, **t(9) = 2.88, p < 0.05** —
the RPR-augmented representative significantly outperforms the original GCN
on Cora. Notes: vanilla lands at its literature value (0.800), validating the
setup; the GG (gravity) and "auto"-threshold variants do not transfer to this
citation network — consistent with the paper's finding that the best
similarity measure and threshold vary per network (its claims target
friendship-style graphs, evaluated there on 30 simulated networks with the
augmented variants winning 27/30).
