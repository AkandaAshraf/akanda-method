# tgbl-flight benchmark

Dataset: tgbl-flight-v2 (sample=full,dtype=float32). Protocol: paper Section 4.4 (50/50 temporal event split, AUC-PR over all unlinked pairs; NOT the TGB leaderboard protocol).

| predictor | AUC-PR | baseline | lift | device | seconds |
|---|---|---|---|---|---|
| RPR0.25 (standalone) | 0.1028 | 0.00459 | 22.4x | gpu | 57 |
| DC1*DC2*RPR0.25^2 | 0.1452 | 0.00459 | 31.7x | gpu | 59 |
| MFI (standalone) | 0.0357 | 0.00459 | 7.8x | gpu | 54 |
| DC1*DC2*MFI^2 | 0.0813 | 0.00459 | 17.7x | gpu | 57 |
| Katz b=9.24e-04 (standalone) | 0.1220 | 0.00459 | 26.6x | gpu | 190 |
| DC1*DC2*Katz^2 | 0.1043 | 0.00459 | 22.7x | gpu | 180 |
| CN (standalone) | 0.1439 | 0.00459 | 31.4x | gpu | 19 |
| DC1*DC2*CN^2 | 0.1175 | 0.00459 | 25.6x | gpu | 24 |
| DC1*DC2*1/sp^2 | 0.0611 | 0.00459 | 13.3x | gpu | 44 |
