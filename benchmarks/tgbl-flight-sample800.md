# tgbl-flight benchmark

Dataset: tgbl-flight-v2 (sample=800,dtype=float32). Protocol: paper Section 4.4 (50/50 temporal event split, AUC-PR over all unlinked pairs; NOT the TGB leaderboard protocol).

| predictor | AUC-PR | baseline | lift | device | seconds |
|---|---|---|---|---|---|
| RPR0.25 (standalone) | 0.1275 | 0.00866 | 14.7x | auto | 3 |
| DC1*DC2*RPR0.25^2 | 0.1670 | 0.00866 | 19.3x | auto | 0 |
| MFI (standalone) | 0.0729 | 0.00866 | 8.4x | auto | 0 |
| DC1*DC2*MFI^2 | 0.1596 | 0.00866 | 18.4x | auto | 0 |
| Katz b=1.00e-03 (standalone) | 0.1238 | 0.00866 | 14.3x | auto | 0 |
| DC1*DC2*Katz^2 | 0.1256 | 0.00866 | 14.5x | auto | 0 |
| CN (standalone) | 0.1261 | 0.00866 | 14.6x | auto | 0 |
| DC1*DC2*CN^2 | 0.1260 | 0.00866 | 14.5x | auto | 0 |
| DC1*DC2*1/sp^2 | 0.1038 | 0.00866 | 12.0x | auto | 0 |
