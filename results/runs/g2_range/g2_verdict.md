# G2 verdict — range-extended curvature + symmetric extended-WD control (full tier)

Seeds [42, 1337, 2024, 7, 9001], 100 ep. Cells lambda<=1 / delta<=1 re-cited per-seed from SCONE
sweep_h2/sweep_h3 (identical protocol); extended cells trained in runs/g2_range.
VAL-selection per dataset; TEST consulted once at the selected value.

| dataset | lambda* | K test@l* | K test@0 | K gain | p | delta* | M test@d* | M test@0 | M gain | K@l* - M@d* | p_abs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yeast | 1 | 0.7025 | 0.7010 | +0.0015 | 0.0000 | 0.001 | 0.6904 | 0.6903 | +0.0000 | +0.0122 | 0.0196 |
| scene | 30 | 0.9410 | 0.9418 | -0.0008 | 0.7779 | 0.0001 | 0.9376 | 0.9376 | +0.0000 | +0.0033 | 0.0000 |
| emotions | 100 | 0.8297 | 0.8388 | -0.0091 | 1.0000 | 0.0001 | 0.8196 | 0.8196 | -0.0000 | +0.0101 | 0.0000 |
| mediamill | 30 | 0.8044 | 0.7855 | +0.0189 | 0.0000 | 1 | 0.7627 | 0.7488 | +0.0139 | +0.0416 | 0.0000 |
| bibtex | 0 | 0.9054 | 0.9054 | +0.0000 | 1.0000 | 3 | 0.8813 | 0.8180 | +0.0633 | +0.0241 | 0.0000 |

## G2a (PRIMARY, same-encoder): FAIL — wins 2/5 (need >=3), significant 2/5 (need >=2)
## G2b (ABSOLUTE SYSTEM): PASS — KAN@lambda* > MLP@delta* on 5/5 (need >=3)
## G2c (interaction, reported): pooled (K gain - M gain) = -0.01337, pooled paired p = 1.0000

Selection-grid edges: a lambda* of 100 (KAN) or 30 (MLP) sits at the extended
grid top and is flagged for honesty if it occurs (check the table).
