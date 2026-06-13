# G2-prime — 1-SE selection re-analysis of the full-tier old suite

CAVEAT (binding): re-analysis, not a fresh gate — the 1-SE rule was identified
retrospectively on this suite (S1). Confirmatory weight comes from prospective
F2 (0/3 harmed on unseen data) and the full-tier new-dataset sweep.

| dataset | lambda_1SE | test@sel | test@0 | margin | p |
|---|---|---|---|---|---|
| yeast | 0 | 0.7010 | 0.7010 | +0.0000 | 1.0000 |
| scene | 1 | 0.9420 | 0.9418 | +0.0003 | 0.0000 |
| emotions | 0 | 0.8388 | 0.8388 | +0.0000 | 1.0000 |
| mediamill | 30 | 0.8044 | 0.7855 | +0.0189 | 0.0000 |
| bibtex | 0 | 0.9054 | 0.9054 | +0.0000 | 1.0000 |

Summary: wins 2/5, significant 2/5, harmed 0/5.
Under the original G2a thresholds (>=3/5 wins, >=2 significant) this re-analysis
would read: FAIL — but per the caveat
above it is reported as a corrected analysis, not a gate verdict.
