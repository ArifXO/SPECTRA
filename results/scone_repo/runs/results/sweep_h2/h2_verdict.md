# H2 verdict — curvature at the same encoder (THE PRIMARY GATE)

Context: the bar KPCL failed to clear (kan_kpcl - kan_infonce ~= 0, Explainer §0).
Selection: lambda_c* = argmax mean VAL macro-AUROC over seeds (ties -> smaller).

| dataset | lambda_c* | val@l* | test@l* | test@0 | margin | p (paired boot) | eff_rank l*/0 | uniformity l*/0 |
|---|---|---|---|---|---|---|---|---|
| yeast | 1 | 0.6908 | 0.7025 | 0.7010 | +0.0015 | 0.0000 | 56.4/57.8 | -2.385/-2.239 |
| scene | 1 | 0.9392 | 0.9420 | 0.9418 | +0.0003 | 0.0000 | 53.4/54.4 | -2.603/-2.533 |
| emotions | 1 | 0.8181 | 0.8388 | 0.8388 | -0.0000 | 0.5549 | 49.2/49.8 | -2.205/-2.183 |
| mediamill | 1 | 0.8130 | 0.7962 | 0.7855 | +0.0107 | 0.0000 | 39.2/43.0 | -2.860/-2.716 |
| bibtex | 0 | 0.9098 | 0.9054 | 0.9054 | +0.0000 | 1.0000 | 59.6/59.6 | -2.355/-2.355 |

- K+C beats K0 on TEST at lambda* on 3/5: ['yeast', 'scene', 'mediamill'] (need >=3)
- mean margin over datasets: +0.00248 (need > 0)
- paired seed-bootstrap p<0.05 on 3/5: ['yeast', 'scene', 'mediamill'] (need >=2)
- lambda_c*=0 on 1/5: ['bibtex'] (>=3 counts as FAIL)

## VERDICT: PASS — the curvature term clears the bar KPCL could not
