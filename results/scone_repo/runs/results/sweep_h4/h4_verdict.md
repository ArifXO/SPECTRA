# H4 verdict — the per-feature term K+F vs K0

Moat statement (STRUCTURAL): no MLP surrogate arm exists — contributions() on an
MLP raises NotImplementedError (tests/test_contributions.py, test_moat_raise.py).

| dataset | lambda_f* | val@l* | test@l* | test@0 | margin | p (paired boot) |
|---|---|---|---|---|---|---|
| yeast | 0.001 | 0.6909 | 0.7012 | 0.7010 | +0.0002 | 0.4549 |
| scene | 0 | 0.9387 | 0.9418 | 0.9418 | +0.0000 | 1.0000 |
| emotions | 0 | 0.8178 | 0.8388 | 0.8388 | +0.0000 | 1.0000 |
| mediamill | 0.01 | 0.8047 | 0.7898 | 0.7855 | +0.0043 | 0.0018 |
| bibtex | 0 | 0.9098 | 0.9054 | 0.9054 | +0.0000 | 1.0000 |

- K+F >= K0 on TEST at lambda_f* on 5/5: ['yeast', 'scene', 'emotions', 'mediamill', 'bibtex'] (need >=3)
- mean margin: +0.00089

## VERDICT: PASS — the per-feature term holds the floor or better
