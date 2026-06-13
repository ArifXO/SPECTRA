# H0 verdict — premise replication (SPEC IS DECISIVE, 3 seeds)

Seeds: [42, 1337, 2024]. Criterion: KAN+LN >= MLP+LN on TEST macro-AUROC (mean over seeds) on >=3/5 datasets.

| dataset | KAN test AUROC | MLP test AUROC | margin | KAN wins |
|---|---|---|---|---|
| yeast | 0.6914 | 0.6991 | -0.0077 | no |
| scene | 0.9391 | 0.9355 | +0.0035 | yes |
| emotions | 0.8315 | 0.8195 | +0.0120 | yes |
| mediamill | 0.7835 | 0.7620 | +0.0215 | yes |
| bibtex | 0.8985 | 0.8461 | +0.0523 | yes |

KAN wins on 4/5 datasets: ['scene', 'emotions', 'mediamill', 'bibtex']

- expected-pattern check: wins on high-L sets ['mediamill', 'bibtex']: ['mediamill', 'bibtex']
- yeast margin (a loss in the inherited result): -0.0077

## VERDICT: PASS — the premise replicates
