# Full-tier new-dataset verdicts (N1/N2/N3)

## N1 — classification (5 seeds, 100 ep)

| dataset | MLP | BE-MLP | KAN@0 | gap | share | p(KAN>MLP) | p(BE>MLP) |
|---|---|---|---|---|---|---|---|
| enron | 0.6472 | 0.6572 | 0.7060 | +0.0588 | +0.17 | 0.0000 | 0.3042 |
| delicious | 0.7049 | 0.7258 | 0.7756 | +0.0707 | +0.30 | 0.0000 | 0.0000 |

## N2 — prospective 1-SE curvature (confirmatory)

| dataset | lambda_1SE | test@sel | test@0 | margin | p |
|---|---|---|---|---|---|
| enron | 100 | 0.6838 | 0.7060 | -0.0222 | 0.9905 |
| delicious | 0 | 0.7756 | 0.7756 | +0.0000 | 1.0000 |

## N3 — label-cardinality trend (7 full-tier datasets; birds/image are spec-only and excluded)

| dataset | L | KAN-MLP gap |
|---|---|---|
| emotions | 6 | +0.0192 |
| scene | 6 | +0.0042 |
| yeast | 14 | +0.0107 |
| enron | 53 | +0.0588 |
| mediamill | 101 | +0.0367 |
| bibtex | 159 | +0.0874 |
| delicious | 983 | +0.0707 |

Spearman rho = 0.865, p = 0.0120 (n=7; correlational evidence).
