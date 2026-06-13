# Full-tier confirmation verdicts (P8-P12)

## Block A — mask channels x curvature (mediamill, KAN)

| channel | lambda=0 | lambda=30 |
|---|---|---|
| zero | 0.7874 | 0.8044 |
| dropmean | 0.7889 | 0.8039 |
| marg | 0.7735 | 0.7955 |

P8a: dropmean-zero = +0.0015 (p=0.2931); marg-zero = -0.0139 (p=1.0000); marg~dropmean gap = -0.0154
P8b: MLP marg-zero = -0.0017 (p=0.6302; expected ~0)
P9: at lambda=30, spread across channels = 0.0089 (expected small if curvature subsumes)

## Block B — faithful SCARF baseline (corruption-only, rate 0.6)
KAN+SCARF 0.7512 vs MLP+SCARF 0.7168 (gap +0.0344, p=0.0000) — P10

## Block C — BE-MLP + extra WD (escape hatch)
| delta | test |
|---|---|
| 0 | 0.7489 |
| 1 | 0.7585 |
| 3 | 0.7502 |

P12: best BE+WD 0.7585 vs K0 0.7874 vs K+l30 0.8044

## Block D — stage-wise dissection (full tier)

| dataset | arm | s0 auroc | s1 auroc | s0 align | s1 align |
|---|---|---|---|---|---|
| mediamill | mlp | 0.7826 | 0.7525 | 0.341 | 0.104 |
| mediamill | bemlp | 0.8024 | 0.7486 | 0.142 | 0.096 |
| mediamill | kan | 0.7946 | 0.7871 | 0.138 | 0.056 |
| enron | mlp | 0.6424 | 0.6467 | 0.349 | 0.211 |
| enron | bemlp | 0.6688 | 0.6601 | 0.012 | 0.107 |
| enron | kan | 0.6651 | 0.7036 | 0.050 | 0.050 |
