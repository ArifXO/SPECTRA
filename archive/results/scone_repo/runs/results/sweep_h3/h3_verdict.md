# H3 verdict — the moat (architecture-coupling of the curvature gain)

K rows reused from sweep_h2 (protocol-identical full budget; run_names in h2.csv).
M rows fresh (spec_h0 MLP runs were 25-ep/3-seed, not protocol-identical).

| dataset | lambda_c* | delta_wd* | K+C | K0 | M+WD | M0 | (K+C-K0) | (M+WD-M0) | interaction |
|---|---|---|---|---|---|---|---|---|---|
| yeast | 1 | 0.001 | 0.7025 | 0.7010 | 0.6904 | 0.6903 | +0.0015 | +0.0000 | +0.0014 |
| scene | 1 | 0.0001 | 0.9420 | 0.9418 | 0.9376 | 0.9376 | +0.0003 | +0.0000 | +0.0003 |
| emotions | 1 | 0.0001 | 0.8388 | 0.8388 | 0.8196 | 0.8196 | -0.0000 | -0.0000 | -0.0000 |
| mediamill | 1 | 1 | 0.7962 | 0.7855 | 0.7627 | 0.7488 | +0.0107 | +0.0139 | -0.0032 |
| bibtex | 0 | 1 | 0.9054 | 0.9054 | 0.8763 | 0.8180 | +0.0000 | +0.0582 | -0.0582 |

- pooled interaction mean: -0.01196; pooled paired-bootstrap p = 1.0000 (need > 0 with p < 0.05)

## VERDICT: FAIL — reframe honestly: curvature regularization for contrastive KANs, architecture-coupling not demonstrated; the H2 result stands
