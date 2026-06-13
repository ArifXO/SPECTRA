# H5 verdict — combination + mechanism

## H5a (combination)

| dataset | K+CF | K+C | K+F | beats max |
|---|---|---|---|---|
| yeast | 0.7026 | 0.7025 | 0.7012 | yes |
| scene | 0.9420 | 0.9420 | 0.9418 | no |
| emotions | 0.8388 | 0.8388 | 0.8388 | no |
| mediamill | 0.7953 | 0.7962 | 0.7898 | no |
| bibtex | 0.9054 | 0.9054 | 0.9054 | yes |

H5a: K+CF >= max(K+C, K+F) on 2/5: ['yeast', 'bibtex'] -> FAIL

## H5b (mechanism — label-cardinality dose-response, from H2 rows)

- per-dataset gain (test@lambda* - test@0): yeast=+0.0015 (L=14), scene=+0.0003 (L=6), emotions=-0.0000 (L=6), mediamill=+0.0107 (L=101), bibtex=+0.0000 (L=159)
- (i) Spearman rho(gain, L) = 0.308, seed-bootstrap p = 0.4451 -> FAIL
- (ii) mean gain high-L +0.0053 vs low-L +0.0006, paired-bootstrap p = 0.0000 -> OK
- H5b: FAIL — with H2 PASS: the gain is real but general; drop the label-cardinality mechanism claim, do not retract

eff_rank-vs-L diagnostic: runs/results/sweep_h5/effrank_vs_L.png

## VERDICT: H5a FAIL; H5b FAIL
