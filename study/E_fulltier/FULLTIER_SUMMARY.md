# FULLTIER_SUMMARY — full-tier dissection (100 epochs, 5 seeds)

Merged from E_fulltier/results/fulltier.csv (basis on all; plain/spline on E6) and
E_promotion P1 (plain/spline on the five core datasets).

## Premise + interface share (sorted by label count)

| dataset | L | type | plain | basis | spline | gap | p | interface share |
|---|---|---|---|---|---|---|---|---|
| image | 5 | cont | 0.7888 | 0.7980 | 0.7925 | +0.0037 | 0.0704 | +2.51 |
| scene | 6 | cont | 0.9374 | 0.9442 | 0.9407 | +0.0033 | 0.0000 | +2.08 |
| emotions | 6 | cont | 0.8196 | 0.8300 | 0.8377 | +0.0181 | 0.0009 | +0.57 |
| yeast | 14 | cont | 0.6922 | 0.6979 | 0.6984 | +0.0061 | 0.0006 | +0.93 |
| birds | 19 | cont | 0.7700 | 0.7978 | 0.8042 | +0.0341 | 0.0000 | +0.82 |
| enron | 53 | bin | 0.6472 | 0.6572 | 0.7060 | +0.0588 | 0.0000 | +0.17 |
| mediamill | 101 | cont | 0.7466 | 0.7489 | 0.7874 | +0.0408 | 0.0000 | +0.06 |
| bibtex | 159 | bin | 0.8175 | 0.8824 | 0.9044 | +0.0869 | 0.0000 | +0.75 |
| delicious | 983 | bin | 0.7049 | 0.7258 | 0.7756 | +0.0707 | 0.0000 | +0.30 |

spline >= plain on 9/9 datasets (full tier).
Spearman(label count, gap) = 0.912, p = 0.0006 (n=9).

## Geometry by arm (full tier)

| dataset | align p/b/s | uniformity p/b/s | eff.rank p/b/s |
|---|---|---|---|
| image | 0.115/0.113/0.068 | -3.29/-3.35/-2.55 | 35.5/56.9/50.8 |
| scene | 0.107/0.106/0.061 | -3.42/-3.40/-2.52 | 44.3/61.1/54.2 |
| emotions | 0.185/0.232/0.117 | -2.95/-3.07/-2.15 | 34.6/52.1/49.5 |
| yeast | 0.168/0.169/0.093 | -3.36/-3.42/-2.24 | 44.7/62.4/57.3 |
| birds | 0.217/0.192/0.110 | -3.01/-3.03/-2.08 | 40.9/47.6/50.6 |
| enron | 0.211/0.107/0.050 | -2.92/-2.72/-1.71 | 66.3/41.8/54.3 |
| mediamill | 0.104/0.096/0.056 | -3.19/-3.35/-2.70 | 24.7/39.6/43.2 |
| bibtex | 0.158/0.112/0.055 | -3.31/-3.29/-2.40 | 60.2/58.7/59.3 |
| delicious | 0.303/0.253/0.131 | -3.42/-3.41/-2.36 | 51.9/56.0/58.3 |
