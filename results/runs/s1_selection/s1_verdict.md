# S1 — retrospective lambda-selection study (EXPLORATORY; G2a verdict unchanged)

Test margin = test@chosen - test@0, mean over 5 seeds. Chosen lambda in [].

| dataset | A registered | B 1-SE | C per-seed | D median-val |
|---|---|---|---|---|
| yeast | +0.0015 [1] | +0.0000 [0] | +0.0017 [1,0,1,100,100] | +0.0015 [1] |
| scene | -0.0008 [30] | +0.0003 [1] | -0.0013 [1,10,1,100,10] | -0.0008 [30] |
| emotions | -0.0091 [100] | +0.0000 [0] | -0.0040 [100,0,100,1,100] | -0.0091 [100] |
| mediamill | +0.0189 [30] | +0.0189 [30] | +0.0189 [100,10,30,30,30] | +0.0189 [30] |
| bibtex | +0.0000 [0] | +0.0000 [0] | -0.0002 [1,100,0,10,30] | +0.0000 [0] |

| rule | mean margin | datasets harmed (margin < -0.0005) |
|---|---|---|
| A | +0.00209 | 2/5 |
| B | +0.00383 | 0/5 |
| C | +0.00303 | 2/5 |
| D | +0.00209 | 2/5 |

Reading: the rule to pre-register prospectively is the one with no harmed
datasets and the best mean margin. (Retrospective on these 5 datasets only.)
