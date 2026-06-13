# H1 verdict — lambda=0 recovery (SPEC IS DECISIVE)

Dataset yeast, seed 42, 25 epochs, GPU.

- nt_xent        probe: val=0.68323459 test=0.69586565
- scone(lambda=0) probe: val=0.68323459 test=0.69586565
- |delta| val=0.000e+00 test=0.000e+00 (tolerance 1e-06, identical RNG contract) -> OK

- scone(lambda_c=0.01) run spec_spec_h1_yeast_kan_s42_20260611-192657_2569b96e: loss finite=True, L_curv epoch0=0.0327203 -> last=0.0314885 (decreasing OK)

## VERDICT: PASS — the lambda=0 floor is exactly in place
