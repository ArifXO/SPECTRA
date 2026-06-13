# PROMOTION — full-tier confirmation (5 seeds, 100 epochs)

Does the full tier uphold the spec-tier decisions of E1, E4, E5? Means over 5 seeds.

## P1 — premise (E1) at full tier

| dataset | plain | spline | gap | p |
|---|---|---|---|---|
| yeast | 0.6922 | 0.6984 | +0.0061 | 0.0006 |
| scene | 0.9374 | 0.9407 | +0.0033 | 0.0000 |
| emotions | 0.8196 | 0.8377 | +0.0181 | 0.0009 |
| mediamill | 0.7466 | 0.7874 | +0.0408 | 0.0000 |
| bibtex | 0.8175 | 0.9044 | +0.0869 | 0.0000 |

spline >= plain on 5/5 (spec said 4/5).

## P2 — curvature exploitation (E4) at full tier, mediamill

| arm | setting | test | Δ vs base |
|---|---|---|---|
| spline | lambda=0 | 0.7874 | +0.0000 |
| spline | lambda=10 | 0.8012 | +0.0138 |
| spline | lambda=30 | 0.8044 | +0.0170 |
| plain | extra_wd=0 | 0.7466 | +0.0000 |
| plain | extra_wd=3 | 0.7475 | +0.0009 |

best spline system 0.8044 vs best plain system 0.7475 (gap +0.0569).

## P3 — corruption operator (E5 open question) at full tier, mediamill

| arm | channel | test |
|---|---|---|
| spline | input | 0.7874 |
| spline | contribution | 0.7889 |
| spline | resample | 0.7735 |
| plain | input | 0.7466 |
| plain | resample | 0.7449 |
| spline | scarf | 0.7512 |
| plain | scarf | 0.7168 |

channel spread: spline 0.0154 vs plain 0.0017 (asymmetry CONFIRMED at full tier).
SCARF gap spline-plain = +0.0344 (p=0.0000).
contribution-vs-input (the spec-tier M11 effect) = +0.0015 (self-repaired/vanished at full tier).
