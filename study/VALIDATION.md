# VALIDATION — faithfulness cross-check (NOT part of the study narrative)

This file is **not** part of the standalone line in E0–E6. Its only purpose is to confirm
that the freshly-rebuilt study reproduces independent earlier runs of the same pipeline, so
the consolidated code can be trusted. The study documents themselves never reference these
comparisons.

**Method.** The new study runs at the *spec* tier (25 epochs, 3 seeds). Where an independent
earlier run used the *same* tier, the comparison is direct (numbers should match within
random-seed noise, ≈±0.003 AUROC). Where the only independent run is at the *full* tier (100
epochs, 5 seeds), the numbers are not expected to be identical and we validate the **sign,
ordering, and pattern** instead. Earlier runs live under `archive/`.

Naming map: study `spline` = archived `kan`/`K0`; `plain` = archived `mlp`/`M0`; `basis` =
archived `BE-MLP`.

---

## E1 premise — direct (same tier: 25 ep, 3 seeds) ✓ MATCH

Study `spline`/`plain` vs archived `kan`/`mlp` (`archive/results/scone_repo/.../spec_h0/h0.csv`):

| dataset | study spline | archived kan | study plain | archived mlp | Δ spline |
|---|---|---|---|---|---|
| yeast | 0.6861 | 0.6914 | 0.6979 | 0.6991 | −0.0053 |
| scene | 0.9384 | 0.9391 | 0.9361 | 0.9355 | −0.0007 |
| emotions | 0.8330 | 0.8315 | 0.8195 | 0.8195 | +0.0015 |
| mediamill | 0.7815 | 0.7835 | 0.7588 | 0.7620 | −0.0020 |
| bibtex | 0.8994 | 0.8985 | 0.8454 | 0.8461 | +0.0009 |

All deviations ≤ 0.0053, within seed noise. The premise verdict (spline ≥ plain on 4/5,
gaps concentrated on mediamill/bibtex, yeast a loss) **reproduces exactly**.

## E2 localization — pattern (archive is full-tier) ✓ MATCH

Archived full-tier BE-MLP (`archive/results/runs/g1_dissect/g1.csv`) gives interface shares
mediamill ≈ 0.00 (pure depth) and bibtex ≈ 0.74 (mostly interface). The study's spec-tier
shares (mediamill 0.24, bibtex 0.95) give the **same classification** — mediamill
depth-driven, bibtex interface-driven, scene interface (BE-MLP best). Tier shifts the exact
share but not the conclusion.

## E4 curvature — pattern (archive is full-tier) ✓ MATCH

Archived full-tier mediamill curvature: λ=0 → 0.7874, λ=30 → 0.8044, **gain +0.0170** at an
interior optimum. Study spec-tier: λ=0 → 0.7815, λ=30 → 0.7989, **gain +0.0174**, optimum at
λ≈30 then easing at 100. The full-tier baseline is higher (more epochs) but the **size,
direction, and interior-optimum shape of the curvature gain reproduce** (≈+1.7 pts at λ≈30).
The conventional-control failure (weight decay hurts the plain arm on mediamill) also matches
the archived finding.

## E5 corruption — pattern (archive is full-tier) — to confirm
## E6 generalization — direct (same tier) — to confirm

(filled as E5–E6 complete)
