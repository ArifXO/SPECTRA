# CAL500 — a second dense, continuous, high-label dataset (full tier)

**Goal.** The report's future work flagged that mediamill was our *only* dense, continuous,
high-label dataset, so the depth mechanism's generalisation rested on a single point. CAL500
is the canonical second such dataset, added here to test it.

**Dataset.** CAL500 (MULAN repository, `tsoumakas/mulan`): 502 songs, **68 continuous audio
features** (0% binary; median 501 distinct values per feature), **174 labels**, label
cardinality 26.0. It is the *highest* label count in the whole study and is fully continuous —
but it has by far the *fewest rows* (502; train split ≈ 300).

**Protocol.** plain / basis / spline, parameter-matched (≈299.5k params each, within 0.03%),
100 epochs, 5 seeds [42,1337,2024,7,9001], identical to the rest of the study. Data:
`study/E_cal500/results/cal500.csv`.

## Result (full tier, 5 seeds)

| arm | test macro-AUROC | alignment ↓ | uniformity ↓ | eff. rank ↑ |
|---|---|---|---|---|
| plain | 0.5810 ± 0.0067 | 0.226 | −2.92 | 31.7 |
| basis | 0.5634 ± 0.0065 | 0.261 | −2.99 | 47.8 |
| spline | 0.5786 ± 0.0114 | **0.153** | −2.20 | **48.6** |

- **spline − plain gap = −0.0024, p = 0.71** (a statistical tie; the spline does **not** win).
- basis is the weakest arm; interface share is not meaningful (the gap is ≈0/negative).
- All three arms sit near 0.58 AUROC — CAL500 is very hard (≈300 training songs, 174 labels,
  many rare tags).

## What this means (honest reading)

**The spline advantage does not appear on CAL500, even though it has the highest label
count.** This is a genuine negative for the "more labels → bigger spline gap" law and an
important bound on the thesis.

The most likely explanation is **row count, not feature type or label count**. Compare the two
dense, continuous, high-label datasets:

| dataset | rows | features | labels | spline − plain gap (full tier) | reading |
|---|---|---|---|---|---|
| mediamill | 43 907 | 120 (cont.) | 101 | **+0.0408** (p<0.001), depth-driven | high-label **and** data-rich |
| CAL500 | 502 | 68 (cont.) | 174 | **−0.0024** (p=0.71), no gain | high-label but **data-starved** |

mediamill has ~85× more rows. With only ~300 training songs and 174 labels, the contrastive
representation never becomes good enough (all arms ≈0.58 AUROC) for the depth mechanism to pay
off at the probe.

**A telling detail:** the spline encoder still shows its usual *geometric* signature on CAL500
— it is markedly more view-invariant (alignment 0.153 vs plain 0.226) and less collapsed
(effective rank 48.6 vs 31.7). The depth-built invariance is *present*; it simply does not
convert into a linear-probe advantage when there are too few rows to learn a strong
representation in the first place.

## Refined claim

High label cardinality is **necessary but not sufficient** for the spline advantage: the
dataset also needs enough rows for the contrastive representation to develop. CAL500 (high
labels, few rows) is the clean counterexample to a label-count-only law; the earlier
correlation (Spearman 0.912 at full tier) holds across datasets that are not severely
data-starved, and breaks on the one that is.

## Limitation and next step

The confound (high labels vs many rows) cannot be cleanly separated with the freely available
datasets: CAL500 is the only dense, continuous, high-label set besides mediamill, and it is
small. A definitive test needs a **large, dense, continuous, high-label** dataset, which
remains hard to source under truly open access (CAL500 is the canonical one and it is small;
larger high-label sets such as delicious/eurlex are sparse/binary). This is logged as the key
open data-coverage gap.

## Honesty note

This is reported as a **negative / bounding result**, with the same prominence as the positive
findings. It does not retract the mediamill depth result; it qualifies the generalisation claim
and identifies row count as the probable moderating variable. Source numbers:
`study/E_cal500/results/cal500.csv` (no values hand-entered).
