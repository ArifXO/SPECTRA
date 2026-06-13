# result_report.md — living results

runs/results CSVs and verdict files are the source of truth. Numbers as-is, never
massaged. Failed attempts and contradictory evidence are preserved. Smoke/spec runs are
de-risking only unless a gate says a spec is decisive (H0: yes, 3 seeds; H1: yes).

## Gate status

| Gate | Stage | Status | Verdict file | Commit |
|---|---|---|---|---|
| H0 (premise replication) | 4 | **PASS** (4/5, pattern replicates) | runs/results/spec_h0/h0_verdict.md | d4af739 |
| H1 (lambda=0 recovery)   | 5 | **PASS** (delta = 0.0 exact) | runs/results/spec_h1/h1_verdict.md | 346e998 |
| H2 (curvature, PRIMARY)  | 6 | **PASS** (3/5, mean +0.0025, 3 sig) | runs/results/sweep_h2/h2_verdict.md | a0593bf |
| H3 (the moat)            | 7 | **FAIL** (reframe: regularizer; H2 stands) | runs/results/sweep_h3/h3_verdict.md | e307e52 |
| H4 (per-feature term)    | 8 | **PASS** (5/5 hold floor; mediamill +0.0043 sig) | runs/results/sweep_h4/h4_verdict.md | e307e52 |
| H5 (combination + mech.) | 9 | **FAIL both** (reframe: general gain, no composition) | runs/results/sweep_h5/verdict.md | e307e52+ |

## Variants trained — what, why, and the intuition

Every model is the same SimCLR pipeline (augment -> encoder -> head -> contrastive
loss; linear probe on the frozen representation). The variants differ ONLY in encoder
type and in which extra loss term is switched on:

| Arm | Encoder | Loss | What it exists to show |
|---|---|---|---|
| **MLP+LN** (M0) | MLP, param-matched to the KAN, same LayerNorm | NT-Xent | The conventional baseline. If the KAN can't beat this, there is no project (H0). |
| **KAN+LN** (K0) | KAN (learnable spline edges) | NT-Xent | The KAN baseline every SCONE variant must beat AT THE SAME ENCODER (H2's floor). |
| **K+C** | KAN | NT-Xent + lambda_C * L_curv | The PRIMARY variant. L_curv = closed-form integral of each spline's squared second derivative (c^T Omega c). Intuition: penalize WIGGLE, not size — a steep straight edge is free, a wavy edge is taxed. Weight decay cannot make this distinction; only a spline encoder exposes it. |
| **M+WD** | MLP | NT-Xent + extra weight decay | The fairness control (H3). Weight decay is the closest thing an MLP has to a smoothness knob; it gets the SAME tuning grid and the SAME selection rule. If M+WD gains as much as K+C, the curvature gain is not KAN-specific. |
| **K+F** | KAN | NT-Xent + lambda_F * L_feat | The fallback/secondary term (H4). The KAN's first layer splits additively per input feature, so we can ask each feature's contribution to be (a) stable across the two augmented views and (b) non-redundant across hidden units (Barlow-style cross-correlation). An MLP mixes features immediately — this term cannot even be written for it (the "structural moat"). |
| **K+CF** | KAN | NT-Xent + both terms | The combination (H5a): do the two gains stack? |

All lambda values were selected on the VALIDATION split from grids committed to git
BEFORE the sweeps ran; TEST was consulted once per gate. lambda=0 was always in the
grid, so the worst case is the baseline (bounded downside).

## Plain-English summary of what happened

1. **The premise replicated (H0 PASS).** A spline-edge network (KAN) really does beat a
   size-matched ordinary network (MLP) on these multi-label tables, biggest where there
   are many labels (bibtex +5.2, mediamill +2.2 AUROC points).
2. **The new loss is mathematically safe (H1 PASS).** With both new knobs at zero, SCONE
   is bit-for-bit identical to the baseline — turning it on can help but provably starts
   from "no worse".
3. **The headline (H2 PASS): penalizing spline wiggle helps.** Picking the penalty
   strength honestly on validation, the curvature-regularized KAN beat the plain KAN on
   test on 3/5 datasets (statistically solid on all 3); on the other 2 the selector
   chose ~zero penalty and lost nothing. The gains are small (+0.1 to +1.1 points) but
   this is exactly the bar the previous attempt (KPCL) failed.
4. **But it is not a KAN-exclusive trick (H3 FAIL, reframed).** Giving the MLP its own
   smoothness knob (extra weight decay, tuned identically) helped the MLP just as much —
   on bibtex far more (+5.8 points, suggesting that baseline was under-regularized).
   So the honest claim is "a good regularizer for contrastive KANs", NOT "something
   only KANs can have". The H2 gain itself still stands.
5. **The per-feature term holds its floor (H4 PASS).** It helped where features are
   plentiful and entangled (mediamill +0.4 points, significant), and selected itself
   off elsewhere. Its uniqueness IS structural: the term literally cannot be defined
   for an MLP.
6. **The two terms don't stack, and the "many labels" story is unproven (H5 FAIL x2,
   reframed).** Using both terms together is no better than the better single term. And
   while gains lean toward many-label datasets, bibtex (the most labels) gained nothing,
   so the dose-response claim is dropped: the gain is real but general.

**One-sentence thesis:** spline-native curvature regularization gives a small, honestly
measured, statistically supported improvement to contrastive KAN encoders — bounded
below by the baseline by construction — but it acts as a good regularizer rather than
a capability no other architecture can imitate.

## Results log

### 2026-06-11 — Stage 1: data layer verified (not a hypothesis gate)
Loader prevalence/label-count table (computed from the loaders, `data/prevalence/*.json`):

| dataset | rows | feats | L | cardinality | zero-label rows | min rate | max rate |
|---|---|---|---|---|---|---|---|
| yeast | 2417 | 103 | 14 | 4.237 | 0 | 0.0141 | 0.7513 |
| scene | 2407 | 294 | 6 | 1.074 | 0 | 0.1512 | 0.2214 |
| emotions | 593 | 72 | 6 | 1.868 | 0 | 0.2496 | 0.4452 |
| mediamill | 43907 | 120 | 101 | 4.376 | 1730 | 0.0007 | 0.7714 |
| bibtex | 7395 | 1836 | 159 | 2.402 | 0 | 0.0069 | 0.1409 |

L matches the playbook's expected {yeast 14, scene 6, emotions 6, mediamill 101,
bibtex 159} — Stage 1 STOP check cleared. mediamill's 1730 label-less rows parsed as
zero-label (D1.2 handled). Tests: 7/7 green (parser, split-disjoint+determinism,
no-leakage).

### 2026-06-11 — Stage 2/2b: R1 parity + grid health (pitfall-4 STOP check, not a hypothesis gate)
Parity (param_count.txt): KAN vs MLP system-level diff <=0.0280% on all 5 datasets
(±15% bound, prior-repo expectation <=0.2%). Grid-health diagnostic
(runs/results/diag_grid/diag.csv, 10-epoch KAN+NT-Xent, seed 42, GPU): partition-of-unity
coverage 0.9684–0.9858 on every layer x dataset — ALL >= 0.95, no STOP; out-of-grid
fraction <= 0.049; spline share 0.39–0.59 (splines active everywhere; the bibtex
99%-dead precedent did not recur). Stage 4's H0 spec is unblocked.

### 2026-06-11 — GATE H0: PASS (SPEC DECISIVE, 3 seeds [42,1337,2024], commit d4af739)
KAN+LN vs MLP+LN, NT-Xent, param-matched, 25 epochs, GPU. TEST macro-AUROC means
(runs/results/spec_h0/h0.csv):

| dataset | KAN | MLP | margin |
|---|---|---|---|
| yeast | 0.6914 | 0.6991 | -0.0077 |
| scene | 0.9391 | 0.9355 | +0.0035 |
| emotions | 0.8315 | 0.8195 | +0.0120 |
| mediamill | 0.7835 | 0.7620 | +0.0215 |
| bibtex | 0.8985 | 0.8461 | +0.0523 |

KAN wins 4/5 (criterion >=3/5). The inherited PATTERN replicates, not just the count:
margins concentrate on the high-L sets (bibtex, mediamill) and yeast is a loss — the
same shape as the prior repo's H0. Stage 5 (omega.py/scone.py) is unblocked per R2.

### 2026-06-11 — SPEC H2: no stop condition (de-risk only, NOT decisive; commit a0593bf)
yeast + mediamill, seed 42, 25 epochs (runs/results/spec_h2/spec.csv). Val-probe deltas
vs K0 are ~0 at lambda_c<=1e-2 (flat, expected at spec budget — the KURC magnitude
lesson) and +0.0026 on mediamill at lambda_c=1. Not all-below on both datasets ->
FULL H2 proceeds.

### 2026-06-11 — GATE H2: PASS (FULL, 5 seeds [42,1337,2024,7,9001], 100 ep, commit a0593bf)
THE PRIMARY RESULT. K+C (lambda_c* VAL-selected from the committed grid) vs K0 on TEST
macro-AUROC (runs/results/sweep_h2/{h2.csv,h2_verdict.md}):

| dataset | lambda_c* | test@l* | test@0 | margin | p |
|---|---|---|---|---|---|
| yeast | 1 | 0.7025 | 0.7010 | +0.0015 | 0.0000 |
| scene | 1 | 0.9420 | 0.9418 | +0.0003 | 0.0000 |
| emotions | 1 | 0.8388 | 0.8388 | -0.0000 | 0.5549 |
| mediamill | 1 | 0.7962 | 0.7855 | +0.0107 | 0.0000 |
| bibtex | 0 | 0.9054 | 0.9054 | +0.0000 | 1.0000 |

All four pre-registered criteria met: wins 3/5 (=3 needed), mean margin +0.00248 > 0,
p<0.05 on 3/5 (>=2 needed), lambda*=0 on only 1/5 (<3). The curvature term clears the
bar KPCL measurably failed (Explainer §0). Honest caveats recorded, not massaged:
(a) lambda_c*=1 is the TOP of the pre-registered grid on 4 datasets — the optimum may
lie beyond, but the grid is the registration; no post-hoc extension. (b) bibtex selects
lambda*=0 — the bounded-downside floor behaving as designed. (c) eff_rank at lambda* is
consistently LOWER than at 0 (e.g. mediamill 39.2 vs 43.0): curvature compresses the
representation while improving the probe (mechanism diagnostic, not a gate input).
Branch: Stage 7 (moat control) proceeds; Stage 8 runs as the H5 ingredient.

### 2026-06-11 — GATE H3: FAIL — REFRAME RECORDED (FULL, 5 seeds, commit e307e52)
Four arms, TEST macro-AUROC means (runs/results/sweep_h3/h3_verdict.md):

| dataset | lambda_c* | delta_wd* | K+C | K0 | M+WD | M0 | (K+C−K0) | (M+WD−M0) | interaction |
|---|---|---|---|---|---|---|---|---|---|
| yeast | 1 | 0.001 | 0.7025 | 0.7010 | 0.6904 | 0.6903 | +0.0015 | +0.0000 | +0.0014 |
| scene | 1 | 0.0001 | 0.9420 | 0.9418 | 0.9376 | 0.9376 | +0.0003 | +0.0000 | +0.0003 |
| emotions | 1 | 0.0001 | 0.8388 | 0.8388 | 0.8196 | 0.8196 | -0.0000 | -0.0000 | -0.0000 |
| mediamill | 1 | 1 | 0.7962 | 0.7855 | 0.7627 | 0.7488 | +0.0107 | +0.0139 | -0.0032 |
| bibtex | 0 | 1 | 0.9054 | 0.9054 | 0.8763 | 0.8180 | +0.0000 | +0.0582 | -0.0582 |

Pooled interaction (K+C - K0) - (M+WD - M0) = -0.01196, pooled paired-bootstrap p = 1.0
(needed > 0 with p < 0.05). The fail is driven by the MLP's
extra-weight-decay arm gaining strongly on the high-dim sets (bibtex M+WD - M0 = +0.0582
at delta*=1; mediamill +0.0139) where the KAN curvature gain was small or lambda*=0.
PRE-REGISTERED REFRAME (applied, not negotiated): the contribution is "curvature
regularization for contrastive KANs" — architecture-coupling NOT demonstrated; the H2
same-encoder result STANDS. The paper leads with H2 and reports H3 as the honest limit
of the claim. Evidence: runs/results/sweep_h3/{h3.csv,h3_verdict.md}. Protocol parity
held: same grid magnitudes, same VAL selection rule, same seeds, same budget; M rows
fresh full-budget (spec_h0's MLP runs were not protocol-identical — noted in verdict).

### 2026-06-12 — GATE H4: PASS (FULL, 5 seeds, commit e307e52)
K+F (lambda_f* VAL-selected from {0,1e-3,1e-2,1e-1}) >= K0 on TEST on 5/5 datasets
(criterion >=3/5; the gate's >= criterion makes the floor count). Table
(runs/results/sweep_h4/h4_verdict.md):

| dataset | lambda_f* | val@l* | test@l* | test@0 | margin | p |
|---|---|---|---|---|---|---|
| yeast | 0.001 | 0.6909 | 0.7012 | 0.7010 | +0.0002 | 0.4549 |
| scene | 0 | 0.9387 | 0.9418 | 0.9418 | +0.0000 | 1.0000 |
| emotions | 0 | 0.8178 | 0.8388 | 0.8388 | +0.0000 | 1.0000 |
| mediamill | 0.01 | 0.8047 | 0.7898 | 0.7855 | +0.0043 | 0.0018 |
| bibtex | 0 | 0.9098 | 0.9054 | 0.9054 | +0.0000 | 1.0000 |

Gains: mediamill +0.0043 (p=0.0018), yeast +0.0002; scene/emotions/bibtex selected
lambda_f*=0 and sat exactly on the floor — the bounded-downside property in action. SPEC H4 memory check:
bibtex peak 1.57 GB with feat_subsample=64 (pitfall 6 honored). Moat statement is
STRUCTURAL: no MLP surrogate arm exists (NotImplementedError, tested). Evidence:
runs/results/sweep_h4/{h4.csv,h4_verdict.md}, runs/results/spec_h4/.

### 2026-06-12 — GATE H5: FAIL on both sub-gates — REFRAMES RECORDED (FULL, 5 seeds)
H5a (combination) table, TEST macro-AUROC means (runs/results/sweep_h5/verdict.md):

| dataset | K+CF | K+C | K+F | beats max |
|---|---|---|---|---|
| yeast | 0.7026 | 0.7025 | 0.7012 | yes |
| scene | 0.9420 | 0.9420 | 0.9418 | no |
| emotions | 0.8388 | 0.8388 | 0.8388 | no |
| mediamill | 0.7953 | 0.7962 | 0.7898 | no |
| bibtex | 0.9054 | 0.9054 | 0.9054 | yes |

H5a: K+CF >= max(K+C, K+F) on 2/5 only (yeast, bibtex; mediamill K+CF
0.7953 < K+C 0.7962 — combining diluted the curvature gain). The terms do NOT compose
additively; report them as alternatives, not a sum.
H5b (mechanism): Spearman rho(gain, L) = 0.308, seed-bootstrap p = 0.4451 -> FAIL
(bibtex's lambda*=0 zero gain at L=159 breaks monotonicity), although the coarse
high-L vs low-L contrast was strongly positive (+0.0053 vs +0.0006, p < 1e-4).
PRE-REGISTERED REFRAME (applied): with H2 PASS, the curvature gain is real but GENERAL —
the label-cardinality mechanism claim is dropped; nothing is retracted. Evidence:
runs/results/sweep_h5/{h5.csv,verdict.md,effrank_vs_L.png}.

### 2026-06-11 — GATE H1: PASS (SPEC DECISIVE, yeast seed 42, commit 346e998 + Stage-5 code)
All binding R3 tests green (47 total): Omega vs brute-force integration 1e-4, symmetric,
PSD, band-k EXACT zeros, Greville affine nullspace <=1e-8 (the weight-decay distinction),
recovery loss identity 1e-7 with EXACTLY equal encoder gradients, moat raises on MLP
encoder/head, curv-grad sign tests. Paired run: scone(lambda=0) reproduces the nt_xent
probe with |delta| = 0.0 on val AND test (tolerance 1e-6; identical RNG consumption
confirmed — zero extra draws). lambda_c=1e-2 run: loss finite, L_curv 0.0327 -> 0.0315
(decreasing). Evidence: runs/results/spec_h1/{h1.csv,h1_verdict.md}. The bounded-downside
floor is mathematically in place; lambda sweeps are unblocked.
