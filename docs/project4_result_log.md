# result_report.md — Project 4 living results

## Gate status (full tier, frozen criteria in PLAYBOOK.md)

| Gate | Status | Evidence |
|---|---|---|
| G0 (sanity) | PASS (8/8 tests) | tests/test_p4.py |
| G1 (dissection) | DONE — two-mechanism split confirmed | runs/g1_dissect/g1_verdict.md |
| G2a (same-encoder, extended curvature) | **FAIL** (wins 2/5; selection misfires on tiny sets) | runs/g2_range/g2_verdict.md |
| G2b (absolute system) | **PASS 5/5, all p<0.05** | runs/g2_range/g2_verdict.md |
| G2c (interaction, reported) | negative (pooled -0.013, p=1.0) — same shape as SCONE H3 | runs/g2_range/g2_verdict.md |
| G3 (allocation) | DROPPED at spec (D-E) | diagnostics/d_e_out |

## 2026-06-12/13 — G1 (full tier): the dissection

| dataset | M0 | BE-MLP | K0 | interface share | p(BE>M0) | p(K0>BE) |
|---|---|---|---|---|---|---|
| yeast | 0.6903 | 0.6979 | 0.7010 | +0.71 | 0.14 | 0.37 |
| scene | 0.9376 | **0.9442** | 0.9418 | +1.59 | 0.0000 | (BE > K0) |
| emotions | 0.8196 | 0.8300 | 0.8388 | +0.54 | 0.0047 | 0.0002 |
| mediamill | 0.7488 | 0.7489 | 0.7855 | **+0.00** | 0.45 | 0.0000 |
| bibtex | 0.8180 | 0.8824 | 0.9054 | **+0.74** | 0.0000 | 0.0000 |

The two-mechanism dissection holds at full tier: the parameter-free spline interface
reproduces 74% of the bibtex gap (and on scene BE-MLP is the BEST arm outright), while
mediamill is a pure depth effect (share 0.00). BE-MLP alignment stays MLP-range
(0.10-0.23) on all sets — the alignment property is exclusively a depth phenomenon.

## 2026-06-12/13 — G2 (full tier): range-extended curvature + symmetric WD control

| dataset | lambda* | K@l* | K gain | p | delta* | M@d* | M gain | K@l* − M@d* | p_abs |
|---|---|---|---|---|---|---|---|---|---|
| yeast | 1 | 0.7025 | +0.0015 | 0.0000 | 0.001 | 0.6904 | +0.0000 | +0.0122 | 0.0196 |
| scene | 30 | 0.9410 | -0.0008 | 0.78 | 1e-4 | 0.9376 | +0.0000 | +0.0033 | 0.0000 |
| emotions | 100 | 0.8297 | -0.0091 | 1.00 | 1e-4 | 0.8196 | -0.0000 | +0.0101 | 0.0000 |
| mediamill | **30** | **0.8044** | **+0.0189** | **0.0000** | 1 | 0.7627 | +0.0139 | **+0.0416** | 0.0000 |
| bibtex | 0 | 0.9054 | +0.0000 | 1.00 | 3 | 0.8813 | +0.0633 | +0.0241 | 0.0000 |

- **G2a FAIL (recorded, not relitigated):** wins 2/5. The fail is a SELECTION failure on
  the two smallest datasets: val picked lambda=30/100 on scene/emotions where test says
  ~0/-0.9pp (val-test divergence; 593-2407 rows). Where the depth mechanism lives
  (mediamill), the extended range DOUBLED the same-encoder gain vs SCONE H2:
  **+1.89pp at lambda*=30 (interior optimum, as D-E predicted), p=0.0000** — the largest
  same-encoder loss-side gain in the four-project line.
- **G2b PASS 5/5 (all p_abs < 0.05):** the best KAN system beats the best MLP system at
  parameter parity on every dataset, after giving the MLP its own extended-WD selection
  (incl. bibtex, where extended WD buys the MLP +6.3pp and it still loses by 2.4pp).
- **G2c:** pooled interaction -0.013 (p=1.0) — bibtex-dominated, same shape as SCONE H3:
  marginal-gain moats remain unprovable; the absolute-system claim is the defensible one.
- Honesty flags: emotions lambda*=100 sits at the extended grid top; selection optimism
  grows with grid width on small datasets (exploratory note: a 1-SE selection rule fixes
  scene/emotions to lambda*~0 — NOT applied to the gate, recorded as future protocol).

Source of truth: `diagnostics/*_out/*.csv`. Numbers as-is. Diagnostics are de-risking
evidence for direction choice, not hypothesis gates (no gates registered yet).

## 2026-06-12 — D-A: edge-sensitivity dispersion (training-free, SCONE K0 checkpoints)

Premise test for candidate C-A (sensitivity-calibrated corruption). Per-feature local
sensitivity s_p(x) = ||dz^(p)/dx_p|| of trained layer-0 edges, train split, seeds {42,1337}.

| dataset | within-feat q90/q10 (med) | across-feat q90/q10 | mask vs noise budget |
|---|---|---|---|
| yeast | 1.68 / 1.70 | 1.13 | 0.075 vs 0.058 |
| mediamill | 1.73 / 1.75 | 1.43 | 0.161 vs 0.136 |
| bibtex | 1.00 (binary feats) | 1.27 | 0.029 vs 0.042 |

**Verdict: C-A premise WEAK.** Sensitivity spread is ≤2x (not orders of magnitude); on
bibtex within-feature variation is degenerate. Equalizing a 1.7x spread is a small lever.
C-A demoted. (File: diagnostics/d_a_out/d_a.csv)

## 2026-06-12 — D-B: K0 vs M0 representation geometry (free, from SCONE artifacts)

K0 = KAN+LN NT-Xent (sweep_h2 lambda=0), M0 = MLP+LN NT-Xent (sweep_h3 delta_wd=0), 5 seeds, 100 ep.

| dataset | K0 auroc | M0 auroc | K0 align | M0 align | K0 unif | M0 unif | K0 rank | M0 rank |
|---|---|---|---|---|---|---|---|---|
| yeast | 0.7010 | 0.6903 | 0.091 | 0.164 | -2.24 | -3.36 | 57.8 | 44.7 |
| scene | 0.9418 | 0.9376 | 0.062 | 0.109 | -2.53 | -3.42 | 54.4 | 44.3 |
| emotions | 0.8388 | 0.8196 | 0.124 | 0.190 | -2.18 | -2.95 | 49.8 | 34.6 |
| mediamill | 0.7855 | 0.7488 | 0.056 | 0.104 | -2.72 | -3.19 | 43.0 | 24.7 |
| bibtex | 0.9054 | 0.8180 | 0.054 | 0.158 | -2.35 | -3.31 | 59.6 | 60.2 |

**Finding (novel, robust, 5/5 datasets): the KAN encoder achieves 2-3x better augmentation
alignment at WORSE uniformity and (mostly) higher effective rank, and the probe advantage
tracks the alignment advantage.** The KAN occupies a different alignment-uniformity
operating point under the identical loss/temperature. Consistent with: SupCon (extra
alignment pressure) helping the KAN while DCL (extra uniformity pressure) hurting it
(KPCL 9.7), and with curvature smoothing (an alignment mechanism) helping (SCONE H2).
(File: diagnostics/d_b_out/d_b.csv)

## 2026-06-12 — D-C: BE-MLP localization (9 trained runs, spec_h0 protocol exactly)

Identity: a fixed-grid KANLayer == Linear over the fixed expansion
e(x) = concat_p [silu(x_p), B_1..B_8(x_p)]. BE-MLP = the param-matched MLP twin fed e(x).
3 seeds [42,1337,2024], 25 ep; kan/mlp rows reused from SCONE spec_h0/h0.csv (same protocol).

| dataset | MLP+LN | BE-MLP | KAN+LN | interface share of the gap |
|---|---|---|---|---|
| yeast | 0.6991 | 0.6941 | 0.6914 | n/a (KAN loses) |
| mediamill | 0.7620 | 0.7650 | 0.7835 | ~14% |
| bibtex | 0.8461 | 0.8971 | 0.8985 | **~97%** |

**Finding: the KAN advantage has TWO distinct mechanisms.** Sparse/binary high-D data
(bibtex): the fixed spline basis expansion at the input interface is the whole effect —
no learned spline needed. Dense continuous data (mediamill): the interface contributes
little; the advantage needs the deep spline composition.
(File: diagnostics/d_c_out/d_c.csv)

## 2026-06-12 — D-D: corruption-decoupling at layer-0 (training-free, K0 checkpoints)

Proposition tested: spline edges learn to decouple corruption displacement from signal
spread per feature (a linear interface fixes this ratio at a data constant). Measured
gain = lin_ratio / kan_ratio (>1 means learned decoupling), mask and noise channels.

| dataset | mask_gain | noise_gain | init mask_gain |
|---|---|---|---|
| yeast | 0.99 | 0.87 | 0.95 |
| scene | 1.01 | 0.88 | 0.85 |
| emotions | 1.19 | 1.08 | 1.17 |
| mediamill | 0.78 | 0.64 | 0.71 |
| bibtex | 1.04 | 1.08 | 0.35 |

**Verdict: REFUTED at layer-0.** No trained per-feature decoupling (gains ~1, mediamill
< 1); the D-B alignment advantage must be emergent from depth (layer composition + LN),
not from single-edge shaping. Mechanism claims must target depth, not the first layer.
(File: diagnostics/d_d_out/d_d.csv)

## Synthesis after D-A..D-D

The defensible direction: **the smoothness -> alignment -> probe pathway in deep spline
composition**, plus the two-mechanism dissection as the thesis "why" chapter. SCONE's own
H2 left the curvature optimum AT the top of its registered grid (lambda_c*=1 on 4/5) —
the effect was never traced past it, and curvature was never allocated by depth (D-D says
layer-0 is not where invariance forms — uniform allocation is probably wrong).

## 2026-06-12 — D-E: extended + depth-allocated curvature (mediamill, seeds {42,1337}, 25 ep)

Spec-tier premise test for the project-4 method chapter. (File: diagnostics/d_e_out/d_e.csv)

| arm | val (mean) | test (mean) | alignment | uniformity | eff_rank |
|---|---|---|---|---|---|
| uniform λ=0 | 0.8013 | 0.7843 | 0.058 | -2.62 | 41.0 |
| uniform λ=1 | 0.8049 | 0.7891 | 0.062 | -2.72 | 37.1 |
| uniform λ=3 | 0.8059 | 0.7910 | 0.068 | -2.78 | 35.7 |
| uniform λ=10 | 0.8075 | 0.7935 | 0.077 | -2.83 | 34.5 |
| uniform λ=30 | 0.8110 | 0.7981 | 0.087 | -2.84 | 33.2 |
| layer0-only λ=3 | 0.8036 | 0.7885 | 0.061 | -2.60 | 40.0 |
| deep-only λ=3 | 0.8038 | 0.7873 | 0.072 | -2.82 | 37.4 |

**Three findings:**
1. **RANGE (supported, strongly):** the curvature gain rises MONOTONICALLY through λ=30
   (+1.4pp test over λ=0 at spec budget; H2's registered grid stopped at λ=1 where the
   gain was +0.5pp here). The optimum lies at or beyond λ=30 — SCONE H2 truncated a much
   larger effect. → G2 (range extension, symmetric grids for the WD control, which was
   ALSO grid-truncated at delta*=1 in H3) is the method chapter.
2. **ALLOCATION (refuted):** at matched λ=3, uniform scope ≥ both partial scopes
   (test 0.7910 vs 0.7885/0.7873). Depth-allocated curvature is dropped (G3 deleted).
3. **MECHANISM (inverted, now coherent):** with rising λ, uniformity improves monotonically
   with the probe while alignment DEGRADES. Curvature is not an invariance mechanism; it
   REBALANCES the KAN's natural operating point (D-B: extreme alignment, poor uniformity)
   toward uniformity. G4's mediation analysis targets uniformity, not alignment.
