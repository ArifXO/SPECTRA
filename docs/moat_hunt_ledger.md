# MOAT_HUNT.md — the systematic search for a KAN-specific contrastive mechanism

Date: 2026-06-13. Goal (the original brief): a loss / augmentation / regularization
mechanism that (a) uses structure unique to the KAN, (b) improves the KAN contrastive
learner, and (c) has NO effective MLP counterpart — either structurally impossible at
parity or empirically unmatched by its best surrogate. Pre-registered predictions are
written BEFORE each spec run; this file is committed before execution (the commit is the
registration).

## What four projects teach about where a moat can and cannot live

- DEAD CLASS 1 — global parameter penalties (curvature, Dirichlet/contraction energies,
  occupancy entropy): every scalar functional of the spline coefficients has weight decay
  as an MLP surrogate that matches the marginal gain (SCONE H3, G2c — twice confirmed).
- DEAD CLASS 2 — fixed-grid discrete structures (knot codes, interval-preserving
  corruption): generic quantile binning matches them (KPCL A1 kd_rawbin).
- DEAD CLASS 3 — weak activation-derived weighting signals (0.6-AUC class): add ~0
  however injected (KPCL 9b-9.6).
- LIVE CLASS — operations REQUIRING the layer-0 additive decomposition h = sum_p z^(p):
  undefinable for an MLP at parity (L_feat precedent, SCONE H4). Weakness so far: only
  loss-term uses were tried, and loss terms are a small lever (C6). The big levers are
  augmentation and architecture.

=> The hunt targets: **decomposition-class operations on the AUGMENTATION lever.**

## Idea ledger (kill reasons recorded; survivors spec-tested)

| id | idea | verdict on paper |
|---|---|---|
| M1 | preimage resampling: corrupt x_p within the encoder-equivalence set of z^(p) | premise dubious — D-A measured ~1.7x sensitivity spread and curvature pushes edges toward linear/injective; equivalence sets ~ intervals ~ calibrated noise (demoted C-A). HOLD as fallback |
| M2 | edge-energy-weighted masking probabilities | per-feature constants -> MLP column-norm surrogate. DEAD (class 1) |
| M3 | deep-layer Dirichlet/contraction penalty | scalar parameter functional -> WD surrogate. DEAD (class 1) |
| M4 | per-feature contrastive similarity at layer 0 | activation-level small lever; L_feat precedent says tiny. HOLD |
| M5 | grid-extension curriculum (progressive G) | changes parameter count mid-run — breaks R1 parity story. DEAD for this thesis |
| M6 | contribution-swap negatives: h - z^(p)(x_p) + z^(p)(x'_p) | IDENTITY: equals input feature-swap (SCARF corruption) for BOTH architectures — additivity makes the swap input-expressible. NO moat. DEAD |
| M7 | **contribution mixup**: per-feature mixing in edge-output space, lam_p z^(p)(a) + (1-lam_p) z^(p)(b) | for an MLP layer-0 this is EXACTLY per-feature input mixup (linearity); for a KAN the mixed contribution generally lies OFF the curve phi_p(R) — not expressible by any input. Structural moat on the augmentation lever. SPEC-TEST (second) |
| M8 | knot-occupancy equalization | KURC precedent: weak. DEAD |
| M11 | **decomposition masking**: replace the mask corruption x_p -> 0 by exact feature marginalization at layer 0, z^(p) -> mean_b z^(p) | see below. SPEC-TEST (first) |

## M11 in full — the asymmetric-by-identity moat candidate

**The observation.** The validated corruption masks by setting x_p = 0 (post-
standardization). What this does to the representation differs by architecture:
- MLP layer-0: contribution x_p W_p -> 0, and the mean contribution over standardized
  data is E[x_p] W_p ~ 0. So for an MLP, zero-masking IS (to O(batch-mean)) exact
  marginalization of the feature: "replace the feature's effect by its average effect."
- KAN layer-0: contribution phi_p(x_p) -> phi_p(0), and phi_p(0) != E[phi_p(x_p)] in
  general. Zero-masking injects a BIASED spurious value (D-A measured the displacement:
  mediamill 0.161, yeast 0.075, bibtex 0.029 mean contribution-space shift).

**The mechanism.** Masking is supposed to mean "this feature is missing." For the KAN it
instead means "this feature took the specific value 0" — a systematic corruption bias the
MLP does not suffer. The KAN uniquely ADMITS the fix, because only the KAN exposes
z^(p): replace masked features' contribution vectors by their batch-mean contribution
(drop-to-mean) instead of phi(0). The MLP control arm is a NO-OP BY IDENTITY — the
strongest possible moat statement: the mechanism is only definable for the KAN, and the
MLP already has it for free, so any KAN gain is architecture-specific by construction.

**Pre-registered predictions (written before the spec run):**
- P1: drop-to-mean beats zero-masking on mediamill (largest measured phi(0) bias) by
  >= +0.3pp val and test at spec tier (25 ep, 2 seeds).
- P2: effect ordering follows the measured bias: mediamill > yeast; enron ~ 0
  (its masking displacement is already near-invariant — S4: BE-MLP s0 alignment 0.006).
- P3: drop-to-zero (removing the feature's mean too) <= drop-to-mean.
- Bounded downside: the knob is WHICH mask channel is used; the baseline arm is the
  unchanged pipeline.

**Spec design** (`p6/spec_m11_dropmask.py`): datasets {mediamill, yeast, enron}, seeds
{42, 1337}, 25 ep; arms {zero (baseline pipeline), dropmean, dropzero}; mask_prob 0.2,
noise+mixup unchanged (input-space). 18 runs.

## M7 in full — contribution mixup (queued second)

Replace/augment the input-mixup channel: with per-feature lam_p ~ U(1-alpha, 1), mix
CONTRIBUTIONS of the batch-partner at layer 0. For the MLP this is exactly per-feature
input mixup (definable; that IS the honest control arm); for the KAN it creates hidden
states off the edge-function image — a view family input-space augmentation cannot
express. Predictions to be registered if/when M11's verdict is in.

## Results

### M11 spec (runs/m11_dropmask/m11.csv; 2 seeds, 25 ep) — SIGNAL on mediamill

| dataset | zero (baseline) val/test | dropmean val/test | dropzero val/test | delta test (dropmean) |
|---|---|---|---|---|
| mediamill | 0.7970 / 0.7771 | 0.8057 / 0.7869 | 0.8051 / 0.7865 | **+0.98pp** (s42 +0.85, s1337 +1.11) |
| yeast | 0.6749 / 0.6848 | 0.6736 / 0.6844 | 0.6712 / 0.6848 | -0.04pp (~0) |
| enron | 0.6995 / 0.7029 | 0.6816 / 0.6979 | 0.6732 / 0.6921 | -0.50pp (within 2-seed noise) |

Prediction scorecard: **P1 MET** (mediamill +0.98pp >= +0.3pp, both seeds consistent);
P2 ordering mediamill > yeast holds; enron predicted ~0, observed mildly negative
(val clearly negative — but enron val is the known-unreliable 340-row split);
**P3 MET** (dropzero <= dropmean everywhere). MLP identity check: the printed gaps
(0.05-0.11) are exactly the O(std/sqrt(B)) finite-sample residue of mean(x_p) over 512
rows — the population identity stands; stated precisely now rather than as "~0".
Mechanism signature: dropmean WORSENS alignment (0.088 vs 0.057) while improving the
probe — the same inversion as curvature: the phi(0) bias was spending invariance
capacity on a spurious direction.

### Refined theory after the first spec (noted before the confirmation ran)

Why mediamill gains and enron does not: zero-masking has two opposing roles.
(i) On DENSE data, 0 is an in-distribution value -> masking is AMBIGUOUS (the encoder
cannot tell "missing" from "actually ~0") and phi(0) injects a biased contribution:
marginalization fixes a real corruption defect -> gain.
(ii) On BINARY standardized data, 0 lies BETWEEN the two real values (never occurs) ->
phi(0) acts as a clean learnable MASK TOKEN telling the encoder which features were
corrupted; marginalization destroys that information -> no gain / mild loss.
Falsifiable corollary for later: a LEARNED per-feature mask-token contribution should
match or beat both channels on both data types. (Not run yet; scope control.)

### M11 confirmation (P4, registered before run)

P4: on mediamill, dropmean+lambda30 >= zero+lambda30 + 0.3pp test (the masking fix is a
different channel than curvature and is not subsumed by it). 2x2 factorial
{zero,dropmean} x {0,30}, 3 seeds. -> runs/m11_confirm/

**P4 FAILED** (3-seed means, runs/m11_confirm/m11c.csv):

| arm | val | test |
|---|---|---|
| zero + l0 | 0.7988 | 0.7815 |
| dropmean + l0 | 0.8062 | 0.7876 (+0.61pp; per-seed +0.85/+1.11/-0.12) |
| zero + l30 | 0.8135 | 0.7989 |
| dropmean + l30 | 0.8160 | 0.7985 (-0.04pp vs zero+l30) |

The dropmean gain replicates at lambda=0 (2/3 seeds, mean +0.61pp) but is SUBSUMED by
curvature: at lambda=30 it adds nothing. Coherent mechanism: smoothing flattens phi, so
phi(0) approaches the mean contribution — curvature and dropmean are two handles on the
SAME defect (the masking-bias channel). Supporting evidence: curvature's marginal gain
shrinks from +1.74pp (over zero) to +1.09pp (over dropmean) — shared variance.

**M11 verdict: mechanism insight, not a method moat.** It explains part of WHY curvature
helps (and why F4's pure-uniformity push could not match it), and it survives as the
cleanest demonstration that the corruption operator interacts with edge-function shape.
The mask-token variant is also killed on paper: h' = h + sum_masked (m_p - x_p W_p) is
available to an MLP too (its layer-0 pre-activation is additively decomposable as rank-1
terms) — additive substitution is not KAN-specific; only NONLINEAR per-feature
contribution structure is.

### M7 contribution mixup — predictions (registered before run)

- P5: KAN+cmix > KAN+baseline on mediamill test by >= +0.3pp (off-curve positives are a
  usable view family).
- P6 (the moat clause): KAN+cmix > KAN+inmix_pf (per-feature input mixup, the strongest
  MLP-expressible analogue) — if instead cmix ~ inmix_pf, any gain is granularity, not
  the off-curve property, and the moat claim dies honestly.
- P7: effects strongest on mediamill (dense; mixture states meaningful), ~0 on enron
  (binary; mixtures of two-point features are out-of-manifold noise).

### M7 spec results — REFUTED (runs/m7_cmix/m7.csv; 2 seeds, 25 ep)

| dataset | baseline test | inmix_pf test | cmix test |
|---|---|---|---|
| mediamill | 0.7771 | 0.7775 | 0.7612 (**-1.6pp**) |
| yeast | 0.6848 | 0.6803 | 0.6835 |
| enron | 0.7029 | 0.6767 | 0.6783 |

P5 FAIL (cmix hurts mediamill), P6 FAIL (cmix <= inmix_pf), P7 half-right (enron hurt by
BOTH per-feature variants). The off-curve property is a LIABILITY: mixed contributions
are out-of-distribution for the deeper layers. M7 dead.

### Final escape-hatch control — BE-MLP + extended WD (runs/bewd_control/, mediamill)

delta=0: test 0.7646 (best); delta=1: 0.7634; delta=3: 0.7573 — extra WD HURTS BE-MLP,
alignment stays MLP-range (~0.10). Every MLP-side system (M0, M+WD, BE, BE+WD) now
tested and beaten by every KAN system (K0 0.7815 .. K+l30 0.7989) at matched protocol.

## Full-tier confirmation predictions (registered before the overnight chain, 2026-06-13)

- P8a (channel triangulation, mediamill, 100 ep, 5 seeds): KAN+marg (SCARF-style
  marginal resampling) ~ KAN+dropmean > KAN+zero at lambda=0 — both marginalize the
  masked feature, one stochastically, one exactly.
- P8b (the asymmetry control): MLP+marg ~ MLP+zero (no defect to fix at a linear
  interface).
- P9 (subsumption replicates at full tier): at lambda=30, zero ~ dropmean ~ marg
  (curvature absorbs the channel differences).
- P10 (faithful SCARF baseline, corruption-only rate 0.6): KAN+SCARF > MLP+SCARF (the
  encoder advantage survives the literature protocol), both reported as baselines.
- P11 (dissection at full tier): the S4 pattern replicates — mediamill KAN alignment
  drops sharply s0->s1 while no MLP-side arm's does; enron KAN advantage present at s0.
- P12 (escape hatch at full tier): BE+WD(delta*) < K0 on mediamill.

### Full-tier block A results (runs/full_confirm/a_m11.csv; 5 seeds, 100 ep, mediamill)

| channel | KAN l=0 | KAN l=30 | MLP l=0 |
|---|---|---|---|
| zero | 0.7874 | 0.8044 | 0.7466 |
| dropmean | 0.7889 | 0.8039 | — |
| marg (SCARF-style) | 0.7735 | 0.7955 | 0.7449 |

- **P8a FAIL:** dropmean-zero = +0.0015 (p=0.29) — the spec-tier M11 gain (+0.6-1.0pp at
  25 ep) largely disappears at 100 ep. The phi(0) bias is real but SELF-REPAIRED by
  sufficient training; M11 is a training-efficiency effect, not an asymptotic one.
  MOAT_REPORT leg 2 downgraded accordingly.
- **P8b PASS:** MLP channel-indifferent (marg-zero -0.0017, p=0.63).
- **P9 PASS:** curvature subsumes the channels (zero ~ dropmean at l=30).
- **NEW (full-tier robust): corruption-channel sensitivity is an architecture property.**
  KAN spread across channels 1.5pp (marg harmful, p~1.0 wrong-direction); MLP spread
  0.2pp. ~9x asymmetry, 5 seeds, 100 ep — the cleanest surviving statement of the
  corruption-operator/edge-function interaction.

## VERDICT: see MOAT_REPORT.md — the moat is the learnable-corruption-operator claim
(emergent deep invariance + the M11 defect/repair channel + the curvature knob),
system-level, with P4/P5/P6 failures honestly bounding what it is not.
