# research_notes.md — deriving the project-4 direction (2026-06-12)

This file records the reasoning chain from the three prior projects' evidence + literature
to the candidate mechanisms, and why each was kept or rejected. CLAUDE.md holds the summary;
this is the long form.

## 1. The evidence, compressed

**What is solid (assets):**
- A1. KAN+LN encoder > param-matched MLP+LN under identical NT-Xent on multi-label tabular,
  3× replicated, concentrated on mediamill (L=101, +2.2pp) and bibtex (L=159, D=1836, +5.2pp
  at 25ep; at 100ep K0 0.9054 vs M0 0.8180, and even vs best M+WD 0.8763 the KAN leads by ~3pp).
  *Nobody knows why.* H5b's Spearman test failed, so "label cardinality" is correlated but unproven.
- A2. The knot code S(x) carries label-relevant info that cos(z) does not (KPCL H1: 0.64 vs
  0.51 AUC on mediamill) — but it is too weak to drive any downstream loss (C3 below).
- A3. Curvature penalty L_curv = c^T Omega c helps at the same encoder (SCONE H2 PASS,
  +0.25pp mean, 3/5 sig, honest val-selection) — but extra weight decay buys an MLP just as
  much (H3 FAIL): it is a good regularizer, not a moat. Note lambda_c*=1 sat at the TOP of the
  pre-registered grid on 4/5 datasets — the effect may be under-measured.
- A4. The layer-0 additive decomposition h = sum_p z^(p) is the ONLY surviving structural
  moat (L_feat cannot be written for an MLP; H4 PASS with mediamill +0.43pp sig).
- A5. Oracle headroom on mediamill: a perfect neighbor signal is worth +1.35pp (KPAC oracle);
  structured input features handed to the probe are worth +2.48pp (KPCL H5) — but generic
  quantile binning captures the latter fully (kd_rawbin ≥ kd_real).

**What is falsified (constraints):** see CLAUDE.md table C1–C8. The two most binding:
- C4 (anti-moat): every *global* regularization/penalty benefit was matched by a generic MLP
  surrogate. A defensible moat must be either (i) structurally undefinable for an MLP at parity
  (like the decomposition), or (ii) dependent on the LEARNED, value-varying shape of edge
  functions (a linear layer's per-feature sensitivity is constant in the input value — no
  surrogate can be value-dependent at layer 0).
- C6 (effect size): loss terms moved AUROC by +0.002..+0.01; encoder and augmentation moved it
  by 2–10pp. A thesis-grade positive should pull the augmentation or architecture lever.

## 2. The synthesis that generates the candidates

The intersection of "big lever" (C6) × "uses learned spline shape" (C5) × "additive, bounded
downside" (C2) × "same-encoder claim" (C1) points at exactly one place:

> **The augmentation pipeline, modulated (not replaced) by the trained encoder's own
> layer-0 edge geometry.**

SPLICE failed by replacing corruption with a *different family* (warp). KPCL failed by feeding
a *weak signal* into the loss. SCONE failed the moat because its mechanism was a *global
scalar* penalty. None of the three ever used the learned spline shape to decide *where and how
strongly* the validated corruption acts. That is the gap.

Second, the E-SSL literature gives an independent mechanism-level reason why the current
recipe leaves performance on the table: NT-Xent + feature masking demands invariance to the
masked features, which *suppresses* feature-identity information ("dark side of invariance");
the fix in the literature is to convert invariance pressure into prediction pressure
(equivariance). The KAN's decomposition gives a uniquely well-defined prediction target — the
clean contribution z^(p) of the masked feature — which no MLP can define (same moat class as
L_feat, A4).

## 3. Candidates

### C-A. Sensitivity-calibrated corruption (SpACE: Spline-Adaptive Corruption Equalization) — PRIMARY
**Mechanism.** Keep mask+noise+mixup exactly as validated. For the Gaussian-noise component,
replace isotropic sigma with per-feature, per-value sigma_p(x_p) chosen so the *induced
perturbation in layer-0 contribution space* has equalized magnitude:
sigma_p(x_p) ∝ sigma0 / (||dz^(p)/dx_p||_2 + eps), where dz^(p)/dx_p[q] = phi'_{q,p}(x_p) is
closed-form (B-spline derivative = scaled coefficient first differences + SiLU' base path).
Blend knob alpha in [0,1] between isotropic and equalized noise; alpha=0 recovers the
baseline exactly (C2 satisfied).
**Why it could work.** Under isotropic input noise the encoder receives positives whose
effective strength varies wildly across features and across each feature's range: steep edge
regions are over-augmented (label-destroying), flat regions under-augmented (no invariance
learned). Equalizing in contribution space makes positive-pair difficulty uniform — the
InfoMin "sweet spot" argument applied per-feature-per-value. Big lever (augmentation strength
allocation; SPLICE's own sigma grid moved the probe 3pp).
**Moat.** An MLP first layer has phi'_{q,p}(x) = W_qp = const: its best surrogate is constant
per-feature rescaling by column norms — that arm IS the honest control (plus, for deeper
sensitivity, Jacobian estimation at real extra cost). Value-dependence of layer-0 sensitivity
is undefinable for an MLP at parity. Uses LEARNED coefficients, so the kd_rawbin/quantile
critique (C5) does not apply.
**Risks.** (i) The spread of contribution-space perturbation magnitudes might already be small
→ nothing to equalize (testable training-free, D-A). (ii) Feedback loop: augmentation depends
on current weights → nonstationarity (mitigate: recompute slope map every K epochs from a
frozen copy, like a target network; or anneal). (iii) The constant-per-feature control might
capture most of the gain → C4 repeat (the pre-registered control catches this honestly; the
*claim* then degrades to "feature-adaptive corruption helps, value-dependence adds delta").
**Novelty.** No prior work modulates input corruption by learned univariate edge geometry;
nearest neighbors are viewmaker networks (learned adversarial views, image), InfoMin
(view-strength theory), SCARF (uniform corruption). Khan-GCL perturbs z, not x, for negatives.

### C-B. Contribution-targeted prediction (redirected invariance) — SECONDARY
**Mechanism.** For masked feature p, add lambda_P * || g(z_masked-view) - sg(z^(p)(x_clean)) ||^2
type prediction head loss (sg = stop-grad target, BYOL-style): the representation must *encode
which value was masked away* rather than be invariant to it. lambda_P=0 in grid.
**Why it could work.** Converts the documented feature-suppression cost of masking into a
training signal (E-SSL "explaining-away" synergy); VIME shows mask-reconstruction is a strong
tabular pretext; here the target is denoised/learned (contribution vector, not raw value).
**Moat.** Target z^(p) undefined for MLP (structural, like L_feat).
**Risks.** (i) It's a loss term → small-lever risk (C6); L_feat (same moat class, also
cross-view-contribution-based) bought only +0.43pp on one dataset. (ii) Moving target —
collapse risk if edges flatten (curvature penalty interestingly opposes this). (iii) KPCL C3
ghost: the information content of z^(p) on a fixed grid ≈ smooth function of x_p; predicting
it ≈ predicting x_p (VIME) — the controls (predict raw x_p instead) might match it → C5 repeat.
**Verdict on priors: keep as fallback; weaker expected effect than C-A, same controls burden.**

### C-C. Localize the KAN advantage (mechanism diagnostic, runs regardless)
Param-matched arm "FW-MLP": layer-0 = per-feature univariate spline transforms (no mixing,
i.e., a diagonal KAN layer / learned feature embedding), then MLP mixing layers; vs KAN+LN vs
MLP+LN. If FW-MLP ≈ KAN: the 3×-replicated advantage lives in the learned univariate
transforms (exactly where C-A/C-B operate) — strengthens the thesis spine and pre-empts the
"it's just a feature-wise embedding" review. If FW-MLP ≪ KAN: deep spline structure matters —
redirects mechanism claims. Either outcome is publishable mechanism evidence.
Cost: spec tier (3 seeds × 2 datasets × 25ep ≈ 1.5h GPU worst case, mediamill-dominated).

### Rejected
- Importance-weighted MASKING probabilities from edge energy: per-feature constants → MLP
  column-norm surrogate is exact → guaranteed C4 fail as a moat.
- Knot-interval-preserving corruption (resample within the current spline cell): on the fixed
  uniform grid this is generic value-binning → kd_rawbin precedent (C5) kills specificity.
- Coefficient-perturbation views (SimGRACE-with-Gram-calibration): family taken by
  SimGRACE/MA-GCL; calibration moat is quantitative, not structural → C4 risk; lower priority.
- Hard negatives from KAN statistics on tabular: derivative of Khan-GCL → novelty-thin.
- Another scalar spline penalty (e.g., extending the lambda grid past 1): legitimate
  follow-up inside SCONE's registered protocol, but not a new direction (C6).

## 4. Post-diagnostic synthesis (2026-06-12, after D-A..D-D — see result_report.md)

What the four diagnostics did to the candidates:
- C-A (calibrated corruption): premise WEAK (D-A: sensitivity spread ≤2x). Demoted.
- C-B (contribution-targeted prediction): premise undermined (D-D: layer-0 carries no
  learned corruption structure; invariance forms in depth). Demoted.
- C-C (localization): RAN as D-C — decisive. Two mechanisms:
  interface (bibtex ~97% via fixed basis expansion) vs depth (mediamill ~14%).
- NEW (from D-B, free): the KAN's advantage co-occurs with a 2-3x alignment advantage at
  worse uniformity under identical loss — the architecture buys augmentation contraction.
  Links three previously unconnected observations: SupCon-helps-KAN/DCL-hurts-KAN
  (KPCL 9.7), curvature-helps-with-lambda-at-grid-top (SCONE H2), eff_rank drop at
  lambda* with probe gain (SCONE H2 mechanism note).

**Chosen direction (pending D-E premise spec): project "STRATA" — a two-part thesis.**
1. *Dissection (mechanism chapter):* the KAN contrastive advantage decomposes into a
   spline-basis feature interface (sparse/high-D data; BE-MLP captures it; novel for SSL —
   Gorishniy et al. 2022 is supervised-only) and an emergent deep-composition
   augmentation-contraction (dense data; the D-B alignment signature; not reproducible by
   the interface alone, D-C, and not present at layer-0, D-D).
2. *Exploitation (method chapter):* the deep mechanism has a closed-form, spline-native
   control surface — per-layer curvature energy c^T Omega c — that SCONE only probed
   globally and only up to the top of its registered grid. STRATA extends the range AND
   allocates smoothness by depth (deep layers only, where invariance actually forms per
   D-D). Honest controls pre-registered: per-layer extra WD on the MLP twin (H3-style
   marginal-gain control) AND the absolute-system comparison (best KAN system vs best MLP
   system at parity) as a separate claim — the H3 lesson is that marginal-gain moats fail
   while absolute system superiority survived every control in three projects.
Thesis sentence (draft): "KAN improves tabular contrastive learning through two separable
structural mechanisms — a spline-basis feature interface, and a depth-resolved smoothness
control of augmentation contraction that the closed-form curvature functional uniquely
exposes — neither of which an equal-parameter MLP system reaches."

## 5. Decision protocol

1. **D-A (training-free, today):** on SCONE K0 checkpoints (mediamill, bibtex, yeast), compute
   per-feature-per-value contribution sensitivities s_p(x) = ||phi'_{.,p}(x_p)||_2 over the
   train split. Report the dispersion (e.g., 90/10 quantile ratio) of induced perturbation
   magnitudes under the validated isotropic noise, within-feature (value-dependence) and
   across-feature. C-A premise needs across-feature spread ≫ 1 AND within-feature spread ≫ 1
   (the latter is the part an MLP cannot replicate).
2. **D-C (spec tier):** FW-MLP arm. Decides where mechanism claims may live.
3. If D-A premise holds → implement C-A with pre-registered gates: same-encoder primary
   (KAN + calibrated-corruption vs KAN + isotropic, val-selected alpha/sigma0), moat control
   (constant-per-feature rescaling arm), bounded downside (alpha=0 in grid).
   If D-A premise fails → C-B, with the predict-raw-x_p control pre-registered.
