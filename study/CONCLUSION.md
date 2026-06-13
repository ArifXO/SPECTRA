# CONCLUSION — what this line establishes

This conclusion is assembled only from the six steps of this study (E1–E6) and the full-tier
promotion (E_promotion). It states what the evidence supports, at what strength, and what it
does not.

## The line, in one pass

1. **E1 — premise.** Under identical contrastive training, a parameter-matched spline-edge
   encoder beats a plain fully-connected one on 4/5 datasets, with the wins concentrated on
   the datasets that have many labels.
2. **E2 — localization.** A control that keeps the spline *interface* but removes the
   learnable spline *depth* (the `basis` arm) shows the advantage has **two** sources: a
   fixed feature-interface effect (dominant on binary/sparse data) and a learnable
   **depth** effect (dominant on dense data such as mediamill).
3. **E3 — geometry.** The spline encoder is markedly more **invariant** to the augmentation
   (its two views of a row land closer together), and on the depth-driven dataset that
   invariance is produced by depth, not the interface.
4. **E4 — exploitation.** A **curvature** penalty on the learnable edges improves the spline
   encoder on the depth-driven dataset (interior optimum, +1.7 pts at spec tier), while the
   plain encoder's only analogous control (weight decay) *fails* there. Curvature is a
   depth-mechanism knob, inert on interface-driven data.
5. **E5 — corruption operator.** The advantage **survives a different, standard
   corruption-only augmentation** (+3.4 pts, p≈0), so it is a property of the encoder, not of
   our augmentation choices. A finer claim — that the spline is *more sensitive* to how
   corruption is applied — was **not** established at spec tier and was promoted.
6. **E6 — generalization.** Across nine datasets the advantage is predicted by **label
   count** (Spearman 0.84, p=0.005), not feature type: continuous low-label sets show no
   average gain; every high-label set (binary or continuous) wins.

## Claims, separated by strength

**Confirmed (parameter-matched, multi-seed, significant; promoted to full tier where
marked):**
- A spline-edge encoder beats a matched plain encoder under identical contrastive learning,
  concentrated at high label cardinality. *(E1; E6 trend p=0.005; promoted P1.)*
- The advantage has two separable sources — a fixed spline feature interface and a learnable
  depth effect — identified by the `basis` control. *(E2.)*
- The spline encoder reaches a more view-invariant representation. *(E3.)*
- A curvature penalty exploits the depth mechanism and the plain encoder's analogous control
  does not reproduce it; the best spline *system* beats the best plain *system* at equal
  parameters. *(E4; promoted P2.)*
- The advantage survives a standard corruption-only augmentation recipe. *(E5 SCARF; promoted
  P3.)*

- The spline encoder is **more sensitive to how corruption is applied** than the plain one:
  at full tier the spline's spread across masking channels is ~9× the plain network's
  (0.0154 vs 0.0017). This was *not* visible at spec tier and was resolved by promotion
  (P3) — the plain network's channel sensitivity shrinks with training while the spline's
  persists, so the corruption operator is a genuinely spline-specific design surface.

**Weak / resolved-negative:**
- The contribution-marginalization masking channel helped at spec tier (+0.6 pts, 25
  epochs) but **vanishes at full tier** (+0.15 pts, P3): a training-efficiency effect a
  fully-trained encoder absorbs, not a real method. Reported, not banked.

**Failed / not supported:**
- A *universal* "spline beats plain" claim: it is **false** on low-label datasets (image is
  a loss; yeast loses at spec but flips to a small win at full tier). The honest claim is
  conditional on label count. *(E1, E6, P1.)*
- Curvature as a general-purpose knob: it does **nothing** on interface-driven data. *(E4.)*

**Open / promising but unproven:**
- Whether the depth advantage scales to larger dense high-label datasets (only mediamill
  covers that regime here).
- A mechanistic reason *why* a spline composition reaches invariance a linear one cannot —
  characterized here (E3), not explained.

## The defensible thesis (one paragraph)

A spline-edge (Kolmogorov–Arnold) encoder improves self-supervised contrastive learning on
tabular data **specifically when there are many labels**, and it does so through two
identifiable structural routes: a parameter-free spline **feature interface** that re-embeds
each input into several basis channels (dominant on sparse/binary data), and a learnable
**depth** mechanism that builds augmentation-invariant, many-directional representations
(dominant on dense data). The depth mechanism is *exploitable* through a closed-form
curvature penalty whose only conventional analogue (weight decay) fails on the same data,
and the whole advantage survives a standard corruption-only augmentation — so it is a
property of the architecture, not of the training recipe. The claim is bounded honestly: it
does **not** hold at low label counts, and the finer "corruption operator is a
spline-exclusive design surface" remains unproven. This is why the result is more than "use a
KAN": it says *when* (many labels), *why* (interface + depth, with measured geometry), and
*how to push on it* (curvature on the depth route), with the negative regimes stated plainly.

## Full-tier promotion (5 seeds, 100 epochs) — outcome

The decisive steps were promoted; full results in `E_promotion/PROMOTION.md`. Summary:

- **P1 premise — upheld and strengthened.** spline ≥ plain on **5/5** (every p < 0.001);
  gaps still concentrate at high label count (mediamill +4.1 pts, bibtex +8.7 pts).
- **P2 curvature — upheld.** Interior optimum at λ≈30, **+1.7 pts** on the spline arm; the
  plain control (extra weight decay) does essentially nothing (+0.1 pt). Best spline system
  beats best plain system by **+5.7 pts** at parity.
- **P3 corruption — both questions resolved.** The channel-sensitivity **asymmetry is
  confirmed** (spline ~9× the plain spread); the SCARF advantage holds (**+3.4 pts**, p≈0);
  the contribution-marginalization trick **self-repairs to ~0**. So the corruption operator
  is a spline-specific surface, but the one specific trick we tried on it is not a method.

A process note kept for honesty: the first pass of the promotion analyzer mis-averaged the
input-masking and SCARF runs together (both carry `mask_channel="input"`), which would have
falsely reported the contribution trick as "holding". The raw runs are deterministic
(identical across blocks); the analyzer was fixed to separate the SCARF runs, and the
corrected numbers are above. This is logged in `VALIDATION.md`.
