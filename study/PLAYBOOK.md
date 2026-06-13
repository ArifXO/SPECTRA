# PLAYBOOK — a single experimental line on spline-edge encoders for contrastive learning

This document is written **before** the experiments run. It fixes the sequence, the
decision rules, and the protocol so the study is one disciplined line rather than a
scatter of probes. Each step E1..E6 produces exactly one results document with the same
shape: (1) a plain-language primer — *what every term means* — then (2) method, (3) a
results table, (4) the decision taken, (5) the rationale and intuition. The conclusion is
derived from the line, not assumed.

## The question

Kolmogorov–Arnold networks (KANs) replace each scalar weight of a fully-connected layer
with a small learnable 1-D function (a spline) on the edge. We ask, for self-supervised
**contrastive** learning on multi-label tabular data: *does this edge-function structure
help, where does any help come from, and can it be turned into something a conventional
network cannot do?* "Swap the network and measure" is the start, not the answer.

## Fixed protocol (identical across the whole line)

- **Encoders**, all parameter-matched within 15 % (usually < 0.2 %):
  `plain` (conventional fully-connected), `basis` (plain network fed a fixed per-feature
  spline-basis expansion of the input), `spline` (the KAN).
- **Contrastive objective:** NT-Xent (temperature 0.5) on two augmented views; encoder
  frozen afterward and read out by a linear probe (macro-AUROC). Augmentation =
  feature-mask (0.2) + Gaussian noise (0.1) + mixup (0.2).
- **Splits** 60/20/20 (multi-label-stratified, seed 42); scaler fit on train only.
- **Tiers:** *spec* = 25 epochs, seeds [42,1337,2024] (the working tier for this line);
  *full* = 100 epochs, seeds [42,1337,2024,7,9001] (promotion tier for decisive steps).
- **Significance:** paired seed-bootstrap, one-sided, 10⁴ resamples.
- **Bounded downside:** every intervention has an off setting (λ=0, baseline channel) so
  the worst case is the baseline, never a regression.
- **Datasets:** core five (yeast, scene, emotions, mediamill, bibtex) for E1–E5;
  E6 adds enron, delicious, birds, image for generalization.

## The line (each step's pre-registered decision rule)

- **E0 — setup.** Define the framework, datasets, metrics; confirm parameter parity. No
  decision; it grounds everything.
- **E1 — premise.** `spline` vs `plain` under identical NT-Xent, spec tier, 5 datasets.
  *Decision rule:* if `spline ≥ plain` on ≥3/5 datasets, the structure matters → continue;
  else stop and reconsider. Record where the gap concentrates.
- **E2 — localization.** Add the `basis` arm. *Decision rule:* per dataset, compute the
  share of the spline–plain gap explained by the fixed expansion. Classify each dataset
  *interface-driven* (basis recovers most of the gap) or *depth-driven* (it does not).
  This decides where later interventions should act.
- **E3 — geometry.** From E1/E2 runs, compare alignment / uniformity / effective rank.
  *Decision rule:* identify which geometric quantity tracks the probe advantage; that
  names the mechanism the exploitation step should target.
- **E4 — exploitation.** Add the curvature penalty to the spline arm over a strength grid,
  with the conventional smoothness control (extra weight decay) applied symmetrically to
  `plain`. *Decision rules:* (a) does curvature help the spline arm at the same encoder?
  (b) does the conventional control match the gain on its own encoder (is the benefit
  architecture-specific)? (c) does the best spline *system* beat the best plain *system*
  at parity? Report all three; do not collapse them.
- **E5 — corruption operator.** Vary the masking channel {input, contribution, resample}
  on the spline arm and on `plain` where defined; add the corruption-only (SCARF) recipe
  for `spline` and `plain`. *Decision rule:* is the encoder's sensitivity to the corruption
  channel itself different between architectures? Does the advantage survive a different,
  standard augmentation recipe?
- **E6 — generalization.** Repeat E1/E2 classification on new datasets spanning label count
  and feature type. *Decision rule:* what property predicts when the advantage appears?
- **Conclusion.** Assemble the decisions into one claim, separating confirmed / weak /
  failed / unproven. Promote the decisive steps (chosen by the line) to full tier.

## Reporting rules

- Each `Ek.md` is **standalone**: it states only what *this* line measured, with no
  reference to outside projects or prior numbers.
- Numbers come straight from `study/Ek_*/results/*.csv`; none are hand-entered.
- A separate `study/VALIDATION.md` (explicitly *not* part of the narrative) records whether
  each fresh result matches independent earlier runs — a faithfulness check only.
- Failed or null decisions are reported with the same prominence as positive ones.
