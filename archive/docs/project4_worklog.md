# CLAUDE.md — Project 4: finding the defensible KAN×Contrastive thesis direction

**Greeting rule: begin every session with "Anindo".**

This folder is the working directory for deriving, testing, and implementing the *fourth*
project in the KAN + contrastive learning thesis line. The three prior projects live in
sibling folders and are the evidence base:

- `A:\UNI\CSE400\KPCL` — knot-pattern code as FN-cancellation signal. CHARACTERIZATION result.
- `A:\UNI\CSE400\SPLICE` — KAN warp augmenter for high-card tabular. NEGATIVE result.
- `A:\UNI\CSE400\SCONE` — spline curvature + per-feature Barlow loss. SMALL POSITIVE (H2), moat FAIL (H3).

House rules are inherited from `SCONE/CLAUDE.md` (R1–R10, pitfalls, smoke/spec/full tiers,
seeds [42,1337,2024,7,9001], GPU-required, pre-registered gates, verdicts as utf-8 files,
result_report.md as living record). Read that file before any implementation work.

## What was inspected (2026-06-12)

- All three `result_report.md` files in full; `SCONE_Explainer.md` in full; `SCONE/CLAUDE.md`;
  `SCONE/TODO.md` (all 10 stages complete as of 2026-06-12); SCONE `src/` tree and
  `runs/results`/`runs/checkpoints` layout (R8 artifacts incl. `model.pt` per run — reusable
  for training-free diagnostics).
- Literature spot-checks (2026-06-12): Khan-GCL (arXiv:2505.15103) — KAN coefficient statistics
  (HOSVD reconstruction error, coefficient variance) rank *representation dimensions*; hard
  negatives are Gaussian perturbations of z in those dimensions; graphs only. Contrastive-KAN
  (arXiv:2507.10808) — encoder swap for intrusion detection. SimGRACE / MA-GCL — generic
  weight-perturbation / architecture-perturbation views (graph). SCARF (ICLR'22) — random
  feature corruption for tabular CL. E-SSL line (Dangovski et al.; "Understanding the Role of
  Equivariance in SSL", 2024) — invariance to augmentations suppresses features; predicting the
  augmentation (equivariance) recovers them. VIME (NeurIPS'20) — mask-and-reconstruct raw
  values for tabular SSL.

## What the three projects established (the constraint set for any new idea)

| # | Constraint | Source verdict |
|---|---|---|
| C1 | Loss claims only at the SAME encoder; vs-MLP headlines conflate encoder and loss | KPCL H2 decomposition |
| C2 | Never REPLACE a validated component; additions need a 0-in-grid knob (bounded downside) | SPLICE H1 |
| C3 | A weak (≈0.64 AUC) activation-derived signal adds ~0 downstream no matter how injected (cancel/attract/distill) | KPCL 9b/9c/9.5/9.6, A1 |
| C4 | Any scalar/global regularization gain gets matched by a generic surrogate (extra WD); structural moats must be terms an MLP cannot even define at parity | SCONE H3 |
| C5 | Fixed-grid knot structure ≈ generic quantile binning; controls (shuffled, rawbin) dismantle "specificity" claims unless the mechanism uses LEARNED spline shape | KPCL A1 kd_rawbin |
| C6 | Same-encoder loss-term effect sizes are small (+0.002..+0.01 AUROC). The big levers (≥2pp) are encoder architecture and augmentation family/strength | all three |
| C7 | The KAN advantage is real, 3× replicated, concentrated on high-label-count/high-D sets (mediamill +2.2, bibtex +5.2pp vs MLP+LN) | KPCL/SCONE H0 |
| C8 | Real headroom exists: oracle neighbor signal +1.35pp; oracle structured input features +2.48pp (mediamill) | KPCL 9.6, H5 |

## Ideas considered (see research_notes.md for full reasoning)

- **C-A "Sensitivity-calibrated augmentation"** (PRIMARY CANDIDATE): keep the validated
  corruption family; modulate per-feature, per-VALUE noise so perturbations are equalized in
  the encoder's layer-0 contribution space, using the closed-form local slope of the learned
  edge functions. Moat: a linear first layer's sensitivity is value-INdependent by definition;
  the MLP surrogate (constant per-feature rescaling / Jacobian estimates) is the honest control.
  Uses LEARNED spline shape (passes C5), augmentation lever (passes C6), additive blend with
  0-in-grid (passes C2).
- **C-B "Contribution-targeted prediction"**: redirect masking from invariance pressure to
  prediction pressure — predict the clean layer-0 contribution z^(p) of masked features from
  the masked view (E-SSL/VIME-flavored, but the target is the encoder's own learned per-feature
  contribution, which an MLP cannot define). Structural moat like L_feat.
- **C-C "Localize the KAN advantage"** (DIAGNOSTIC, runs regardless): is the 3×-replicated KAN
  edge attributable to the layer-0 feature-wise univariate transform alone? Arm: per-feature
  spline transform + MLP mixing, param-matched. Sharpens every layer-0 mechanism and guards the
  thesis against the "it's just a feature-wise embedding" reviewer attack.
- Rejected: importance-weighted masking from edge energy (constant per-feature → generic
  surrogate, fails C4); knot-interval-preserving corruption on the FIXED grid (fails C5 —
  rawbin precedent); more loss terms (fails C6 — small lever); hard negatives à la Khan-GCL
  (novelty taken; tabular transfer derivative).

## Experiments run in this project

See `result_report.md` (the living record; diagnostics D-A..D-E complete 2026-06-12).
Summary: C-A demoted (D-A), layer-0 decoupling refuted (D-D), two-mechanism dissection
established (D-C: interface explains bibtex ~97%, depth explains mediamill), the 2-3x
alignment signature found (D-B), curvature range strongly supported / allocation refuted /
mechanism = uniformity-rebalancing (D-E).

## The chosen direction (frozen 2026-06-12): project "STRATA" — see PLAYBOOK.md

Two-part thesis:
1. **Dissection (mechanism):** the KAN contrastive advantage = (a) a parameter-free spline
   basis feature interface (sparse/high-D data; BE-MLP captures it; novel in the SSL
   setting — Gorishniy et al. 2022 is supervised-only) + (b) an emergent deep-composition
   effect with a distinctive alignment-heavy operating point.
2. **Exploitation (method):** range-extended curvature regularization (SCONE H2's grid
   truncated a monotone effect — D-E shows gains through lambda=30), with the symmetric
   extended-WD control and the ABSOLUTE-system claim registered as primary (the
   three-project lesson: marginal-gain moats fail; absolute system superiority survived
   every control). Mechanism evidence: curvature gain mediates through uniformity.

## Current state / how to resume

- `p4/` package implemented, 8/8 tests green
  (`cd SCONE && .venv/Scripts/python.exe -m pytest "../New folder/tests" -q`).
- **A detached GPU job is running** (launched 2026-06-12, survives session end):
  G1 dissection sweep (~2h) then G2 range sweep (~13h), via `p4/run_g1_then_g2.py`.
  Progress: `runs/g1_g2.log` / `runs/g1_g2.err`; CSVs checkpoint after every run at
  `runs/g1_dissect/g1.csv` and `runs/g2_range/g2.csv`.
- G1+G2 sweeps COMPLETE and analyzed (2026-06-13): verdicts at
  `runs/g1_dissect/g1_verdict.md` and `runs/g2_range/g2_verdict.md`; tables in
  result_report.md. G1: two-mechanism dissection confirmed at full tier (bibtex interface
  share 0.74, scene BE-MLP best arm outright, mediamill pure depth 0.00). G2: G2a FAIL
  (selection misfires on tiny sets — recorded honestly) but mediamill same-encoder gain
  DOUBLED to +1.89pp at interior lambda*=30; G2b ABSOLUTE SYSTEM PASS 5/5 all p<0.05;
  G2c interaction negative (the recurring H3 shape).
- FOLLOW-UP STUDY complete (2026-06-13, `STRATA_followup_report.md` +
  `PLAYBOOK_followup.md` + `p5/` + `runs/{s1_selection,s2_data,s3_arms,f2_lambda,f3_anneal}`):
  (1) G2a diagnosis confirmed as a selection problem — the 1-SE rule fixes it
  retrospectively (0/5 harmed, mediamill +1.89pp kept) and prospectively (0/3 harmed on
  new data); (2) new datasets verified: birds/image/enron/delicious (CAL500 unavailable);
  (3) the KAN advantage replicates on enron (+3.9pp, majority-deep) and delicious
  (+7.3pp, interface-majority) and tracks LABEL CARDINALITY, not feature continuity
  (continuous low-L sets show nothing); (4) annealing REFUTED (constant lambda wins);
  (5) curvature headroom is dataset-specific even among deep-type sets (enron has none).
  Full-tier queue: G2-prime (1-SE, fresh registration), enron+delicious full sweeps,
  enron anomaly dissection.
- Next: thesis writing. Spine: (1) dissection chapter (G1 + D-B/D-C/D-D diagnostics);
  (2) method chapter: range-extended curvature where depth rules (mediamill +1.9pp) and
  the parameter-free spline interface as a drop-in for ANY tabular SSL encoder (scene/
  bibtex); (3) the absolute-system claim (G2b) as the registered KAN-wins statement;
  (4) honest limits: G2a selection optimism on small datasets, G2c marginal interaction
  unproven (consistent across SCONE H3 and G2). Optional follow-ups: 1-SE selection rule
  (pre-register fresh), BE-KAN hybrid, transfer of the interface to SCARF-style pipelines.
