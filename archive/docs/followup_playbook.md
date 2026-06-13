# PLAYBOOK_followup.md — STRATA follow-up (frozen 2026-06-13, BEFORE any curvature run on new data)

Goal: test whether the deep-composition curvature mechanism (mediamill, G2) generalizes
to new free datasets, and whether a robust lambda-selection rule fixes the G2a failure
mode prospectively. The original G2 verdict is NOT amended; this is a new study.

## Evidence base
- S1 (retrospective, exploratory — runs/s1_selection/): on the OLD datasets the 1-SE rule
  selects lambda with 0/5 harmed datasets (registered rule: 2/5) while keeping the full
  mediamill gain (lambda*=30, +0.0189). Per-seed and median-val rules do not fix it.
- S2 (runs/s2_data/): loadable new datasets = birds (645 rows, D=260 continuous, L=19),
  image (2000, D=135 continuous, L=5), enron (1702, D=1001 binary, L=53), delicious
  (16105, D=500 binary, L=983). CAL500 is NOT freely available (no OpenML upload; Mulan
  server unverified) — recorded as unavailable.

## Frozen protocol
All at spec tier (25 epochs, seeds [42,1337,2024], house constants). Spec-tier verdicts
are ADVISORY for full-tier planning, never headline evidence (house rule).

- **F1 (mechanism classification, descriptive):** arms mlp / bemlp / kan per new dataset
  (S3). Classes: interface (BE~KAN>MLP), deep (KAN>BE~MLP), none (KAN~MLP). No pass/fail.
- **F2 (prospective 1-SE curvature):** on every new dataset where KAN >= MLP in S3, run
  the KAN lambda grid {0,1,3,10,30,100} (uniform scope), 3 seeds. Selection: **1-SE rule
  pre-registered here** — among lambdas whose mean val AUROC >= (best mean val − SE(best,
  over seeds)), choose the SMALLEST. Report test at the selected lambda vs lambda=0.
  Advisory criteria: (a) no dataset harmed by more than 0.0005 test AUROC;
  (b) on deep-classified datasets, margin > 0.
- **F3 (annealing, mediamill, 2 seeds [42,1337]):** constant lambda=30 (the G2 winner)
  vs warmup (linear 0->30 over the first half of training) vs cosine decay (30->0)
  vs constant lambda=10 (strength-matched-average control for decay). Question: does any
  schedule beat constant-30 val/test at spec budget? Advisory.
- **F4 (only if justified):** a direct uniformity-targeting loss is considered ONLY if
  F2 shows the curvature->uniformity pathway generalizes but saturates (i.e., gains
  plateau while uniformity is still far from the MLP's level). Otherwise out of scope.

## Compute notes
S3 ~35 min; F2 ~ (4 datasets x 6 lambdas - reuse lambda=0 from S3 kan rows) x 3 seeds,
delicious-dominated (~2 min/run) => ~1.5-2 h; F3 = 8 runs x ~3.5 min => ~30 min.

## Honesty ledger
- S1 is retrospective; its test numbers were already consulted in G2 — that is why the
  1-SE rule is pre-registered HERE and evaluated only prospectively (F2).
- Spec-tier margins are noisy (3 seeds, 25 ep); full-tier confirmation listed as next.
