# PLAYBOOK.md — Project 4 "STRATA" (gates frozen 2026-06-12, post D-E)

Two-part thesis: (1) dissect WHERE the 3x-replicated KAN contrastive advantage lives;
(2) exploit the deep mechanism with depth-allocated, range-extended curvature.
House rules: SCONE/CLAUDE.md (R1-R10, smoke/spec/full, seeds [42,1337,2024,7,9001]).
This project reuses SCONE as a library; project code in p4/, tests in tests/.

## Evidence base (diagnostics, 2026-06-12 — result_report.md)
- D-B: KAN buys 2-3x augmentation alignment at worse uniformity, 5/5 datasets (free, from
  SCONE artifacts).
- D-C: interface (fixed spline expansion) explains ~97% of the gap on bibtex, ~14% on
  mediamill (3 seeds, 25 ep).
- D-D: layer-0 carries no learned corruption decoupling -> invariance forms in depth.
- D-E: RANGE supported strongly (monotone gain through lambda=30, +1.4pp spec-tier;
  H2's grid truncated the effect); ALLOCATION refuted (uniform >= partial scopes);
  MECHANISM inverted: curvature gain tracks UNIFORMITY improvement (alignment degrades) —
  curvature rebalances the KAN's alignment-heavy operating point toward uniformity.

## Gates (to be frozen with exact criteria before each full sweep)
- **G0 (sanity, binding):** p4 unit tests green (8/8 on 2026-06-12); kan arm at
  lambda_c=0 reproduces SCONE K0 spec-tier numbers within seed noise.
- **G1 (dissection, full):** BE-MLP x 5 datasets x 5 seeds x 100 ep (p4/sweep_dissect.py);
  K0/M0 re-cited per-seed from SCONE sweep_h2/sweep_h3. Claim: per-dataset interface share
  of the KAN-MLP gap with paired bootstrap CIs. Both outcomes are informative (mechanism
  gate; the thesis does not hinge on a direction).
- **G2 (range, full; FROZEN):** lambda_c grid {0, 1, 3, 10, 30, 100}, VAL-selected per
  dataset, uniform scope. Cells {0, 1} re-cited per-seed from SCONE sweep_h2 (identical
  protocol); only {3, 10, 30, 100} trained. SYMMETRIC control: MLP twin extra-WD grid
  extended identically to {0, 1e-4, 1e-3, 1e-2, 1e-1, 1, 3, 10, 30} (H3's delta*=1 was
  also at its grid top; cells <=1 re-cited from sweep_h3). Pre-registered claims:
  (a) PRIMARY (same-encoder): K+C-ext(lambda* val) > K0 on TEST, >=3/5 datasets, paired
      bootstrap p<0.05 on >=2 — expected to clear by more than H2 did;
  (b) ABSOLUTE SYSTEM: best KAN system (lambda* val) > best MLP system (delta* val) at
      parameter parity on TEST, >=3/5 — the claim that survived every control in three
      projects, now registered as a primary rather than a difference-in-differences;
  (c) marginal interaction (K gain vs M gain) reported with CIs but NOT a pass/fail gate
      (the H3 lesson: it conflates "KAN-specific" with "baseline was under-tuned").
- **G3 (allocation): DROPPED** — refuted at spec tier by D-E (uniform >= partial scopes
  at matched strength). Recorded; not carried to full tier.
- **G4 (mechanism):** across all G2 arms/datasets, curvature-induced probe gain is
  predicted to mediate through UNIFORMITY improvement (not alignment — D-E inverted the
  draft hypothesis and the pre-registration records the inversion). Mechanism evidence,
  never a gate to pass.

## Compute notes
RTX 3060. Full-tier per-run wall-clock (from SCONE artifacts): mediamill ~17 min,
bibtex ~4 min, yeast/scene/emotions <1 min. G1 ~ 2h. G2/G3 mediamill-dominated;
budget before launching.

## Honesty ledger
- D-C/D-E spec numbers are de-risking only, never cited as gate evidence.
- BE-MLP novelty boundary: Gorishniy et al. 2022 established numerical embeddings for
  SUPERVISED tabular learning; the SSL/contrastive setting + the KAN reduction + the
  two-mechanism split are the new claims. Cite them prominently.
- SCONE H2/H3 verdicts stand as recorded; nothing here retracts them.
