# CLAUDE.md — SPECTRA agent & project guide

**Greeting rule: begin every session with "Anindo".**

SPECTRA = **Sp**line-**E**dge **C**on**T**rastive **R**epresentation **A**nalysis. The
consolidated final repository for the KAN × contrastive-learning thesis. This file tells an
agent how the project is organized, how to run things, and the scientific rules that are
non-negotiable (they were paid for with negative results across four projects).

## The one-paragraph thesis

A parameter-matched KAN encoder beats an MLP under identical NT-Xent contrastive learning
on multi-label tabular data (replicated across 7 datasets, concentrated where label count
is high). The contribution is locating *why* and turning it into a defensible claim:
(1) **depth-composed spline edges construct augmentation invariance without the
information loss** the same depth inflicts on an MLP (stage-wise dissection); (2) the
**corruption operator is a ~9× more sensitive design surface** for spline encoders than for
linear ones; (3) the closed-form **B-spline curvature functional** is the one reliable
control knob (+1.9 macro-AUROC pts at an interior optimum). Bounded by pre-registered
negatives: no marginal-interaction moat, no off-curve view family, no stacking.

## Repo map (where to look)

- `src/` — core library; never edit casually, it is shared by every experiment.
  - `models/kan_layer.py` cubic B-spline edge; `models/omega.py` curvature Gram;
    `models/contributions.py` the layer-0 additive decomposition (the structural moat);
    `models/encoder.py` KAN/MLP twins; `losses/scone.py` curvature + per-feature terms.
- `experiments/` — the novel work, four areas (dissection / followup / moat_spec /
  moat_full) + diagnostics. Import as `experiments.<area>.<module>` after `pip install -e .`.
- `configs/` — Hydra tree for the SCONE gate runs (`python -m src.train experiment=...`).
- `results/` — curated CSV + verdict files (text only; checkpoints are git-ignored).
- `reports/` — the two summary reports + MOAT/FOLLOWUP reports + LaTeX paper.
- `docs/` — playbooks, research notes, the moat-hunt ledger, and `provenance/` (the three
  prior repos' result reports — cite these for "where each result came from").

## Environment

- Single local `.venv` (Python 3.10, torch 2.5.1+cu121). `pip install -e .` makes both
  `src` and `experiments` importable from any directory — there are **no** `sys.path`
  hacks anywhere (they were removed during consolidation).
- All gate/spec runs require CUDA and **raise** on CPU (R9). Unit tests + 1-epoch smoke run
  on CPU too.

## Common commands

```bash
.venv/Scripts/python.exe -m pytest tests -q                 # 56 unit tests
.venv/Scripts/python.exe -m src.train experiment=spec_h0    # SCONE premise gate
.venv/Scripts/python.exe experiments/dissection/sweep_dissect.py     # G1
.venv/Scripts/python.exe experiments/moat_spec/spec_m11_dropmask.py  # moat spec
.venv/Scripts/python.exe experiments/moat_full/analyze_full_confirm.py  # regenerate verdict from CSVs
```

## Experiment logic (the gate discipline — inherited, binding)

- **Tiers:** smoke (≤1 ep, sanity, never evidence) → spec (25 ep, 2–3 seeds, de-risking) →
  full (100 ep, seeds [42,1337,2024,7,9001], the ONLY gate evidence). Spec numbers are
  advisory; where spec and full disagree, full governs (e.g. M11: spec said +1pp, full
  said ~0 — full wins, and the report says so).
- **Pre-registration:** predictions are written and committed *before* the run. Failed
  predictions (P4, P5, P6, P8a) are reported with equal prominence to the hits.
- **Parameter parity (R1):** every KAN result pairs with an MLP twin within ±15 %
  (typically <0.2 %). A KAN win is never a capacity win.
- **Same-encoder rule (R1/C1):** loss/augmentation claims are judged at the *same* encoder;
  vs-MLP headlines that conflate encoder and loss are not evidence.
- **Selection (R5):** any tuned knob (λ) is selected on the **validation** probe; test is
  consulted once. On small datasets validation selection is unreliable — documented, not
  hidden (the G2a failure and the n_val≥~2000 guard).
- **Bounded downside (C2):** new terms/channels have a zero-recovering setting (λ=0) in the
  grid, so the worst case is the baseline, never a regression.

## Coding conventions

- Modules ≤ ~200 lines; surgical changes; match existing style.
- Losses return `dict[str, Tensor]` with named components; `λ=0` recovers the baseline to
  1e-7 incl. gradients (unit-tested).
- No silent fallbacks (R9): NaN / CPU-when-GPU-required / curvature-on-an-MLP all raise.
- Results are read straight from CSVs; **no number is hand-entered** in any report or
  figure (figures regenerate via `reports/paper/make_report_figures.py`).

## What NOT to revisit (dead ends, with reasons)

- Scalar parameter penalties as a "moat" → matched by weight decay (SCONE H3, G2c — twice).
- Fixed-grid discrete structures (knot codes) → matched by generic quantile binning (KPCL).
- Weak activation-derived weighting signals → add ≈0 however injected (KPCL).
- Spline warp as the *augmentation family* → loses to plain corruption (SPLICE).
- Off-curve contribution mixup, depth-allocated curvature, annealing, direct uniformity
  loss → all refuted (see `docs/moat_hunt_ledger.md`, `reports/RESEARCH_DECISION_TRAIL.md`).

## Honesty rule

Separate confirmed / weak / failed / promising-unproven in every write-up. The marginal
"moat-by-interaction" is failed and stays failed; the claim that survives is system-level
and mechanism-level. Do not overclaim.
