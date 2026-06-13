# SPECTRA — Spline-Edge ConTrastive Representation Analysis

**Thesis:** *Where does the Kolmogorov–Arnold Network (KAN) advantage in tabular
contrastive learning come from, and can it be turned into a mechanism a multilayer
perceptron (MLP) cannot provide?*

This repository is the consolidated, runnable final version of a four-project research
line (KPCL → SPLICE → SCONE → the dissection + moat hunt collected here). The headline
finding is **not** "replace the MLP with a KAN." It is that the KAN's learnable
edge-functions make **depth-composed augmentation invariance** and the **corruption
operator itself** structural design surfaces that no parameter-matched MLP system reaches —
with the closed-form B-spline **curvature** functional as the one reliable control knob.

See `reports/RESULTS_SUMMARY.md` for every result in one place and
`reports/RESEARCH_DECISION_TRAIL.md` for the step-by-step journey and the honest
confirmed/weak/failed separation.

---

## 1. What is here

```
SPECTRA/
├── src/                      core library (data, models, losses, metrics, runner)
│   ├── data_preprocess/      multi-label loaders, train-only scaling, stratified splits
│   ├── models/               KANLayer, KAN/MLP encoders+heads, omega (curvature Gram),
│   │                         contributions (layer-0 additive decomposition), SimCLR
│   ├── losses/               nt_xent, scone (curvature + per-feature terms)
│   ├── metrics/              linear probe (macro-AUROC/mAP), alignment/uniformity/eff-rank
│   └── experiments/          SCONE gate drivers (H0–H5) + stats (paired bootstrap)
├── experiments/              the novel contributions (import after `pip install -e .`)
│   ├── dissection/           BE-MLP interface arm; G1 (interface vs depth), G2 (curvature range)
│   ├── followup/             lambda-selection robustness, new free datasets, full-tier sweeps
│   ├── moat_spec/            moat hunt spec tier: M11 decomposition masking, M7 mixup, controls
│   ├── moat_full/            moat hunt full tier: 4-block confirmation + SCARF baselines
│   └── diagnostics/          D-A..D-E (training-free / spec diagnostics)
├── configs/                  Hydra config tree for the SCONE gate runs
├── tests/                    56 unit tests (Omega correctness, recovery identity, moat raises…)
├── results/                  curated CSVs + verdict files (NO heavy checkpoints)
│   ├── scone_repo/runs/results/   inherited SCONE gate CSVs (H0–H5)
│   └── runs/                      dissection/followup/moat CSVs + verdicts
├── reports/                  RESULTS_SUMMARY.md, RESEARCH_DECISION_TRAIL.md, MOAT_REPORT.md,
│                             FOLLOWUP_REPORT.md, paper/ (LaTeX)
├── docs/                     design playbooks, research notes, moat-hunt ledger, provenance/
├── figures/                  generated PDF figures
└── logs/                     raw stdout logs of the long sweeps
```

## 2. Setup

Requires **Python 3.10** and (for GPU reproduction) an NVIDIA GPU with CUDA 12.1. All
results were produced on an RTX 3060.

```bash
# from the repo root
python -m venv .venv
.venv/Scripts/activate            # Windows;  source .venv/bin/activate on Linux/mac
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .                  # makes `src` and `experiments` importable everywhere
```

A local `.venv/` is git-ignored. CPU-only torch works for the unit tests and tiny smoke
runs but the experiment drivers require CUDA (they raise on CPU by design — house rule R9,
no silent CPU fallback).

## 3. Verify the install (smoke + unit tests)

```bash
.venv/Scripts/python.exe -m pytest tests -q          # 56 tests, ~8 s
```

End-to-end smoke of the novel pipelines (≈30 s on GPU):

```bash
.venv/Scripts/python.exe -c "
import torch
from experiments.dissection.runner import run_one, load_data
data = load_data('yeast', torch.device('cuda'))
for arm in ['mlp','bemlp','kan']:
    r = run_one('yeast', 42, arm, 1, torch.device('cuda'), data=data)
    print(arm, round(r['test_macro_auroc'],4), 'params', r['params'])
"
```

Expected: three arms within ±0.04 % parameters of each other, macro-AUROC ≈ 0.66–0.69 at
one epoch on yeast (full results in `reports/RESULTS_SUMMARY.md`).

## 4. Reproducing the key experiments

Datasets download automatically on first use (LIBSVM multi-label mirror + OpenML) and cache
under `data/`. Small datasets used here already ship cached. Tiers: **smoke** (≤1 epoch,
sanity only) → **spec** (25 epochs, 2–3 seeds, de-risking) → **full** (100 epochs, 5 seeds,
the only gate evidence).

| goal | command (run from repo root) | tier |
|---|---|---|
| SCONE premise gate H0 (KAN ≥ MLP) | `python -m src.train experiment=spec_h0` | spec (decisive) |
| dissection G1 (interface vs depth) | `python experiments/dissection/sweep_dissect.py` | full |
| curvature range G2 + WD control | `python experiments/dissection/sweep_g2_range.py` | full |
| moat hunt spec (M11 dropmask) | `python experiments/moat_spec/spec_m11_dropmask.py` | spec |
| moat full-tier confirmation | `python experiments/moat_full/full_confirm.py` | full (~20 h) |
| new-dataset mechanism classification | `python experiments/followup/spec_arms.py` | spec |

Analysis/verdict scripts (`experiments/*/analyze_*.py`) read the CSVs already in `results/`
and regenerate the verdict markdown without retraining. Full sweeps write to
`results/runs/<area>/`.

> Note: the experiment drivers locate data and results by walking up to the repo root, so
> they work from any working directory once `pip install -e .` has been run.

## 5. Where the results and the story live

- `reports/RESULTS_SUMMARY.md` — every meaningful result (experiment, architecture,
  dataset, metric, pass/fail, interpretation, thesis impact) including the new smoke tests.
- `reports/RESEARCH_DECISION_TRAIL.md` — the journey: what was tried, what failed, what was
  learned, why the final direction was chosen, limitations, and future work.
- `reports/MOAT_REPORT.md` — the final moat verdict with 8 result tables.
- `reports/FOLLOWUP_REPORT.md` — generalization to new datasets + λ-selection study.
- `reports/paper/main.tex` — the LaTeX write-up (compile with `pdflatex` + `bibtex`).
- `docs/provenance/` — the three prior projects' living result reports (KPCL, SPLICE, SCONE).

## 6. Honest status (read before citing)

The repository deliberately separates **confirmed** findings (multi-seed, full-tier,
parameter-matched, significant), **weak** evidence (spec-tier or single-dataset),
**failed** hypotheses, and **promising-but-unproven** directions. See the "claim ledger" in
`reports/RESULTS_SUMMARY.md`. In particular: the *marginal-interaction* moat (KAN's gain
from its native regularizer exceeding the MLP's gain from weight decay) is **failed and
stays failed**; the defensible claims are *system-level* and *mechanism-level*.
