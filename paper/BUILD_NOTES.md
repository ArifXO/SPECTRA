# BUILD_NOTES.md — paper build record

## What was read (sources of truth)

Study documents (canonical narrative + numbers):
- `study/PLAYBOOK.md`, `study/CONCLUSION.md`, `study/VALIDATION.md`
- `study/E0_setup/E0.md` … `study/E6_generalization/E6.md`
- `study/E_promotion/PROMOTION.md`

Result CSVs (every table number traced to these; nothing hand-invented):
- `study/E1_premise/results/base.csv` (E1 premise + E2 basis + E3 geometry)
- `study/E4_curvature/results/curv.csv` (E4 curvature + WD control)
- `study/E5_corruption/results/corruption.csv` (E5 channels + SCARF)
- `study/E6_generalization/results/general.csv` (E6 new datasets)
- `study/E_promotion/results/promotion.csv` (full-tier P1/P2/P3)

Code (for the exact curvature formula, Eqs. 3–4):
- `src/losses/scone.py` (the curvature term: mean over edges of `Wᵀ Ω W`, spline
  coefficients only)
- `src/models/omega.py` (`Ω_cd = ∫ B_c''(t) B_d''(t) dt`, de Boor second derivative)

Existing bibliography reused/extended from `archive/reports/paper/references.bib`.

## Files produced

- `paper/main.tex` — the report (16 pages).
- `paper/refs.bib` — 31 entries (reused vetted entries + SubTab + XML repository).
- `paper/main.pdf` — compiled output.
- `paper/figures/`, `paper/tables/`, `paper/data/` — present (all figures/tables are
  generated inline via TikZ/PGFPlots, so these dirs are currently empty placeholders).

## Figures/diagrams generated (all TikZ/PGFPlots, no external image files needed)

1. two-view contrastive pipeline (Fig. 1)
2. frozen-encoder + linear-probe protocol (Fig. 2)
3. plain MLP edge vs KAN spline edge (Fig. 3)
4. B-spline basis bumps + learned curve (Fig. 4, PGFPlots)
5. plain vs basis vs spline architecture (Fig. 5)
6. curvature intuition: wiggly vs smoothed edge (Fig. 6, PGFPlots)
7. E0–E6 roadmap (Fig. 7)
8. mediamill curvature response curve (Fig. 8, PGFPlots — from `curv.csv`)
9. label-count vs spline–plain gap scatter (Fig. 9, PGFPlots — from `base.csv`/`general.csv`)

Tables (booktabs): datasets (T1), parity (T2), E1 (T3), E2 (T4), E3 (T5), E4 (T6),
E5 (T7), E6 (T8), promotion P1 (T9), promotion P2/P3 (T10).

## Compilation

Toolchain: MiKTeX (pdflatex + bibtex). Sequence:
`pdflatex → bibtex → pdflatex → pdflatex`.
**Result: SUCCESS — `main.pdf`, 16 pages.** No undefined references or citations;
BibTeX reported 0 warnings; 22 citations resolved.

## Missing information / TODOs

- No source-data gaps: every table/figure number is backed by a CSV or a study `.md`.
  No `\todo{}` markers remained necessary in the body.
- **Citations needing manual verification before publication** (flagged with `TODO` notes
  in `refs.bib`, not fabricated):
  - `ucar2021subtab` (SubTab) — verify exact venue/page metadata.
  - `bhatia2016xmlrepo` (Extreme Classification Repository) — verify author list/year for
    the specific datasets cited.
  - `zhang2023magcl`, `khangcl2025`, `equivariance2024`, `freeknots2025` — author lists
    carried over from the prior bib with TODO notes; **none of these are cited in the body**
    of this report, so they do not affect the references list (BibTeX includes only cited
    keys). They can be deleted or verified later.
- The dataset-source citations (yeast, scene, emotions, mediamill, bibtex) are the standard
  origin papers; enron/delicious are catalogued via MULAN — verify the precise origin paper
  if a stricter attribution is required.

## Honesty items surfaced in the report (not hidden)

- The contribution-masking trick is reported as **vanishing at full tier**, not as a method.
- Curvature is reported as **depth-specific**, inert on interface-driven bibtex.
- The **universal** "spline beats plain" claim is explicitly marked **failed** (low-label
  losses).
- Spec-tier vs full-tier evidence is distinguished throughout; the promotion analyser bug
  (SCARF/input contamination) and its fix are documented in §8.
