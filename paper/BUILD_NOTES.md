# BUILD_NOTES.md — paper build record (revision 2)

This revision restructured and corrected the report per a detailed review. It is an edit of
the existing report, not a rewrite.

## Sections changed in this revision

- **Structure reorganised** so each concept is taught immediately before the experiment that
  needs it: §4 framework; §5.3 Architecture Primer → §5.4 E2; §5.5 Geometry Primer → §5.6 E3;
  §5.7 Curvature Primer → §5.8 E4; §5.9 Corruption-Operator Primer → §5.10 E5. The earlier
  standalone "Spline encoder" and "Curvature" sections were folded into these primers.
- **§4 framework**: added the projection head to the pipeline diagram (Fig. 1) and a second
  diagram (Fig. 2) distinguishing contrastive training (encoder + head, loss on `z`) from
  evaluation (drop head, freeze encoder, probe on `h`).
- **§5.3 Architecture Primer**: deep plain/basis/spline explanation, side-by-side diagram
  (Fig. 5), B-spline diagram (Fig. 4); basis arm described with the safer wording ("isolates
  the fixed input spline-basis interface contribution while removing learnable spline depth").
- **§5.6 E3**: replaced the partial table with **full geometry for all three arms**, split
  into three booktabs sub-tables (alignment ↓, uniformity ↓, effective rank ↑); added honest
  discussion that the spline is more aligned but **less uniform**, and rank complicates the
  story on bibtex.
- **§5.8 E4**: added **validation columns for both arms** (spline λ_C and plain δ); made the
  response figure x-axis **categorical** ("regularizer grid value") rather than log; explained
  λ_C vs δ as analogous sweeps but different penalties.
- **§5.10 E5**: clearer two-question framing + simplified validation-honesty note.
- Wording: "pre-registered" → "protocol-driven"/"pre-specified"; low-label claim softened
  ("small, unreliable, or near-zero … becomes large and consistent on high-label datasets");
  removed universal "KAN beats MLP" phrasing.
- p-values: all `p=0.000`/`0.0000` → `p<0.001`.
- Tables: booktabs throughout, arrows (↑/↓) in headers, best-per-row bolded, wide tables
  (datasets, promotion P2/P3) wrapped to line width; no overfull boxes > 20 pt remain.
- Typography: `fontenc`/`inputenc`/`lmodern`; Greek (`\lambda_C`, `\delta`) and arrows in math
  mode; proper LaTeX quotes; no soft-hyphen characters.

## Verifications against code / data

- **Projection head exists?** YES. `study/lib/core.py`: the NT-Xent loss is on
  `head(encoder(view))` = `z` (dim 64); the linear probe and all geometry metrics use
  `encoder(x)` = `h` (dim 128). The diagrams and text now reflect this.
- **Where geometry metrics were found:** `study/E1_premise/results/base.csv` records
  `alignment`, `uniformity`, `effective_rank` for every run (alignment is measured on the
  encoder representation `h` of two augmented views).
- **Full E3 metrics available?** YES — uniformity and effective rank exist for plain and
  basis too (not only spline), so the full 3×3 table is real, not invented.
- **Plain weight-decay validation values available?** YES —
  `study/E4_curvature/results/curv.csv` has `val_macro_auroc` for the plain δ sweep
  (δ=0/1/3/10 → 0.7741/0.7561/0.7548/0.7504); added to the E4 table.
- **Curvature implementation verified** (`src/losses/scone.py`, `src/models/omega.py`):
  Ω is explicitly built per layer (`Ω_cd = ∫ B_c'' B_d''`, de Boor 2nd derivative); the
  penalty uses **only the spline coefficients** (base/residual path excluded); it is the
  **mean over edges** (`total / n_edges`, `n_edges = Σ_layers O·I`) summed over encoder +
  head spline layers; λ_C is added to NT-Xent additively and selected on validation. Eqs.
  (2)–(3) in the report match this exactly — no TODO needed.

## Citation fixes

- **KAN** updated to the published venue: **ICLR 2025** (`liu2025kan`), verified via
  OpenReview/ICLR proceedings; arXiv id kept in the note.
- **SubTab** finalized as **NeurIPS 2021** (Ucar, Hajiramezanali, Edwards; arXiv 2110.04361),
  verified; TODO note removed.
- **Extreme Classification Repository** (`bhatia2016xmlrepo`) TODO note removed; cited as a
  repository `@misc` with URL.
- Uncited TODO entries (`zhang2023magcl`, `khangcl2025`, `equivariance2024`, `freeknots2025`)
  remain in `refs.bib` but are **not cited**, so they do not appear in the PDF bibliography.
- Verified-confident standard entries unchanged: SimCLR (ICML'20), CPC, Wang & Isola
  (ICML'20), SCARF (ICLR'22), VIME (NeurIPS'20), de Boor (1978), Wahba (1990), dataset origin
  papers.

## Compilation

MiKTeX, sequence `pdflatex → bibtex → pdflatex → pdflatex`. **SUCCESS — `main.pdf`, 17 pages.**
No undefined references or citations; BibTeX 0 warnings; 21 citations resolved; 0 overfull
hboxes > 20 pt. PDF visually inspected (projection-head diagram, h/z distinction, Greek
letters, arrows, colored arms all render correctly).

## Remaining TODOs / caveats (kept here, not in the PDF)

- Dataset-origin citations are the standard source papers; enron/delicious are attributed via
  the MULAN catalogue. Verify precise per-dataset attribution if a stricter standard is
  required for submission.
- The dense, continuous, high-label regime is covered only by mediamill; future work should
  add more such datasets (see §8). This is a data-coverage limitation, not a missing-file
  issue — all reported numbers are backed by the CSVs above.
