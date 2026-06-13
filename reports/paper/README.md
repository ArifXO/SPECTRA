# Report — "Where the KAN Advantage in Tabular Contrastive Learning Lives"

LaTeX sources for the CSE400 project report covering the four-project line
(KPCL, SPLICE, SCONE, Project 4/STRATA).

## Contents

- `main.tex` — the report (single file; TikZ diagrams inline).
- `references.bib` — bibliography. Entries marked `TODO: verify` need author-list
  confirmation before submission (search the arXiv id given in each entry).
- `figures/` — PDFs generated **from the raw run CSVs** by `make_report_figures.py`
  (no hand-entered numbers).
- `make_report_figures.py` — regenerates the figures. Run with the SCONE venv:
  `cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/report/make_report_figures.py"`

## Compile

Requires a LaTeX distribution with `natbib`, `booktabs`, `tikz` (MiKTeX/TeX Live both fine):

```
cd "A:/UNI/CSE400/New folder/report"
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

Output: `main.pdf`.

## Data provenance

Every table in the report maps to a CSV/verdict file:

| report table | source |
|---|---|
| KPCL/SPLICE/SCONE gate tables | `../../{KPCL,SPLICE,SCONE}/result_report.md` (and the runs/results CSVs behind them) |
| D-A/D-B/D-D/D-E diagnostics | `../diagnostics/{d_a,d_b,d_d,d_e}_out/*.csv` |
| G1 dissection | `../runs/g1_dissect/{g1.csv,g1_verdict.md}` |
| G2 range + controls | `../runs/g2_range/{g2.csv,g2_verdict.md}` joined with SCONE `sweep_h2/h2.csv`, `sweep_h3/h3.csv` |
