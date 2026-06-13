"""Verdicts N1/N2/N3 for the full-tier new-dataset sweep (run AFTER sweep_full_new.py).

N1 classification at full tier; N2 prospective 1-SE curvature (confirmatory — these test
numbers have never been consulted); N3 the 9-dataset Spearman(gap, L) trend.

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p5/analyze_full_new.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from src.experiments.stats import paired_seed_bootstrap_p  # noqa: E402

HERE = Path(__file__).resolve().parents[2] / "results"
SCONE = Path(__file__).resolve().parents[2] / "results" / "scone_repo"
OUT = HERE / "runs" / "full_new"
SEEDS = [42, 1337, 2024, 7, 9001]
LAMBDAS = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0]
L_BY_DS = {"yeast": 14, "scene": 6, "emotions": 6, "mediamill": 101, "bibtex": 159,
           "enron": 53, "delicious": 983}


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def seeds_arr(rows, ds, key="test_macro_auroc", **flt):
    sel = {int(r["seed"]): float(r[key]) for r in rows if r["dataset"] == ds
           and all(abs(float(r[k]) - v) < 1e-12 if isinstance(v, float) else r[k] == v
                   for k, v in flt.items())}
    assert sorted(sel) == sorted(SEEDS), (ds, flt, sorted(sel))
    return np.array([sel[s] for s in SEEDS])


def main() -> None:
    rows = read(OUT / "full_new.csv")
    lines = ["# Full-tier new-dataset verdicts (N1/N2/N3)", ""]

    # N1 classification + N2 selection
    lines += ["## N1 — classification (5 seeds, 100 ep)", "",
              "| dataset | MLP | BE-MLP | KAN@0 | gap | share | p(KAN>MLP) | p(BE>MLP) |",
              "|---|---|---|---|---|---|---|---|"]
    gaps = {}
    for ds in ("enron", "delicious"):
        m = seeds_arr(rows, ds, arm="mlp")
        b = seeds_arr(rows, ds, arm="bemlp")
        k = seeds_arr(rows, ds, arm="kan", lambda_c=0.0)
        gap = k.mean() - m.mean()
        gaps[ds] = gap
        share = (b.mean() - m.mean()) / gap if abs(gap) > 1e-4 else float("nan")
        lines.append(f"| {ds} | {m.mean():.4f} | {b.mean():.4f} | {k.mean():.4f} "
                     f"| {gap:+.4f} | {share:+.2f} "
                     f"| {paired_seed_bootstrap_p(k - m):.4f} | {paired_seed_bootstrap_p(b - m):.4f} |")

    lines += ["", "## N2 — prospective 1-SE curvature (confirmatory)", "",
              "| dataset | lambda_1SE | test@sel | test@0 | margin | p |", "|---|---|---|---|---|---|"]
    for ds in ("enron", "delicious"):
        val = {l: seeds_arr(rows, ds, key="val_macro_auroc", arm="kan", lambda_c=l) for l in LAMBDAS}
        test = {l: seeds_arr(rows, ds, arm="kan", lambda_c=l) for l in LAMBDAS}
        best = max(LAMBDAS, key=lambda l: val[l].mean())
        se = val[best].std(ddof=1) / np.sqrt(len(SEEDS))
        lam = min(l for l in LAMBDAS if val[l].mean() >= val[best].mean() - se)
        mar = test[lam] - test[0.0]
        p = paired_seed_bootstrap_p(mar) if lam != 0.0 else 1.0
        lines.append(f"| {ds} | {lam:g} | {test[lam].mean():.4f} | {test[0.0].mean():.4f} "
                     f"| {mar.mean():+.4f} | {p:.4f} |")

    # N3: 9-dataset Spearman over full-tier gaps
    h2 = read(SCONE / "runs/results/sweep_h2/h2.csv")
    h3 = read(SCONE / "runs/results/sweep_h3/h3.csv")
    g1 = read(HERE / "runs/g1_dissect/g1.csv")  # not needed for gaps; old gaps from h2/h3
    old_gaps = {}
    for ds in ("yeast", "scene", "emotions", "mediamill", "bibtex"):
        k = seeds_arr([r for r in h2 if float(r["lambda_c"]) == 0.0], ds)
        m = seeds_arr([r for r in h3 if float(r["delta_wd"]) == 0.0], ds)
        old_gaps[ds] = k.mean() - m.mean()
    allg = {**old_gaps, **gaps}
    from scipy.stats import spearmanr

    names = sorted(allg)
    rho, pval = spearmanr([L_BY_DS[n] for n in names], [allg[n] for n in names])
    lines += ["", "## N3 — label-cardinality trend (7 full-tier datasets; birds/image are spec-only and excluded)", "",
              "| dataset | L | KAN-MLP gap |", "|---|---|---|"]
    for n in sorted(names, key=lambda n: L_BY_DS[n]):
        lines.append(f"| {n} | {L_BY_DS[n]} | {allg[n]:+.4f} |")
    lines += ["", f"Spearman rho = {rho:.3f}, p = {pval:.4f} (n={len(names)}; correlational evidence)."]

    text = "\n".join(lines) + "\n"
    (OUT / "full_new_verdict.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
