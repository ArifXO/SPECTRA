"""S1 — RETROSPECTIVE lambda-selection-rule study on existing G2/H2 data.

EXPLORATORY by construction: test numbers below were already consulted by the G2
verdict, so nothing here can amend G2a. The output is a RULE to pre-register
prospectively on the NEW datasets (see PLAYBOOK_followup.md).

Rules compared on the KAN curvature grid {0,1,3,10,30,100} (cells <=1 from SCONE
sweep_h2, >=3 from runs/g2_range/g2.csv), 5 seeds, 100 ep:
  A  registered: argmax of mean validation AUROC (the rule that failed G2a)
  B  1-SE: smallest lambda whose mean val >= best mean val - SE(best), SE over seeds
  C  per-seed: each seed picks its own argmax-val lambda; test read at that choice
  D  median-val argmax (robust to a single bad seed)

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p5/selection_study.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2] / "results"
SCONE = Path(__file__).resolve().parents[2] / "results" / "scone_repo"
OUT = HERE / "runs" / "s1_selection"
DATASETS = ["yeast", "scene", "emotions", "mediamill", "bibtex"]
SEEDS = [42, 1337, 2024, 7, 9001]
LAMBDAS = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0]


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def cells(rows_h2, rows_g2, ds, key):
    out = {}
    for lam in LAMBDAS:
        rows = rows_h2 if lam <= 1 else rows_g2
        v = {int(r["seed"]): float(r[key]) for r in rows
             if r["dataset"] == ds and abs(float(r["lambda_c"]) - lam) < 1e-12}
        out[lam] = np.array([v[s] for s in SEEDS])
    return out


def main() -> None:
    h2 = read(SCONE / "runs/results/sweep_h2/h2.csv")
    g2 = [r for r in read(HERE / "runs/g2_range/g2.csv") if r["arm"] == "kan"]
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# S1 — retrospective lambda-selection study (EXPLORATORY; G2a verdict unchanged)",
        "",
        "Test margin = test@chosen - test@0, mean over 5 seeds. Chosen lambda in [].",
        "",
        "| dataset | A registered | B 1-SE | C per-seed | D median-val |",
        "|---|---|---|---|---|",
    ]
    rows_csv = []
    agg = {r: [] for r in "ABCD"}
    for ds in DATASETS:
        val = cells(h2, g2, ds, "val_macro_auroc")
        test = cells(h2, g2, ds, "test_macro_auroc")
        t0 = test[0.0]

        # A: argmax mean val
        lamA = max(LAMBDAS, key=lambda l: val[l].mean())
        mA = (test[lamA] - t0).mean()
        # B: 1-SE
        best = max(LAMBDAS, key=lambda l: val[l].mean())
        se = val[best].std(ddof=1) / np.sqrt(len(SEEDS))
        eligible = [l for l in LAMBDAS if val[l].mean() >= val[best].mean() - se]
        lamB = min(eligible)
        mB = (test[lamB] - t0).mean()
        # C: per-seed argmax
        per_seed = []
        lamsC = []
        for i, s in enumerate(SEEDS):
            lam_s = max(LAMBDAS, key=lambda l: val[l][i])
            lamsC.append(lam_s)
            per_seed.append(test[lam_s][i] - t0[i])
        mC = float(np.mean(per_seed))
        # D: argmax median val
        lamD = max(LAMBDAS, key=lambda l: float(np.median(val[l])))
        mD = (test[lamD] - t0).mean()

        for r, m in zip("ABCD", (mA, mB, mC, mD)):
            agg[r].append(m)
        lines.append(
            f"| {ds} | {mA:+.4f} [{lamA:g}] | {mB:+.4f} [{lamB:g}] "
            f"| {mC:+.4f} [{','.join(f'{l:g}' for l in lamsC)}] | {mD:+.4f} [{lamD:g}] |"
        )
        rows_csv.append({"dataset": ds, "A": mA, "lamA": lamA, "B": mB, "lamB": lamB,
                         "C": mC, "D": mD, "lamD": lamD})

    lines += [
        "",
        "| rule | mean margin | datasets harmed (margin < -0.0005) |",
        "|---|---|---|",
    ]
    for r in "ABCD":
        harmed = sum(1 for m in agg[r] if m < -5e-4)
        lines.append(f"| {r} | {np.mean(agg[r]):+.5f} | {harmed}/5 |")
    lines += [
        "",
        "Reading: the rule to pre-register prospectively is the one with no harmed",
        "datasets and the best mean margin. (Retrospective on these 5 datasets only.)",
    ]
    text = "\n".join(lines) + "\n"
    (OUT / "s1_verdict.md").write_text(text, encoding="utf-8")
    with open(OUT / "s1.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)
    print(text)


if __name__ == "__main__":
    main()
