"""G2-prime — the corrected selection analysis of the FULL-TIER old-suite data.

Applies the 1-SE rule (registered in PLAYBOOK_followup.md after the prospective F2
validation) to the existing full-tier G2/H2 KAN grid and reports the same claims as G2a.

HONESTY FRAME (binding): on the OLD suite this is a corrected RE-ANALYSIS, not a fresh
confirmatory gate — the 1-SE rule was chosen partly by looking at these very test
numbers (S1). Its confirmatory weight comes from (a) the prospective F2 result on unseen
data and (b) the full-tier new-dataset sweep (sweep_full_new.py). Both caveats are
printed into the verdict.

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p5/analyze_g2prime.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from src.experiments.stats import paired_seed_bootstrap_p  # noqa: E402

HERE = Path(__file__).resolve().parents[2] / "results"
SCONE = Path(__file__).resolve().parents[2] / "results" / "scone_repo"
OUT = HERE / "runs" / "g2prime"
DATASETS = ["yeast", "scene", "emotions", "mediamill", "bibtex"]
SEEDS = [42, 1337, 2024, 7, 9001]
LAMBDAS = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0]


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def cells(h2, g2, ds, key):
    out = {}
    for lam in LAMBDAS:
        rows = h2 if lam <= 1 else g2
        v = {int(r["seed"]): float(r[key]) for r in rows
             if r["dataset"] == ds and abs(float(r["lambda_c"]) - lam) < 1e-12}
        out[lam] = np.array([v[s] for s in SEEDS])
    return out


def main() -> None:
    h2 = read(SCONE / "runs/results/sweep_h2/h2.csv")
    g2 = [r for r in read(HERE / "runs/g2_range/g2.csv") if r["arm"] == "kan"]
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# G2-prime — 1-SE selection re-analysis of the full-tier old suite",
        "",
        "CAVEAT (binding): re-analysis, not a fresh gate — the 1-SE rule was identified",
        "retrospectively on this suite (S1). Confirmatory weight comes from prospective",
        "F2 (0/3 harmed on unseen data) and the full-tier new-dataset sweep.",
        "",
        "| dataset | lambda_1SE | test@sel | test@0 | margin | p |",
        "|---|---|---|---|---|---|",
    ]
    wins = sig = harmed = 0
    for ds in DATASETS:
        val = cells(h2, g2, ds, "val_macro_auroc")
        test = cells(h2, g2, ds, "test_macro_auroc")
        best = max(LAMBDAS, key=lambda l: val[l].mean())
        se = val[best].std(ddof=1) / np.sqrt(len(SEEDS))
        lam = min(l for l in LAMBDAS if val[l].mean() >= val[best].mean() - se)
        m = test[lam] - test[0.0]
        p = paired_seed_bootstrap_p(m) if lam != 0.0 else 1.0
        wins += m.mean() > 0
        sig += (m.mean() > 0) and (p < 0.05)
        harmed += m.mean() < -5e-4
        lines.append(f"| {ds} | {lam:g} | {test[lam].mean():.4f} | {test[0.0].mean():.4f} "
                     f"| {m.mean():+.4f} | {p:.4f} |")
    lines += [
        "",
        f"Summary: wins {wins}/5, significant {sig}/5, harmed {harmed}/5.",
        "Under the original G2a thresholds (>=3/5 wins, >=2 significant) this re-analysis",
        f"would read: {'PASS' if wins >= 3 and sig >= 2 else 'FAIL'} — but per the caveat",
        "above it is reported as a corrected analysis, not a gate verdict.",
    ]
    text = "\n".join(lines) + "\n"
    (OUT / "g2prime_verdict.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
