"""F2 — prospective 1-SE curvature selection on the NEW datasets (PLAYBOOK_followup).

For every new dataset where KAN >= MLP in S3: KAN lambda grid {1,3,10,30,100}
(lambda=0 cells re-used from the S3 kan rows), 3 seeds, 25 ep, uniform scope.
Selection by the PRE-REGISTERED 1-SE rule; test consulted once at the selection.

Run AFTER S3: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p5/spec_f2_lambda.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.dissection.runner import checkpoint_csv, run_one  # noqa: E402
from experiments.followup.spec_arms import load_data_new  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "f2_lambda"
S3 = Path(__file__).resolve().parents[2] / "results" / "runs" / "s3_arms" / "s3.csv"
SEEDS = [42, 1337, 2024]
LAMBDAS = [1.0, 3.0, 10.0, 30.0, 100.0]


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def s3_eligible() -> list[str]:
    rows = read(S3)
    out = []
    for ds in sorted({r["dataset"] for r in rows}):
        mean = lambda arm: np.mean([float(r["test_macro_auroc"]) for r in rows
                                    if r["dataset"] == ds and r["arm"] == arm])
        if mean("kan") >= mean("mlp"):
            out.append(ds)
    return out


def one_se_select(val: dict[float, np.ndarray]) -> float:
    best = max(val, key=lambda l: val[l].mean())
    se = val[best].std(ddof=1) / np.sqrt(len(SEEDS))
    return min(l for l in val if val[l].mean() >= val[best].mean() - se)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    datasets = s3_eligible()
    print(f"[f2] eligible (KAN >= MLP in S3): {datasets}", flush=True)
    s3_kan = [r for r in read(S3) if r["arm"] == "kan"]
    rows = []
    for ds in datasets:
        data = load_data_new(ds, device)
        for lam in LAMBDAS:
            for seed in SEEDS:
                row = run_one(ds, seed, "kan", 25, device, lambda_c=lam, curv_scope="all", data=data)
                print(f"[f2] {ds} lam={lam:g} s{seed} val={row['val_macro_auroc']:.4f} "
                      f"test={row['test_macro_auroc']:.4f}", flush=True)
                rows.append(row)
                checkpoint_csv(OUT / "f2.csv", rows)

    # verdict: 1-SE selection per dataset (lambda=0 cells from S3 kan rows)
    lines = ["# F2 verdict — prospective 1-SE curvature selection (spec tier, ADVISORY)",
             "", "| dataset | lambda_1SE | test@sel | test@0 | margin |", "|---|---|---|---|---|"]
    for ds in datasets:
        val = {0.0: np.array([float(r["val_macro_auroc"]) for r in s3_kan if r["dataset"] == ds])}
        test = {0.0: np.array([float(r["test_macro_auroc"]) for r in s3_kan if r["dataset"] == ds])}
        for lam in LAMBDAS:
            val[lam] = np.array([float(r["val_macro_auroc"]) for r in rows
                                 if r["dataset"] == ds and float(r["lambda_c"]) == lam])
            test[lam] = np.array([float(r["test_macro_auroc"]) for r in rows
                                  if r["dataset"] == ds and float(r["lambda_c"]) == lam])
        sel = one_se_select(val)
        margin = test[sel].mean() - test[0.0].mean()
        lines.append(f"| {ds} | {sel:g} | {test[sel].mean():.4f} | {test[0.0].mean():.4f} | {margin:+.4f} |")
    text = "\n".join(lines) + "\n"
    (OUT / "f2_verdict.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
