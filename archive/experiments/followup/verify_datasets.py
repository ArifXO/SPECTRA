"""Verify the new-dataset loaders: shapes, label stats, feature continuity.

continuity = median over features of (number of distinct values / n); binary features
give ~2/n (interface-mechanism candidates), continuous give >> (deep-mechanism).

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p5/verify_datasets.py"
"""
from __future__ import annotations

import csv
import sys
import traceback
from pathlib import Path

import numpy as np
from experiments.followup.datasets import load_new_dataset  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "s2_data"
CANDIDATES = ["CAL500", "birds", "image", "enron", "delicious"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in CANDIDATES:
        try:
            X, Y = load_new_dataset(name)
            distinct = np.array([len(np.unique(X[:, j])) for j in range(min(X.shape[1], 400))])
            card = Y.sum(1)
            rows.append({
                "dataset": name, "status": "OK", "rows": X.shape[0], "D": X.shape[1],
                "L": Y.shape[1], "cardinality": round(float(card.mean()), 3),
                "zero_label_rows": int((card == 0).sum()),
                "median_distinct_vals": int(np.median(distinct)),
                "frac_binary_feats": round(float((distinct <= 2).mean()), 3),
                "min_label_rate": round(float(Y.mean(0).min()), 5),
            })
        except Exception as e:  # record the failure, keep going
            traceback.print_exc()
            rows.append({"dataset": name, "status": f"FAIL: {type(e).__name__}: {e}",
                         "rows": "", "D": "", "L": "", "cardinality": "",
                         "zero_label_rows": "", "median_distinct_vals": "",
                         "frac_binary_feats": "", "min_label_rate": ""})
        print(rows[-1], flush=True)
    with open(OUT / "s2_data.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
