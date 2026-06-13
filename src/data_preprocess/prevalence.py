"""Per-label rate, label cardinality, label count L -> prevalence.json + summary table.

L is the H5 mechanism variable and MUST come from the loaded Y, never from a paper.
Run `python -m src.data_preprocess.prevalence` to load all 5 datasets, dump
data/prevalence/<name>.json, and print the summary table.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data_preprocess.datasets import DATA_DIR, VALID_NAMES, load_dataset

PREVALENCE_DIR = DATA_DIR / "prevalence"


def compute_prevalence(X: np.ndarray, Y: np.ndarray) -> dict:
    """Prevalence stats computed from the loaded arrays."""
    rates = Y.mean(axis=0)
    return {
        "n_rows": int(Y.shape[0]),
        "n_features": int(X.shape[1]),
        "label_count_L": int(Y.shape[1]),
        "label_cardinality": float(Y.sum(axis=1).mean()),
        "zero_label_rows": int((Y.sum(axis=1) == 0).sum()),
        "per_label_rate": [float(r) for r in rates],
    }


def dump_prevalence(name: str, X: np.ndarray, Y: np.ndarray) -> dict:
    """Write data/prevalence/<name>.json (utf-8) and return the stats dict."""
    info = compute_prevalence(X, Y)
    PREVALENCE_DIR.mkdir(parents=True, exist_ok=True)
    (PREVALENCE_DIR / f"{name}.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    return info


def summary_table(infos: dict[str, dict]) -> str:
    """One fixed-width table over all datasets (ascii-safe, pitfall 7)."""
    header = f"{'dataset':<10} {'rows':>7} {'feats':>6} {'L':>4} {'cardinality':>12} {'zero-label':>11} {'min rate':>9} {'max rate':>9}"
    lines = [header, "-" * len(header)]
    for name, s in infos.items():
        rates = s["per_label_rate"]
        lines.append(
            f"{name:<10} {s['n_rows']:>7} {s['n_features']:>6} {s['label_count_L']:>4} "
            f"{s['label_cardinality']:>12.3f} {s['zero_label_rows']:>11} "
            f"{min(rates):>9.4f} {max(rates):>9.4f}"
        )
    return "\n".join(lines)


def main() -> None:
    infos = {}
    for name in VALID_NAMES:
        X, Y = load_dataset(name)
        infos[name] = dump_prevalence(name, X, Y)
    print(summary_table(infos))


if __name__ == "__main__":
    main()
