"""G1 verdict — the dissection: interface share of the KAN-MLP gap at full tier.

Joins runs/g1_dissect/g1.csv (BE-MLP, trained here) with the per-seed full-tier
comparators from SCONE: K0 = sweep_h2 rows at lambda_c=0, M0 = sweep_h3 rows at
delta_wd=0 (identical protocol/seeds/budget; re-cited, stated in the verdict).

Per dataset: mean TEST macro-AUROC per arm; interface share = (BE-M0)/(K0-M0);
paired seed-bootstrap p for BE>M0 (the interface effect) and K0>BE (the depth residue).
Also reports mean alignment per arm (the D-B operating-point analysis at full tier).

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p4/analyze_g1.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from src.experiments.stats import paired_seed_bootstrap_p  # noqa: E402

HERE = Path(__file__).resolve().parents[2] / "results"
SCONE = Path(__file__).resolve().parents[2] / "results" / "scone_repo"
OUT = HERE / "runs" / "g1_dissect"
DATASETS = ["yeast", "scene", "emotions", "mediamill", "bibtex"]
SEEDS = [42, 1337, 2024, 7, 9001]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def by_seed(rows: list[dict], dataset: str, key: str = "test_macro_auroc") -> np.ndarray:
    vals = {int(r["seed"]): float(r[key]) for r in rows if r["dataset"] == dataset}
    assert sorted(vals) == sorted(SEEDS), f"missing seeds for {dataset}: {sorted(vals)}"
    return np.array([vals[s] for s in SEEDS])


def main() -> None:
    be = read_csv(OUT / "g1.csv")
    k0 = [r for r in read_csv(SCONE / "runs/results/sweep_h2/h2.csv") if float(r["lambda_c"]) == 0.0]
    m0 = [r for r in read_csv(SCONE / "runs/results/sweep_h3/h3.csv") if float(r["delta_wd"]) == 0.0]

    lines = [
        "# G1 verdict — dissection of the KAN contrastive advantage (full tier)",
        "",
        f"BE-MLP trained here (5 seeds {SEEDS}, 100 ep); K0/M0 re-cited per-seed from",
        "SCONE sweep_h2 (lambda_c=0) / sweep_h3 (delta_wd=0), identical protocol.",
        "Interface share = (BE-M0)/(K0-M0) on TEST macro-AUROC means.",
        "",
        "| dataset | M0 | BE-MLP | K0 | gap K0-M0 | interface share | p(BE>M0) | p(K0>BE) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    shares = {}
    for d in DATASETS:
        a_m0, a_be, a_k0 = by_seed(m0, d), by_seed(be, d), by_seed(k0, d)
        gap = a_k0.mean() - a_m0.mean()
        share = (a_be.mean() - a_m0.mean()) / gap if abs(gap) > 1e-6 else float("nan")
        p_be = paired_seed_bootstrap_p(a_be - a_m0)
        p_k0 = paired_seed_bootstrap_p(a_k0 - a_be)
        shares[d] = share
        lines.append(
            f"| {d} | {a_m0.mean():.4f} | {a_be.mean():.4f} | {a_k0.mean():.4f} "
            f"| {gap:+.4f} | {share:+.2f} | {p_be:.4f} | {p_k0:.4f} |"
        )

    align = {
        "M0": "(see sweep_h3 metrics.json — D-B table)",
    }
    be_align = {d: np.mean([float(r["alignment"]) for r in be if r["dataset"] == d]) for d in DATASETS}
    lines += [
        "",
        "BE-MLP mean alignment per dataset (vs D-B: K0 ~0.05-0.12, M0 ~0.10-0.19): "
        + ", ".join(f"{d}={be_align[d]:.3f}" for d in DATASETS),
        "",
        "## Reading",
        "Interface share ~1 => the spline basis expansion alone reproduces the KAN",
        "advantage (no learned splines / no depth needed); share ~0 with p(K0>BE) small =>",
        "the advantage requires the deep spline composition. BE-MLP alignment in the",
        "MLP-range confirms the alignment property is a depth phenomenon (D-D).",
    ]
    text = "\n".join(lines) + "\n"
    (OUT / "g1_verdict.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
