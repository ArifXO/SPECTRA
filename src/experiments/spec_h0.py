"""SPEC H0 — the DECISIVE replication gate (3 seeds, 5 datasets, KAN+LN vs MLP+LN).

PASS iff KAN+LN >= MLP+LN on TEST macro-AUROC (mean over seeds) on >=3/5 datasets.
The verdict also reports whether the inherited PATTERN replicates (wins concentrated on
mediamill/bibtex, yeast a loss), not just the count. h0.csv is checkpointed after EVERY
run. FAIL branch: diag_grid coverage decides fix-and-regate vs STOP (see Playbook).
"""
from __future__ import annotations

import csv

from src.experiments.runner import run_one_seed
from src.utils.artifacts import RESULTS, write_verdict

OUT = RESULTS / "spec_h0"
CSV_FIELDS = [
    "dataset", "encoder", "seed", "val_macro_auroc", "val_map", "test_macro_auroc",
    "test_map", "val_skipped_labels", "test_skipped_labels", "alignment", "uniformity",
    "effective_rank", "run_name",
]


def _checkpoint_csv(rows: list[dict]) -> None:
    with open(OUT / "h0.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(cfg) -> None:
    OUT.mkdir(parents=True, exist_ok=True)  # BEFORE the first CSV (pitfall 7)
    rows: list[dict] = []
    for dataset in cfg.experiment.datasets:
        for encoder_type in ("kan", "mlp"):
            for seed in cfg.run.seeds:
                print(f"[spec_h0] {dataset} {encoder_type} seed={seed} ...", flush=True)
                rows.append(run_one_seed(cfg, dataset, seed, encoder_type))
                _checkpoint_csv(rows)
    _verdict(rows, list(cfg.experiment.datasets), list(cfg.run.seeds))


def _verdict(rows: list[dict], datasets: list[str], seeds: list[int]) -> None:
    means: dict[str, dict[str, float]] = {}
    for d in datasets:
        means[d] = {
            enc: sum(r["test_macro_auroc"] for r in rows if r["dataset"] == d and r["encoder"] == enc)
            / sum(1 for r in rows if r["dataset"] == d and r["encoder"] == enc)
            for enc in ("kan", "mlp")
        }
    margins = {d: means[d]["kan"] - means[d]["mlp"] for d in datasets}
    wins = [d for d in datasets if margins[d] >= 0.0]
    passed = len(wins) >= 3

    high_l = [d for d in ("mediamill", "bibtex") if d in datasets]
    pattern_lines = [
        f"- expected-pattern check: wins on high-L sets {high_l}: "
        f"{[d for d in high_l if margins[d] >= 0]}",
        f"- yeast margin (a loss in the inherited result): "
        f"{margins.get('yeast', float('nan')):+.4f}",
    ]
    lines = [
        "# H0 verdict — premise replication (SPEC IS DECISIVE, 3 seeds)",
        "",
        f"Seeds: {seeds}. Criterion: KAN+LN >= MLP+LN on TEST macro-AUROC (mean over seeds) on >=3/5 datasets.",
        "",
        "| dataset | KAN test AUROC | MLP test AUROC | margin | KAN wins |",
        "|---|---|---|---|---|",
    ]
    for d in datasets:
        lines.append(
            f"| {d} | {means[d]['kan']:.4f} | {means[d]['mlp']:.4f} "
            f"| {margins[d]:+.4f} | {'yes' if margins[d] >= 0 else 'no'} |"
        )
    lines += [
        "",
        f"KAN wins on {len(wins)}/{len(datasets)} datasets: {wins}",
        "",
        *pattern_lines,
        "",
        f"## VERDICT: {'PASS — the premise replicates' if passed else 'FAIL'}",
    ]
    if not passed:
        lines.append(
            "FAIL branch: run diag_grid on the failing sets; coverage < 0.95 -> fix + ONE "
            "re-gate; healthy coverage -> the premise does not replicate; STOP (Playbook)."
        )
    write_verdict(OUT / "h0_verdict.md", "\n".join(lines) + "\n")
