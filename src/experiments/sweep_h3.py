"""Stage 7 — the moat ablation (H3): give the MLP its best shot.

PROTOCOL PARITY (R1 note): the MLP's only curvature surrogate is EXTRA weight decay,
selected per dataset from the SAME grid magnitudes by the SAME val-selection rule, same
seeds, same budget. Arms (param-matched ±15%, matched LN):
  M0   : MLP+LN + NT-Xent, baseline weight decay (the H0 value, cfg.run.weight_decay)
  M+WD : MLP+LN + NT-Xent, weight decay = baseline + delta_wd, delta_wd in the grid
K+C / K0 rows are REUSED from the protocol-identical full-budget sweep_h2 runs (run_names
cited in the source column — the SPLICE h3.py pattern). M0/M+WD run fresh: the only prior
MLP runs (spec_h0) were 25-epoch/3-seed, NOT protocol-identical to the full budget.

EVALUATE H3 (pre-registered): pooled over datasets, paired seed-bootstrap on
(K+C@lambda* - K0) - (M+WD@delta* - M0) > 0, p < 0.05. No post-hoc arms.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.experiments.runner import run_one_seed
from src.experiments.stats import pooled_paired_bootstrap_p
from src.metrics.selection import select_lambda
from src.utils.artifacts import RESULTS, write_verdict

OUT = RESULTS / "sweep_h3"
H2_CSV = RESULTS / "sweep_h2" / "h2.csv"
FIELDS = [
    "dataset", "delta_wd", "seed", "val_macro_auroc", "test_macro_auroc",
    "effective_rank", "run_name", "source",
]


def _mlp_cfg(cfg, delta_wd: float):
    run_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    run_cfg.loss = OmegaConf.create({"name": "nt_xent", "temperature": 0.5})
    run_cfg.run.weight_decay = float(cfg.run.weight_decay) + float(delta_wd)
    return run_cfg


def _load_done(csv_path: Path) -> tuple[list[dict], set]:
    if not csv_path.exists():
        return [], set()
    rows = pd.read_csv(csv_path).to_dict("records")
    return rows, {(r["dataset"], float(r["delta_wd"]), int(r["seed"])) for r in rows}


def run(cfg) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, done = _load_done(OUT / "h3.csv")
    deltas = [0.0] + [float(d) for d in cfg.experiment.delta_wd_grid]  # 0.0 = M0
    for dataset in cfg.experiment.datasets:
        for delta in deltas:
            for seed in cfg.run.seeds:
                if (dataset, delta, int(seed)) in done:
                    continue
                print(f"[sweep_h3] {dataset} delta_wd={delta} seed={seed} ...", flush=True)
                m = run_one_seed(_mlp_cfg(cfg, delta), dataset, seed, "mlp")
                m["delta_wd"], m["source"] = delta, "fresh"
                rows.append(m)
                with open(OUT / "h3.csv", "w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(rows)
    evaluate(pd.DataFrame(rows), list(cfg.experiment.datasets))


def evaluate(mlp_df: pd.DataFrame, datasets: list[str]) -> None:
    if not H2_CSV.exists():
        raise FileNotFoundError(f"{H2_CSV} missing — H3 reuses the H2 K-arm rows (R9)")
    kan_df = pd.read_csv(H2_CSV)
    lam_sel = select_lambda(kan_df.rename(columns={"lambda_c": "lam"}), lambda_col="lam")
    wd_sel = select_lambda(
        mlp_df[mlp_df["delta_wd"] > 0.0].rename(columns={"delta_wd": "lam"}), lambda_col="lam"
    )

    lines = [
        "# H3 verdict — the moat (architecture-coupling of the curvature gain)",
        "",
        "K rows reused from sweep_h2 (protocol-identical full budget; run_names in h2.csv).",
        "M rows fresh (spec_h0 MLP runs were 25-ep/3-seed, not protocol-identical).",
        "",
        "| dataset | lambda_c* | delta_wd* | K+C | K0 | M+WD | M0 | (K+C-K0) | (M+WD-M0) | interaction |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    interactions: dict[str, np.ndarray] = {}
    for d in datasets:
        lam_star = lam_sel[d]["lambda_star"]
        wd_star = wd_sel[d]["lambda_star"]
        k = kan_df[kan_df["dataset"] == d]
        m = mlp_df[mlp_df["dataset"] == d]
        kc = k[k["lambda_c"] == lam_star].set_index("seed").sort_index()["test_macro_auroc"]
        k0 = k[k["lambda_c"] == 0.0].set_index("seed").sort_index()["test_macro_auroc"]
        mwd = m[m["delta_wd"] == wd_star].set_index("seed").sort_index()["test_macro_auroc"]
        m0 = m[m["delta_wd"] == 0.0].set_index("seed").sort_index()["test_macro_auroc"]
        inter = (kc.to_numpy() - k0.to_numpy()) - (mwd.to_numpy() - m0.to_numpy())
        interactions[d] = inter
        lines.append(
            f"| {d} | {lam_star:g} | {wd_star:g} | {kc.mean():.4f} | {k0.mean():.4f} "
            f"| {mwd.mean():.4f} | {m0.mean():.4f} | {kc.mean() - k0.mean():+.4f} "
            f"| {mwd.mean() - m0.mean():+.4f} | {inter.mean():+.4f} |"
        )
    pooled_mean = float(np.mean([v.mean() for v in interactions.values()]))
    p = pooled_paired_bootstrap_p(interactions)
    passed = pooled_mean > 0 and p < 0.05
    lines += [
        "",
        f"- pooled interaction mean: {pooled_mean:+.5f}; pooled paired-bootstrap p = {p:.4f} (need > 0 with p < 0.05)",
        "",
        f"## VERDICT: {'PASS — the gain is architecture-coupled: the moat is established' if passed else 'FAIL — reframe honestly: curvature regularization for contrastive KANs, architecture-coupling not demonstrated; the H2 result stands'}",
    ]
    write_verdict(OUT / "h3_verdict.md", "\n".join(lines) + "\n")
