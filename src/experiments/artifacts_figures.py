"""Stage 10: figures from committed runs/results CSVs only (matplotlib Agg)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.metrics.selection import select_lambda
from src.utils.artifacts import RESULTS

DATASETS = ["yeast", "scene", "emotions", "mediamill", "bibtex"]
PREV_DIR = Path(__file__).resolve().parents[2] / "data" / "prevalence"


def _label_counts() -> dict[str, int]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))["label_count_L"]
            for p in PREV_DIR.glob("*.json")}


def _h2_stars(df: pd.DataFrame) -> dict:
    return select_lambda(df.rename(columns={"lambda_c": "lam"}), lambda_col="lam")


def gain_vs_label_count(out: Path) -> None:
    """The H5b mechanism plot: per-dataset H2 gain vs label count L, all 5 labeled."""
    df = pd.read_csv(RESULTS / "sweep_h2" / "h2.csv")
    sel, L = _h2_stars(df), _label_counts()
    fig, ax = plt.subplots(figsize=(5, 4))
    for d in DATASETS:
        sub = df[df["dataset"] == d]
        gain = (sub[sub["lambda_c"] == sel[d]["lambda_star"]]["test_macro_auroc"].mean()
                - sub[sub["lambda_c"] == 0.0]["test_macro_auroc"].mean())
        ax.scatter(L[d], gain)
        ax.annotate(d, (L[d], gain), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("label count L (from prevalence.json)")
    ax.set_ylabel("H2 gain: test@$\\lambda^*$ $-$ test@0")
    ax.axhline(0, color="gray", lw=0.5)
    fig.tight_layout()
    fig.savefig(out / "gain_vs_label_count.png", dpi=200)
    plt.close(fig)


def effrank_deltas(out: Path) -> None:
    df = pd.read_csv(RESULTS / "sweep_h2" / "h2.csv")
    sel = _h2_stars(df)
    stars, zeros = [], []
    for d in DATASETS:
        sub = df[df["dataset"] == d]
        stars.append(sub[sub["lambda_c"] == sel[d]["lambda_star"]]["effective_rank"].mean())
        zeros.append(sub[sub["lambda_c"] == 0.0]["effective_rank"].mean())
    fig, ax = plt.subplots(figsize=(6, 4))
    x = range(len(DATASETS))
    ax.bar([i - 0.2 for i in x], stars, width=0.4, label="@$\\lambda^*$")
    ax.bar([i + 0.2 for i in x], zeros, width=0.4, label="@0")
    ax.set_xticks(list(x), DATASETS)
    ax.set_ylabel("effective rank (val h)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "effrank_star_vs_zero.png", dpi=200)
    plt.close(fig)


def lambda_val_curves(out: Path) -> None:
    """The lambda_c val-probe curves per dataset — shows what selection saw."""
    df = pd.read_csv(RESULTS / "sweep_h2" / "h2.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    for d in DATASETS:
        sub = df[df["dataset"] == d].groupby("lambda_c")["val_macro_auroc"].mean()
        x = [l if l > 0 else 3e-5 for l in sub.index]  # 0 plotted at the left edge
        ax.plot(x, sub.values, marker="o", label=d)
    ax.set_xscale("log")
    ax.set_xlabel("$\\lambda_C$ (0 shown at left edge)")
    ax.set_ylabel("mean VAL macro-AUROC")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "lambda_c_val_curves.png", dpi=200)
    plt.close(fig)


def h3_four_arm_bars(out: Path) -> None:
    kan = pd.read_csv(RESULTS / "sweep_h2" / "h2.csv")
    mlp = pd.read_csv(RESULTS / "sweep_h3" / "h3.csv")
    lam_sel = _h2_stars(kan)
    wd_sel = select_lambda(
        mlp[mlp["delta_wd"] > 0.0].rename(columns={"delta_wd": "lam"}), lambda_col="lam"
    )
    arms = {"K+C": [], "K0": [], "M+WD": [], "M0": []}
    for d in DATASETS:
        k, m = kan[kan["dataset"] == d], mlp[mlp["dataset"] == d]
        arms["K+C"].append(k[k["lambda_c"] == lam_sel[d]["lambda_star"]]["test_macro_auroc"].mean())
        arms["K0"].append(k[k["lambda_c"] == 0.0]["test_macro_auroc"].mean())
        arms["M+WD"].append(m[m["delta_wd"] == wd_sel[d]["lambda_star"]]["test_macro_auroc"].mean())
        arms["M0"].append(m[m["delta_wd"] == 0.0]["test_macro_auroc"].mean())
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.2
    for i, (name, vals) in enumerate(arms.items()):
        ax.bar([x + (i - 1.5) * width for x in range(len(DATASETS))], vals, width=width, label=name)
    ax.set_xticks(range(len(DATASETS)), DATASETS)
    ax.set_ylabel("TEST macro-AUROC")
    ax.set_ylim(0.6, 1.0)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "h3_four_arms.png", dpi=200)
    plt.close(fig)
