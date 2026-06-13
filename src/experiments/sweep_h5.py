"""Stage 9 — H5: combination (a) + label-cardinality mechanism (b).

H5a: K+CF at the per-dataset (lambda_c*, lambda_f*) ALREADY selected in Stages 6/8 —
no new selection; the stars are recomputed deterministically from the committed
h2.csv/h4.csv via the same select_lambda protocol (sources cited in h5.csv).
PASS iff K+CF >= max(K+C, K+F) on TEST on >=3/5 datasets.

H5b (from the H2 rows — the live arm): per-dataset gain = test@lambda* - test@0 vs
label count L from data/prevalence/*.json. (i) Spearman rho(gain, L) > 0, seed-bootstrap
p < 0.05; (ii) mean(mediamill, bibtex gain) > mean(yeast, scene, emotions gain), paired
bootstrap. eff_rank-vs-L plot saved as a diagnostic (never a gate input).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import spearmanr

from src.experiments.runner import run_one_seed
from src.metrics.selection import select_lambda
from src.utils.artifacts import RESULTS, write_verdict

OUT = RESULTS / "sweep_h5"
PREV_DIR = Path(__file__).resolve().parents[2] / "data" / "prevalence"
HIGH_L, LOW_L = ["mediamill", "bibtex"], ["yeast", "scene", "emotions"]
FIELDS = ["dataset", "lambda_c", "lambda_f", "seed", "val_macro_auroc",
          "test_macro_auroc", "effective_rank", "run_name", "source"]


def _stars() -> dict[str, dict[str, float]]:
    h2 = pd.read_csv(RESULTS / "sweep_h2" / "h2.csv")
    h4 = pd.read_csv(RESULTS / "sweep_h4" / "h4.csv")
    lam_c = select_lambda(h2.rename(columns={"lambda_c": "lam"}), lambda_col="lam")
    lam_f = select_lambda(h4.rename(columns={"lambda_f": "lam"}), lambda_col="lam")
    return {
        d: {"lambda_c": lam_c[d]["lambda_star"], "lambda_f": lam_f[d]["lambda_star"]}
        for d in lam_c
    }


def _cfg(cfg, lambda_c: float, lambda_f: float):
    run_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    run_cfg.loss = OmegaConf.create(
        {"name": "scone", "temperature": 0.5, "lambda_c": float(lambda_c),
         "lambda_f": float(lambda_f), "mu": 5e-3, "feat_subsample": 64}
    )
    return run_cfg


def run(cfg) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stars = _stars()
    rows: list[dict] = []
    done = set()
    if (OUT / "h5.csv").exists():
        rows = pd.read_csv(OUT / "h5.csv").to_dict("records")
        done = {(r["dataset"], int(r["seed"])) for r in rows}
    for dataset in cfg.experiment.datasets:
        s = stars[dataset]
        for seed in cfg.run.seeds:
            if (dataset, int(seed)) in done:
                continue
            print(f"[sweep_h5] {dataset} lc*={s['lambda_c']} lf*={s['lambda_f']} seed={seed} ...", flush=True)
            m = run_one_seed(_cfg(cfg, s["lambda_c"], s["lambda_f"]), dataset, seed, "kan")
            m["source"] = "stars from sweep_h2/h2.csv + sweep_h4/h4.csv (select_lambda)"
            rows.append(m)
            with open(OUT / "h5.csv", "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
    evaluate(pd.DataFrame(rows), list(cfg.experiment.datasets))


def _label_counts() -> dict[str, int]:
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8"))["label_count_L"]
        for p in PREV_DIR.glob("*.json")
    }


def evaluate(h5: pd.DataFrame, datasets: list[str]) -> None:
    h2 = pd.read_csv(RESULTS / "sweep_h2" / "h2.csv")
    h4 = pd.read_csv(RESULTS / "sweep_h4" / "h4.csv")
    stars = _stars()
    L = _label_counts()

    # --- H5a: K+CF >= max(K+C, K+F) on TEST on >=3/5 ---
    lines = ["# H5 verdict — combination + mechanism", "", "## H5a (combination)",
             "", "| dataset | K+CF | K+C | K+F | beats max |", "|---|---|---|---|---|"]
    a_wins = []
    for d in datasets:
        kcf = h5[h5["dataset"] == d]["test_macro_auroc"].mean()
        kc = h2[(h2["dataset"] == d) & (h2["lambda_c"] == stars[d]["lambda_c"])]["test_macro_auroc"].mean()
        kf = h4[(h4["dataset"] == d) & (h4["lambda_f"] == stars[d]["lambda_f"])]["test_macro_auroc"].mean()
        win = kcf >= max(kc, kf)
        if win:
            a_wins.append(d)
        lines.append(f"| {d} | {kcf:.4f} | {kc:.4f} | {kf:.4f} | {'yes' if win else 'no'} |")
    a_pass = len(a_wins) >= 3
    lines += ["", f"H5a: K+CF >= max(K+C, K+F) on {len(a_wins)}/5: {a_wins} -> {'PASS' if a_pass else 'FAIL'}", ""]

    # --- H5b: dose-response in label count L (from the H2 rows, the live arm) ---
    seeds = sorted(h2["seed"].unique())
    gains = {}  # dataset -> per-seed gains array
    for d in datasets:
        sub = h2[h2["dataset"] == d]
        at_star = sub[sub["lambda_c"] == stars[d]["lambda_c"]].set_index("seed").sort_index()
        at_zero = sub[sub["lambda_c"] == 0.0].set_index("seed").sort_index()
        gains[d] = (at_star["test_macro_auroc"] - at_zero["test_macro_auroc"]).to_numpy()
    mean_gains = {d: float(g.mean()) for d, g in gains.items()}
    rho = float(spearmanr([mean_gains[d] for d in datasets], [L[d] for d in datasets]).statistic)

    rng = np.random.default_rng(0)
    n_seeds = len(seeds)
    rhos, contrasts = [], []
    for _ in range(10000):
        idx = rng.integers(0, n_seeds, size=n_seeds)
        bg = {d: gains[d][idx].mean() for d in datasets}
        rhos.append(spearmanr([bg[d] for d in datasets], [L[d] for d in datasets]).statistic)
        contrasts.append(np.mean([bg[d] for d in HIGH_L]) - np.mean([bg[d] for d in LOW_L]))
    p_rho = float(np.mean(np.array(rhos) <= 0.0))
    p_contrast = float(np.mean(np.array(contrasts) <= 0.0))
    high_mean = float(np.mean([mean_gains[d] for d in HIGH_L]))
    low_mean = float(np.mean([mean_gains[d] for d in LOW_L]))
    b1 = rho > 0 and p_rho < 0.05
    b2 = high_mean > low_mean and p_contrast < 0.05
    b_pass = b1 and b2

    lines += [
        "## H5b (mechanism — label-cardinality dose-response, from H2 rows)",
        "",
        f"- per-dataset gain (test@lambda* - test@0): "
        + ", ".join(f"{d}={mean_gains[d]:+.4f} (L={L[d]})" for d in datasets),
        f"- (i) Spearman rho(gain, L) = {rho:.3f}, seed-bootstrap p = {p_rho:.4f} -> {'OK' if b1 else 'FAIL'}",
        f"- (ii) mean gain high-L {high_mean:+.4f} vs low-L {low_mean:+.4f}, paired-bootstrap p = {p_contrast:.4f} -> {'OK' if b2 else 'FAIL'}",
        f"- H5b: {'PASS' if b_pass else 'FAIL — with H2 PASS: the gain is real but general; drop the label-cardinality mechanism claim, do not retract'}",
    ]
    _diag_plot(h2, stars, L, datasets)
    lines += ["", "eff_rank-vs-L diagnostic: runs/results/sweep_h5/effrank_vs_L.png", "",
              f"## VERDICT: H5a {'PASS' if a_pass else 'FAIL'}; H5b {'PASS' if b_pass else 'FAIL'}"]
    write_verdict(OUT / "verdict.md", "\n".join(lines) + "\n")


def _diag_plot(h2: pd.DataFrame, stars: dict, L: dict, datasets: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs, ys = [], []
    for d in datasets:
        sub = h2[h2["dataset"] == d]
        er_star = sub[sub["lambda_c"] == stars[d]["lambda_c"]]["effective_rank"].mean()
        er_zero = sub[sub["lambda_c"] == 0.0]["effective_rank"].mean()
        xs.append(L[d])
        ys.append(er_star - er_zero)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(xs, ys)
    for d, x, y in zip(datasets, xs, ys):
        ax.annotate(d, (x, y), fontsize=8)
    ax.set_xlabel("label count L")
    ax.set_ylabel("eff_rank@lambda* - eff_rank@0")
    ax.set_xscale("log")
    ax.axhline(0, color="gray", lw=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "effrank_vs_L.png", dpi=150)
    plt.close(fig)
