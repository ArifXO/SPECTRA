"""Generate the report figures from the actual run CSVs (no invented numbers).

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/report/make_report_figures.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
P4 = HERE.parent
SCONE = Path("A:/UNI/CSE400/SCONE")
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SCONE))

DATASETS = ["yeast", "scene", "emotions", "mediamill", "bibtex"]
SEEDS = [42, 1337, 2024, 7, 9001]


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def cell(rows, ds, knob, val, key="test_macro_auroc"):
    out = [float(r[key]) for r in rows if r["dataset"] == ds and abs(float(r[knob]) - val) < 1e-12]
    assert len(out) == 5, (ds, knob, val, len(out))
    return np.array(out)


# ---------------------------------------------------------------- fig 1: B-spline basis
def fig_bsplines():
    from src.models.kan_layer import KANLayer
    import torch

    layer = KANLayer(1, 1)
    x = torch.linspace(-2.2, 2.2, 600).unsqueeze(1)
    bases = layer.b_splines(x).squeeze(1).numpy()  # (600, 8)
    xs = x.squeeze(1).numpy()
    rng = np.random.default_rng(3)
    coef = rng.normal(0, 0.6, bases.shape[1])
    edge = bases @ coef + 0.4 * (xs / (1 + np.exp(-xs)))  # + SiLU base path (w_b=0.4)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for c in range(bases.shape[1]):
        axes[0].plot(xs, bases[:, c], lw=1.2)
    axes[0].set_title("Cubic B-spline basis ($G{=}5$, $k{=}3$, grid $[-2,2]$)")
    axes[0].set_xlabel("$t$")
    axes[0].set_ylabel("$B_c(t)$")
    for g in np.linspace(-2, 2, 6):
        axes[0].axvline(g, color="grey", lw=0.4, alpha=0.5)
    axes[1].plot(xs, edge, "k", lw=1.8)
    axes[1].set_title("One learned edge $\\phi(t)=w_b\\,\\mathrm{SiLU}(t)+\\sum_c W_c B_c(t)$")
    axes[1].set_xlabel("$t$")
    axes[1].set_ylabel("$\\phi(t)$")
    fig.tight_layout()
    fig.savefig(FIG / "bspline_basis.pdf")
    plt.close(fig)


# ------------------------------------------------- fig 2: lambda / delta response curves
def fig_lambda_curve():
    h2 = read(SCONE / "runs/results/sweep_h2/h2.csv")
    h3 = read(SCONE / "runs/results/sweep_h3/h3.csv")
    g2 = read(P4 / "runs/g2_range/g2.csv")
    g2k = [r for r in g2 if r["arm"] == "kan"]
    g2m = [r for r in g2 if r["arm"] == "mlp"]

    lams = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0]
    kmeans, kstds = [], []
    for lam in lams:
        rows, kn = (h2, "lambda_c") if lam <= 1 else (g2k, "lambda_c")
        a = cell(rows, "mediamill", kn, lam)
        kmeans.append(a.mean()), kstds.append(a.std())
    dels = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 3.0, 10.0, 30.0]
    mmeans, mstds = [], []
    for d in dels:
        rows, kn = (h3, "delta_wd") if d <= 1 else (g2m, "extra_wd")
        a = cell(rows, "mediamill", kn, d)
        mmeans.append(a.mean()), mstds.append(a.std())

    eps = 3e-5  # plot lambda=0 at a small offset on the log axis
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.errorbar([eps] + lams[1:], kmeans, yerr=kstds, marker="o", lw=1.6,
                label="KAN + $\\lambda_C L_{\\mathrm{curv}}$", color="tab:blue")
    ax.errorbar([eps] + dels[1:], mmeans, yerr=mstds, marker="s", lw=1.6,
                label="MLP + extra weight decay $\\delta$", color="tab:red")
    ax.set_xscale("log")
    ax.set_xlabel("regularizer strength ($\\lambda_C$ or $\\delta$;  leftmost point $=0$)")
    ax.set_ylabel("test macro-AUROC")
    ax.set_title("mediamill: response curves (5 seeds, 100 epochs)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "lambda_curve.pdf")
    plt.close(fig)


# ------------------------------------------------------ fig 3: alignment vs uniformity
def fig_geometry():
    db = read(P4 / "diagnostics/d_b_out/d_b.csv")
    g1 = read(P4 / "runs/g1_dissect/g1.csv")
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    marks = {"yeast": "o", "scene": "s", "emotions": "^", "mediamill": "D", "bibtex": "*"}
    for d in DATASETS:
        k = next(r for r in db if r["dataset"] == d and r["arm"] == "K0")
        m = next(r for r in db if r["dataset"] == d and r["arm"] == "M0")
        be_a = np.mean([float(r["alignment"]) for r in g1 if r["dataset"] == d])
        be_u = np.mean([float(r["uniformity"]) for r in g1 if r["dataset"] == d])
        ax.scatter(float(k["alignment"]), float(k["uniformity"]), c="tab:blue", marker=marks[d], s=70)
        ax.scatter(float(m["alignment"]), float(m["uniformity"]), c="tab:red", marker=marks[d], s=70)
        ax.scatter(be_a, be_u, c="tab:green", marker=marks[d], s=70)
    for color, name in (("tab:blue", "KAN (K0)"), ("tab:red", "MLP (M0)"), ("tab:green", "BE-MLP")):
        ax.scatter([], [], c=color, label=name)
    for d, mk in marks.items():
        ax.scatter([], [], c="grey", marker=mk, label=d)
    ax.set_xlabel("alignment (lower = views closer)")
    ax.set_ylabel("uniformity (lower = more uniform)")
    ax.set_title("Operating points under identical NT-Xent (5-seed means)")
    ax.legend(ncols=2, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "geometry.pdf")
    plt.close(fig)


# ------------------------------------------------------------ fig 4: interface share
def fig_share():
    h2 = read(SCONE / "runs/results/sweep_h2/h2.csv")
    h3 = read(SCONE / "runs/results/sweep_h3/h3.csv")
    g1 = read(P4 / "runs/g1_dissect/g1.csv")
    shares = []
    for d in DATASETS:
        k0 = cell([r for r in h2 if float(r["lambda_c"]) == 0.0], d, "lambda_c", 0.0).mean()
        m0 = cell([r for r in h3 if float(r["delta_wd"]) == 0.0], d, "delta_wd", 0.0).mean()
        be = np.mean([float(r["test_macro_auroc"]) for r in g1 if r["dataset"] == d])
        shares.append((be - m0) / (k0 - m0))
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    bars = ax.bar(DATASETS, shares, color=["tab:grey", "tab:green", "tab:olive", "tab:blue", "tab:green"])
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_ylabel("interface share $\\frac{\\mathrm{BE}-\\mathrm{M0}}{\\mathrm{K0}-\\mathrm{M0}}$")
    ax.set_title("How much of the KAN advantage the fixed spline interface explains")
    for b, s in zip(bars, shares):
        ax.text(b.get_x() + b.get_width() / 2, max(s, 0) + 0.04, f"{s:+.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "interface_share.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_bsplines()
    fig_lambda_curve()
    fig_geometry()
    fig_share()
    print("figures written to", FIG)
