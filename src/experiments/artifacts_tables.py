"""Stage 10: LaTeX tables (booktabs) from committed runs/results CSVs ONLY.

Bold best, underline second per row group. The H0 table's inherited-KPCL column is
omitted with an explicit note: the prior repo's numbers are NOT available in this
workspace and are never fabricated (result_report rule).
"""
from __future__ import annotations

import pandas as pd

from src.metrics.selection import select_lambda
from src.utils.artifacts import RESULTS

DATASETS = ["yeast", "scene", "emotions", "mediamill", "bibtex"]


def _bold_underline(values: dict[str, float], higher_better: bool = True) -> dict[str, str]:
    ranked = sorted(values, key=values.get, reverse=higher_better)
    out = {}
    for k, v in values.items():
        cell = f"{v:.4f}"
        if k == ranked[0]:
            cell = f"\\textbf{{{cell}}}"
        elif len(ranked) > 1 and k == ranked[1]:
            cell = f"\\underline{{{cell}}}"
        out[k] = cell
    return out


def h0_table() -> str:
    df = pd.read_csv(RESULTS / "spec_h0" / "h0.csv")
    lines = [
        "% H0 replication (3 seeds, TEST macro-AUROC mean±std).",
        "% NOTE: inherited KPCL H0 numbers are not available in this workspace;",
        "% the replicated PATTERN (high-L concentration, yeast a loss) is stated in text.",
        "\\begin{tabular}{lcc}", "\\toprule",
        "dataset & KAN+LN & MLP+LN \\\\", "\\midrule",
    ]
    for d in DATASETS:
        cells, raw = {}, {}
        for enc in ("kan", "mlp"):
            s = df[(df["dataset"] == d) & (df["encoder"] == enc)]["test_macro_auroc"]
            raw[enc] = s.mean()
            cells[enc] = f"{s.mean():.4f} $\\pm$ {s.std():.4f}"
        best = max(raw, key=raw.get)
        cells[best] = f"\\textbf{{{cells[best]}}}"
        lines.append(f"{d} & {cells['kan']} & {cells['mlp']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def h2_table() -> str:
    df = pd.read_csv(RESULTS / "sweep_h2" / "h2.csv")
    sel = select_lambda(df.rename(columns={"lambda_c": "lam"}), lambda_col="lam")
    lines = [
        "% H2 same-encoder result (5 seeds): lambda_c* VAL-selected; val AND test shown.",
        "\\begin{tabular}{lcccc}", "\\toprule",
        "dataset & $\\lambda_C^*$ & val@$\\lambda^*$ & test@$\\lambda^*$ & test@0 \\\\",
        "\\midrule",
    ]
    for d in DATASETS:
        s = sel[d]
        t0 = df[(df["dataset"] == d) & (df["lambda_c"] == 0.0)]["test_macro_auroc"].mean()
        cells = _bold_underline({"star": s["test_at_star"], "zero": t0})
        lines.append(
            f"{d} & {s['lambda_star']:g} & {s['val_at_star']:.4f} & {cells['star']} & {cells['zero']} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def h3_table() -> str:
    kan = pd.read_csv(RESULTS / "sweep_h2" / "h2.csv")
    mlp = pd.read_csv(RESULTS / "sweep_h3" / "h3.csv")
    lam_sel = select_lambda(kan.rename(columns={"lambda_c": "lam"}), lambda_col="lam")
    wd_sel = select_lambda(
        mlp[mlp["delta_wd"] > 0.0].rename(columns={"delta_wd": "lam"}), lambda_col="lam"
    )
    lines = [
        "% H3 moat interaction: all four arms + difference-of-differences (TEST AUROC).",
        "\\begin{tabular}{lccccc}", "\\toprule",
        "dataset & K+C & K0 & M+WD & M0 & interaction \\\\", "\\midrule",
    ]
    for d in DATASETS:
        k, m = kan[kan["dataset"] == d], mlp[mlp["dataset"] == d]
        kc = k[k["lambda_c"] == lam_sel[d]["lambda_star"]]["test_macro_auroc"].mean()
        k0 = k[k["lambda_c"] == 0.0]["test_macro_auroc"].mean()
        mwd = m[m["delta_wd"] == wd_sel[d]["lambda_star"]]["test_macro_auroc"].mean()
        m0 = m[m["delta_wd"] == 0.0]["test_macro_auroc"].mean()
        inter = (kc - k0) - (mwd - m0)
        lines.append(f"{d} & {kc:.4f} & {k0:.4f} & {mwd:.4f} & {m0:.4f} & {inter:+.4f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def h4_table() -> str:
    df = pd.read_csv(RESULTS / "sweep_h4" / "h4.csv")
    sel = select_lambda(df.rename(columns={"lambda_f": "lam"}), lambda_col="lam")
    lines = [
        "% H4 per-feature term (5 seeds): lambda_f* VAL-selected.",
        "\\begin{tabular}{lcccc}", "\\toprule",
        "dataset & $\\lambda_F^*$ & val@$\\lambda^*$ & test@$\\lambda^*$ & test@0 \\\\",
        "\\midrule",
    ]
    for d in DATASETS:
        s = sel[d]
        t0 = df[(df["dataset"] == d) & (df["lambda_f"] == 0.0)]["test_macro_auroc"].mean()
        cells = _bold_underline({"star": s["test_at_star"], "zero": t0})
        lines.append(
            f"{d} & {s['lambda_star']:g} & {s['val_at_star']:.4f} & {cells['star']} & {cells['zero']} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)
