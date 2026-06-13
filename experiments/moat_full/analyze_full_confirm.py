"""Verdicts P8-P12 for the full-tier confirmation chain (run after ALL BLOCKS COMPLETE).

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p7/analyze_full_confirm.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from src.experiments.stats import paired_seed_bootstrap_p  # noqa: E402

HERE = Path(__file__).resolve().parents[2] / "results"
OUT = HERE / "runs" / "full_confirm"
SEEDS = [42, 1337, 2024, 7, 9001]


def read(name):
    with open(OUT / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def arr(rows, key="test_macro_auroc", **flt):
    sel = {int(r["seed"]): float(r[key]) for r in rows
           if all((abs(float(r[k]) - v) < 1e-12) if isinstance(v, float) else r.get(k) == v
                  for k, v in flt.items())}
    assert sorted(sel) == sorted(SEEDS), (flt, sorted(sel))
    return np.array([sel[s] for s in SEEDS])


def main() -> None:
    a, b, c, d = read("a_m11.csv"), read("b_scarf.csv"), read("c_bewd.csv"), read("d_dissect.csv")
    L = ["# Full-tier confirmation verdicts (P8-P12)", ""]

    # P8/P9 — block A
    cells = {}
    for ch in ("zero", "dropmean", "marg"):
        for lam in (0.0, 30.0):
            cells[(ch, lam)] = arr(a, arm="kan", channel=ch, lambda_c=lam)
    mlp_zero = arr(a, arm="mlp", channel="zero")
    mlp_marg = arr(a, arm="mlp", channel="marg")
    L += ["## Block A — mask channels x curvature (mediamill, KAN)",
          "", "| channel | lambda=0 | lambda=30 |", "|---|---|---|"]
    for ch in ("zero", "dropmean", "marg"):
        L.append(f"| {ch} | {cells[(ch,0.0)].mean():.4f} | {cells[(ch,30.0)].mean():.4f} |")
    dm = cells[("dropmean", 0.0)] - cells[("zero", 0.0)]
    mg = cells[("marg", 0.0)] - cells[("zero", 0.0)]
    L += ["",
          f"P8a: dropmean-zero = {dm.mean():+.4f} (p={paired_seed_bootstrap_p(dm):.4f}); "
          f"marg-zero = {mg.mean():+.4f} (p={paired_seed_bootstrap_p(mg):.4f}); "
          f"marg~dropmean gap = {(cells[('marg',0.0)]-cells[('dropmean',0.0)]).mean():+.4f}",
          f"P8b: MLP marg-zero = {(mlp_marg-mlp_zero).mean():+.4f} "
          f"(p={paired_seed_bootstrap_p(mlp_marg-mlp_zero):.4f}; expected ~0)",
          f"P9: at lambda=30, spread across channels = "
          f"{max(cells[(ch,30.0)].mean() for ch in ('zero','dropmean','marg')) - min(cells[(ch,30.0)].mean() for ch in ('zero','dropmean','marg')):.4f} "
          f"(expected small if curvature subsumes)"]

    # P10 — block B
    ks = arr(b, arm="kan")
    ms = arr(b, arm="mlp")
    L += ["", "## Block B — faithful SCARF baseline (corruption-only, rate 0.6)",
          f"KAN+SCARF {ks.mean():.4f} vs MLP+SCARF {ms.mean():.4f} "
          f"(gap {ks.mean()-ms.mean():+.4f}, p={paired_seed_bootstrap_p(ks-ms):.4f}) — P10"]

    # P12 — block C
    L += ["", "## Block C — BE-MLP + extra WD (escape hatch)", "| delta | test |", "|---|---|"]
    best = -1
    for delta in (0.0, 1.0, 3.0):
        t = arr(c, extra_wd=delta)
        best = max(best, t.mean())
        L.append(f"| {delta:g} | {t.mean():.4f} |")
    k0 = cells[("zero", 0.0)].mean()
    L += [f"", f"P12: best BE+WD {best:.4f} vs K0 {k0:.4f} vs K+l30 {cells[('zero',30.0)].mean():.4f}"]

    # P11 — block D
    L += ["", "## Block D — stage-wise dissection (full tier)", "",
          "| dataset | arm | s0 auroc | s1 auroc | s0 align | s1 align |", "|---|---|---|---|---|---|"]
    for ds in ("mediamill", "enron"):
        for armn in ("mlp", "bemlp", "kan"):
            r0 = arr(d, dataset=ds, arm=armn, stage="s0")
            r1 = arr(d, dataset=ds, arm=armn, stage="s1")
            a0 = arr(d, key="alignment", dataset=ds, arm=armn, stage="s0")
            a1 = arr(d, key="alignment", dataset=ds, arm=armn, stage="s1")
            L.append(f"| {ds} | {armn} | {r0.mean():.4f} | {r1.mean():.4f} "
                     f"| {a0.mean():.3f} | {a1.mean():.3f} |")

    text = "\n".join(L) + "\n"
    (OUT / "full_confirm_verdict.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
