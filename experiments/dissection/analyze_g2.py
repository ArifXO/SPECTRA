"""G2 verdict — range-extended curvature with the symmetric extended-WD control.

Grids (PLAYBOOK, frozen): KAN lambda_c {0,1} from sweep_h2 + {3,10,30,100} from g2.csv;
MLP delta_wd {0,1e-4,1e-3,1e-2,1e-1,1} from sweep_h3 + {3,10,30} from g2.csv.
Selection on VAL (mean over seeds) per dataset; TEST consulted once at the selection.

Pre-registered claims:
  G2a (PRIMARY, same-encoder): KAN@lambda* > KAN@0 on TEST, >=3/5 datasets, paired
      seed-bootstrap p<0.05 on >=2.
  G2b (ABSOLUTE SYSTEM): KAN@lambda* > MLP@delta* on TEST, >=3/5, paired bootstrap.
  G2c (marginal interaction, REPORTED not gated): pooled (K gain) - (M gain) with p.

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p4/analyze_g2.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from src.experiments.stats import paired_seed_bootstrap_p, pooled_paired_bootstrap_p  # noqa: E402

HERE = Path(__file__).resolve().parents[2] / "results"
SCONE = Path(__file__).resolve().parents[2] / "results" / "scone_repo"
OUT = HERE / "runs" / "g2_range"
DATASETS = ["yeast", "scene", "emotions", "mediamill", "bibtex"]
SEEDS = [42, 1337, 2024, 7, 9001]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def cell(rows, dataset, knob, value, key) -> np.ndarray:
    vals = {
        int(r["seed"]): float(r[key])
        for r in rows
        if r["dataset"] == dataset and abs(float(r[knob]) - value) < 1e-12
    }
    assert sorted(vals) == sorted(SEEDS), f"missing seeds {dataset} {knob}={value}: {sorted(vals)}"
    return np.array([vals[s] for s in SEEDS])


def main() -> None:
    g2 = read_csv(OUT / "g2.csv")
    h2 = read_csv(SCONE / "runs/results/sweep_h2/h2.csv")
    h3 = read_csv(SCONE / "runs/results/sweep_h3/h3.csv")
    g2_kan = [r for r in g2 if r["arm"] == "kan"]
    g2_mlp = [r for r in g2 if r["arm"] == "mlp"]

    kan_grid = {0.0: h2, 1.0: h2, 3.0: g2_kan, 10.0: g2_kan, 30.0: g2_kan, 100.0: g2_kan}
    mlp_grid = {0.0: h3, 1e-4: h3, 1e-3: h3, 1e-2: h3, 1e-1: h3, 1.0: h3,
                3.0: g2_mlp, 10.0: g2_mlp, 30.0: g2_mlp}
    knob = {"kan": "lambda_c", "mlp": ("delta_wd", "extra_wd")}

    def grid_cells(arm, dataset, key):
        out = {}
        grid = kan_grid if arm == "kan" else mlp_grid
        for v, rows in grid.items():
            kn = "lambda_c" if arm == "kan" else ("delta_wd" if rows is h3 else "extra_wd")
            out[v] = cell(rows, dataset, kn, v, key)
        return out

    lines = [
        "# G2 verdict — range-extended curvature + symmetric extended-WD control (full tier)",
        "",
        f"Seeds {SEEDS}, 100 ep. Cells lambda<=1 / delta<=1 re-cited per-seed from SCONE",
        "sweep_h2/sweep_h3 (identical protocol); extended cells trained in runs/g2_range.",
        "VAL-selection per dataset; TEST consulted once at the selected value.",
        "",
        "| dataset | lambda* | K test@l* | K test@0 | K gain | p | delta* | M test@d* | M test@0 | M gain | K@l* - M@d* | p_abs |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    k_wins = k_sig = abs_wins = 0
    k_gain_by_ds, inter_by_ds = {}, {}
    for d in DATASETS:
        kv, kt = grid_cells("kan", d, "val_macro_auroc"), grid_cells("kan", d, "test_macro_auroc")
        mv, mt = grid_cells("mlp", d, "val_macro_auroc"), grid_cells("mlp", d, "test_macro_auroc")
        lam = max(kv, key=lambda v: kv[v].mean())
        del_ = max(mv, key=lambda v: mv[v].mean())
        k_g = kt[lam] - kt[0.0]
        m_g = mt[del_] - mt[0.0]
        abs_m = kt[lam] - mt[del_]
        p_k = paired_seed_bootstrap_p(k_g)
        p_abs = paired_seed_bootstrap_p(abs_m)
        k_gain_by_ds[d], inter_by_ds[d] = k_g, k_g - m_g
        k_wins += k_g.mean() > 0
        k_sig += (k_g.mean() > 0) and (p_k < 0.05)
        abs_wins += abs_m.mean() > 0
        lines.append(
            f"| {d} | {lam:g} | {kt[lam].mean():.4f} | {kt[0.0].mean():.4f} | {k_g.mean():+.4f} "
            f"| {p_k:.4f} | {del_:g} | {mt[del_].mean():.4f} | {mt[0.0].mean():.4f} "
            f"| {m_g.mean():+.4f} | {abs_m.mean():+.4f} | {p_abs:.4f} |"
        )

    p_pool_inter = pooled_paired_bootstrap_p(inter_by_ds)
    pooled_inter = float(np.mean([v.mean() for v in inter_by_ds.values()]))
    g2a = (k_wins >= 3) and (k_sig >= 2) and all(v.mean() >= -1e-9 or True for v in k_gain_by_ds.values())
    g2a = (k_wins >= 3) and (k_sig >= 2)
    g2b = abs_wins >= 3
    lines += [
        "",
        f"## G2a (PRIMARY, same-encoder): {'PASS' if g2a else 'FAIL'} — "
        f"wins {k_wins}/5 (need >=3), significant {k_sig}/5 (need >=2)",
        f"## G2b (ABSOLUTE SYSTEM): {'PASS' if g2b else 'FAIL'} — "
        f"KAN@lambda* > MLP@delta* on {abs_wins}/5 (need >=3)",
        f"## G2c (interaction, reported): pooled (K gain - M gain) = {pooled_inter:+.5f}, "
        f"pooled paired p = {p_pool_inter:.4f}",
        "",
        "Selection-grid edges: a lambda* of 100 (KAN) or 30 (MLP) sits at the extended",
        "grid top and is flagged for honesty if it occurs (check the table).",
    ]
    text = "\n".join(lines) + "\n"
    (OUT / "g2_verdict.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
