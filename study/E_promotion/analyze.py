"""Generate PROMOTION.md from results/promotion.csv (run after the sweep completes).

Run: .venv/Scripts/python.exe study/E_promotion/analyze.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from study.lib.io import paired_seed_bootstrap_p as pb
from study.lib.io import read_csv

HERE = Path(__file__).resolve().parent
SEEDS = [42, 1337, 2024, 7, 9001]


def col(rows, k="test_macro_auroc", **f):
    v = [float(r[k]) for r in rows if all(
        (abs(float(r[c]) - val) < 1e-9 if isinstance(val, (int, float)) and c not in ("scarf",) else str(r[c]) == str(val))
        for c, val in f.items())]
    return np.array(v)


def main() -> None:
    rows = read_csv(HERE / "results" / "promotion.csv")
    L = ["# PROMOTION — full-tier confirmation (5 seeds, 100 epochs)", "",
         "Does the full tier uphold the spec-tier decisions of E1, E4, E5? Means over 5 seeds.", ""]

    # P1 premise
    L += ["## P1 — premise (E1) at full tier", "", "| dataset | plain | spline | gap | p |", "|---|---|---|---|---|"]
    wins = 0
    for ds in ["yeast", "scene", "emotions", "mediamill", "bibtex"]:
        pl = col(rows, dataset=ds, arm="plain", block="P1")
        sp = col(rows, dataset=ds, arm="spline", block="P1")
        gap = sp.mean() - pl.mean(); wins += gap >= 0
        L.append(f"| {ds} | {pl.mean():.4f} | {sp.mean():.4f} | {gap:+.4f} | {pb(sp - pl):.4f} |")
    L.append(f"\nspline >= plain on {wins}/5 (spec said 4/5).")

    # P2 curvature
    L += ["", "## P2 — curvature exploitation (E4) at full tier, mediamill", "",
          "| arm | setting | test | Δ vs base |", "|---|---|---|---|"]
    sp0 = col(rows, dataset="mediamill", arm="spline", block="P2", lambda_c=0.0)
    for lam in [0.0, 10.0, 30.0]:
        t = col(rows, dataset="mediamill", arm="spline", block="P2", lambda_c=lam)
        L.append(f"| spline | lambda={lam:g} | {t.mean():.4f} | {t.mean() - sp0.mean():+.4f} |")
    pl0 = col(rows, dataset="mediamill", arm="plain", block="P2", extra_wd=0.0)
    for d in [0.0, 3.0]:
        t = col(rows, dataset="mediamill", arm="plain", block="P2", extra_wd=d)
        L.append(f"| plain | extra_wd={d:g} | {t.mean():.4f} | {t.mean() - pl0.mean():+.4f} |")
    best_sp = max(col(rows, dataset="mediamill", arm="spline", block="P2", lambda_c=l).mean() for l in [0.0, 10.0, 30.0])
    best_pl = max(col(rows, dataset="mediamill", arm="plain", block="P2", extra_wd=d).mean() for d in [0.0, 3.0])
    L.append(f"\nbest spline system {best_sp:.4f} vs best plain system {best_pl:.4f} (gap {best_sp - best_pl:+.4f}).")

    # P3 corruption channels
    L += ["", "## P3 — corruption operator (E5 open question) at full tier, mediamill", "",
          "| arm | channel | test |", "|---|---|---|"]
    # NOTE: scarf runs carry the default mask_channel="input"; exclude them (scarf="0")
    # from the channel comparison or the input cell is contaminated with the scarf cell.
    sp_ch = {}
    for ch in ["input", "contribution", "resample"]:
        t = col(rows, dataset="mediamill", arm="spline", block="P3", mask_channel=ch, scarf="0")
        sp_ch[ch] = t.mean(); L.append(f"| spline | {ch} | {t.mean():.4f} |")
    pl_ch = {}
    for ch in ["input", "resample"]:
        t = col(rows, dataset="mediamill", arm="plain", block="P3", mask_channel=ch, scarf="0")
        pl_ch[ch] = t.mean(); L.append(f"| plain | {ch} | {t.mean():.4f} |")
    sks = col(rows, dataset="mediamill", arm="spline", block="P3", scarf="1")
    pks = col(rows, dataset="mediamill", arm="plain", block="P3", scarf="1")
    sp_spread = max(sp_ch.values()) - min(sp_ch.values())
    pl_spread = max(pl_ch.values()) - min(pl_ch.values())
    L += [f"| spline | scarf | {sks.mean():.4f} |", f"| plain | scarf | {pks.mean():.4f} |",
          "",
          f"channel spread: spline {sp_spread:.4f} vs plain {pl_spread:.4f} "
          f"(asymmetry {'CONFIRMED' if sp_spread > 2 * pl_spread else 'NOT confirmed'} at full tier).",
          f"SCARF gap spline-plain = {sks.mean() - pks.mean():+.4f} (p={pb(sks - pks):.4f}).",
          f"contribution-vs-input (the spec-tier M11 effect) = {sp_ch['contribution'] - sp_ch['input']:+.4f} "
          f"({'holds' if sp_ch['contribution'] - sp_ch['input'] > 0.003 else 'self-repaired/vanished'} at full tier)."]

    text = "\n".join(L) + "\n"
    (HERE / "PROMOTION.md").write_text(text, encoding="utf-8")
    print(text.encode("ascii", "replace").decode("ascii"))


if __name__ == "__main__":
    main()
