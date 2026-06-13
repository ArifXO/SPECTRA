"""Full-tier dissection analysis (run after run.py completes).

Merges the new full-tier cells (study/E_fulltier/results/fulltier.csv: basis on all nine
datasets + plain/spline on the four E6 datasets) with the existing full-tier plain/spline on
the five core datasets (study/E_promotion/results/promotion.csv, block P1). Produces, all at
full tier (100 ep, 5 seeds):
  - premise (plain vs spline) on all nine datasets, with paired-bootstrap p;
  - interface share (basis) on all nine datasets;
  - Spearman(label count, spline-plain gap);
  - geometry (alignment / uniformity / effective rank) by arm.

Writes study/E_fulltier/FULLTIER_SUMMARY.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from study.lib.io import paired_seed_bootstrap_p as pb

HERE = Path(__file__).resolve().parent
SEEDS = [42, 1337, 2024, 7, 9001]
DATASETS = ["image", "scene", "emotions", "yeast", "birds", "enron", "mediamill", "bibtex", "delicious"]
LABELS = {"image": 5, "scene": 6, "emotions": 6, "yeast": 14, "birds": 19, "enron": 53,
          "mediamill": 101, "bibtex": 159, "delicious": 983}
FTYPE = {"image": "cont", "scene": "cont", "emotions": "cont", "yeast": "cont", "birds": "cont",
         "enron": "bin", "mediamill": "cont", "bibtex": "bin", "delicious": "bin"}
import csv


def read_clean(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return [{(k.strip() if k else k): (v.strip() if isinstance(v, str) else v)
                 for k, v in r.items()} for r in csv.DictReader(fh) if (r.get("dataset") or r.get("dataset  "))]


def main() -> None:
    ft = read_clean(HERE.parent / "E_fulltier" / "results" / "fulltier.csv")
    p1 = [r for r in read_clean(HERE.parent / "E_promotion" / "results" / "promotion.csv")
          if r.get("block") == "P1"]
    pool = ft + p1

    def arr(ds, arm, key="test_macro_auroc"):
        v = {int(r["seed"]): float(r[key]) for r in pool if r["dataset"] == ds and r["arm"] == arm
             and not r.get("block", "").startswith("P2") and not r.get("block", "").startswith("P3")}
        return np.array([v[s] for s in SEEDS]) if set(v) >= set(SEEDS) else None

    L = ["# FULLTIER_SUMMARY — full-tier dissection (100 epochs, 5 seeds)", "",
         "Merged from E_fulltier/results/fulltier.csv (basis on all; plain/spline on E6) and",
         "E_promotion P1 (plain/spline on the five core datasets).", ""]

    # premise + interface share
    L += ["## Premise + interface share (sorted by label count)", "",
          "| dataset | L | type | plain | basis | spline | gap | p | interface share |",
          "|---|---|---|---|---|---|---|---|---|"]
    gaps = {}
    for ds in DATASETS:
        pl, ba, sp = arr(ds, "plain"), arr(ds, "basis"), arr(ds, "spline")
        if pl is None or sp is None:
            L.append(f"| {ds} | {LABELS[ds]} | {FTYPE[ds]} | MISSING |"); continue
        gap = sp.mean() - pl.mean(); gaps[ds] = gap
        share = (ba.mean() - pl.mean()) / gap if (ba is not None and abs(gap) > 1e-4) else float("nan")
        bah = f"{ba.mean():.4f}" if ba is not None else "—"
        L.append(f"| {ds} | {LABELS[ds]} | {FTYPE[ds]} | {pl.mean():.4f} | {bah} | {sp.mean():.4f} "
                 f"| {gap:+.4f} | {pb(sp - pl):.4f} | {share:+.2f} |")

    names = [d for d in DATASETS if d in gaps]
    rho, pv = spearmanr([LABELS[n] for n in names], [gaps[n] for n in names])
    wins = sum(gaps[d] >= 0 for d in names)
    L += ["", f"spline >= plain on {wins}/{len(names)} datasets (full tier).",
          f"Spearman(label count, gap) = {rho:.3f}, p = {pv:.4f} (n={len(names)}).", ""]

    # geometry
    L += ["## Geometry by arm (full tier)", "",
          "| dataset | align p/b/s | uniformity p/b/s | eff.rank p/b/s |", "|---|---|---|---|"]
    for ds in DATASETS:
        def g(arm, k):
            a = arr(ds, arm, k); return a.mean() if a is not None else float("nan")
        L.append(f"| {ds} | {g('plain','alignment'):.3f}/{g('basis','alignment'):.3f}/{g('spline','alignment'):.3f} "
                 f"| {g('plain','uniformity'):.2f}/{g('basis','uniformity'):.2f}/{g('spline','uniformity'):.2f} "
                 f"| {g('plain','effective_rank'):.1f}/{g('basis','effective_rank'):.1f}/{g('spline','effective_rank'):.1f} |")

    text = "\n".join(L) + "\n"
    (HERE / "FULLTIER_SUMMARY.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
