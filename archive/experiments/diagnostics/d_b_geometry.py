"""D-B (free): compare K0 vs M0 representation geometry from existing SCONE artifacts.

K0 = KAN+LN NT-Xent (sweep_h2 rows with lambda_c=0; geometry inline in h2.csv).
M0 = MLP+LN NT-Xent (sweep_h3 rows with delta_wd=0; alignment/uniformity joined from
each run's checkpoints/<run_name>/metrics.json).

Question: WHAT differs about the KAN representation where it wins (mediamill/bibtex)?
alignment (lower = views closer), uniformity (lower = more uniform), effective_rank.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

SCONE = Path(__file__).resolve().parents[2] / "results" / "scone_repo"
OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "diagnostics" / "d_b_out"


def rows_from(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    k0 = [r for r in rows_from(SCONE / "runs/results/sweep_h2/h2.csv") if float(r["lambda_c"]) == 0.0]
    m0 = [r for r in rows_from(SCONE / "runs/results/sweep_h3/h3.csv") if float(r["delta_wd"]) == 0.0]
    for r in m0:
        mj = json.loads((SCONE / "runs/checkpoints" / r["run_name"] / "metrics.json").read_text(encoding="utf-8"))
        r["alignment"], r["uniformity"] = mj["alignment"], mj["uniformity"]

    datasets = ["yeast", "scene", "emotions", "mediamill", "bibtex"]
    out_rows = []
    hdr = f"{'dataset':<10} {'arm':<4} {'test_auroc':>10} {'align':>8} {'unif':>8} {'effrank':>8}"
    print(hdr + "\n" + "-" * len(hdr))
    for d in datasets:
        for arm, rows in (("K0", k0), ("M0", m0)):
            rs = [r for r in rows if r["dataset"] == d]
            agg = {
                "dataset": d, "arm": arm, "n": len(rs),
                "test_auroc": mean(float(r["test_macro_auroc"]) for r in rs),
                "alignment": mean(float(r["alignment"]) for r in rs),
                "uniformity": mean(float(r["uniformity"]) for r in rs),
                "effective_rank": mean(float(r["effective_rank"]) for r in rs),
            }
            out_rows.append(agg)
            print(f"{d:<10} {arm:<4} {agg['test_auroc']:>10.4f} {agg['alignment']:>8.4f} "
                  f"{agg['uniformity']:>8.4f} {agg['effective_rank']:>8.2f}")
    with open(OUT / "d_b.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"\nwrote {OUT / 'd_b.csv'}")


if __name__ == "__main__":
    main()
