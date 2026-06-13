"""Final escape-hatch control: BE-MLP + extended weight decay on mediamill.

The assembled moat claim says the mediamill advantage needs DEPTH-BUILT invariance that
no MLP system reaches. The strongest MLP system not yet tested: spline interface
(BE-MLP) + tuned extra weight decay. If BE+WD still loses to the KAN systems, every
MLP-side combination (M0, M+WD, BE, BE+WD) has been tried and lost.

Arms: BE-MLP with extra_wd in {0, 1, 3} (0-cell re-run for protocol identity), 2 seeds,
25 ep. References at this protocol: KAN zero+l30 test 0.7989 (m11_confirm), KAN K0
0.7815, MLP+WD@1 (full-tier 100ep was 0.7627; spec-tier MLP ~0.762-0.765 from D-C).

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p6/spec_bewd_control.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

from experiments.dissection.runner import checkpoint_csv, load_data, run_one  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "bewd_control"
SEEDS = [42, 1337]
DELTAS = [0.0, 1.0, 3.0]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    data = load_data("mediamill", device)
    rows = []
    for delta in DELTAS:
        for seed in SEEDS:
            row = run_one("mediamill", seed, "bemlp", 25, device, extra_wd=delta, data=data)
            print(f"[bewd] delta={delta:g} s{seed} val={row['val_macro_auroc']:.4f} "
                  f"test={row['test_macro_auroc']:.4f} align={row['alignment']:.4f}", flush=True)
            rows.append(row)
            checkpoint_csv(OUT / "bewd.csv", rows)
    print(f"wrote {OUT / 'bewd.csv'}")


if __name__ == "__main__":
    main()
