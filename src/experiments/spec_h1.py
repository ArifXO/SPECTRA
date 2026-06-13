"""SPEC H1 — DECISIVE recovery gate: scone(lambda=0) must reproduce the nt_xent baseline
probe to 1e-6 with identical RNG consumption (extra draws at lambda=0 ARE a finding to
fix), then one lambda_c=1e-2 run confirms L_curv decreases and the loss stays finite."""
from __future__ import annotations

import csv

import pandas as pd
from omegaconf import OmegaConf

from src.experiments.runner import run_one_seed
from src.utils.artifacts import RESULTS, write_verdict

OUT = RESULTS / "spec_h1"
TOL = 1e-6
LAMBDA_C_PROBE = 1e-2


def run(cfg) -> None:
    OUT.mkdir(parents=True, exist_ok=True)  # before the first CSV (pitfall 7)
    dataset, seed = cfg.experiment.datasets[0], cfg.run.seeds[0]

    arms = []
    for arm_name, loss_overrides in (
        ("nt_xent", {"name": "nt_xent", "temperature": 0.5}),
        ("scone_lambda0", {"name": "scone", "temperature": 0.5, "lambda_c": 0.0, "lambda_f": 0.0}),
        ("scone_c1e-2", {"name": "scone", "temperature": 0.5, "lambda_c": LAMBDA_C_PROBE, "lambda_f": 0.0}),
    ):
        # replace the loss node wholesale (struct mode forbids merging new keys)
        run_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        run_cfg.loss = OmegaConf.create(loss_overrides)
        print(f"[spec_h1] {dataset} seed={seed} arm={arm_name} ...", flush=True)
        metrics = run_one_seed(run_cfg, dataset, seed, "kan")
        metrics["arm"] = arm_name
        arms.append(metrics)
        with open(OUT / "h1.csv", "w", newline="", encoding="utf-8") as fh:
            fields = ["arm", "dataset", "seed", "val_macro_auroc", "test_macro_auroc", "run_name"]
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(arms)

    base, recov, curv_run = arms
    d_val = abs(base["val_macro_auroc"] - recov["val_macro_auroc"])
    d_test = abs(base["test_macro_auroc"] - recov["test_macro_auroc"])
    recovery_ok = d_val <= TOL and d_test <= TOL

    comps = pd.read_csv(RESULTS / curv_run["run_name"] / "loss_components.csv")
    curv_first = float(comps["curv_component"].iloc[0])
    curv_last = float(comps["curv_component"].iloc[-1])
    finite = bool(comps[["loss", "curv_component"]].notna().all().all())
    curv_ok = finite and curv_last < curv_first

    passed = recovery_ok and curv_ok
    lines = [
        "# H1 verdict — lambda=0 recovery (SPEC IS DECISIVE)",
        "",
        f"Dataset {base['dataset']}, seed {base['seed']}, {cfg.run.epochs} epochs, GPU.",
        "",
        f"- nt_xent        probe: val={base['val_macro_auroc']:.8f} test={base['test_macro_auroc']:.8f}",
        f"- scone(lambda=0) probe: val={recov['val_macro_auroc']:.8f} test={recov['test_macro_auroc']:.8f}",
        f"- |delta| val={d_val:.3e} test={d_test:.3e} (tolerance {TOL:.0e}, identical RNG contract)"
        f" -> {'OK' if recovery_ok else 'FAIL'}",
        "",
        f"- scone(lambda_c={LAMBDA_C_PROBE}) run {curv_run['run_name']}: loss finite={finite}, "
        f"L_curv epoch0={curv_first:.6g} -> last={curv_last:.6g} "
        f"({'decreasing OK' if curv_last < curv_first else 'NOT decreasing — FAIL'})",
        "",
        f"## VERDICT: {'PASS — the lambda=0 floor is exactly in place' if passed else 'FAIL — implementation bug; nothing proceeds (Playbook)'}",
    ]
    write_verdict(OUT / "h1_verdict.md", "\n".join(lines) + "\n")
