"""Stage 10 driver: tables + figures + pre-registration appendix -> runs/results/artifacts/.

Only committed CSV numbers; no fabrication. Narrative order (per Playbook): provenance ->
H0 replication -> same-encoder H2 -> moat interaction H3 -> mechanism H5b. KPCL's null
and SPLICE's nulls are part of the story — they are why each SCONE design choice exists.

Run: python -m src.experiments.make_artifacts
"""
from __future__ import annotations

import re
from pathlib import Path

from src.experiments import artifacts_figures as figs
from src.experiments import artifacts_tables as tabs
from src.utils.artifacts import RESULTS, write_verdict

OUT = RESULTS / "artifacts"
REPO = Path(__file__).resolve().parents[2]

# commit per gate as recorded in result_report.md (the source of truth)
GATE_COMMITS = {
    "H0": ("PASS (4/5, pattern replicates)", "d4af739"),
    "H1": ("PASS (recovery exact, delta 0.0)", "346e998"),
    "H2": ("PASS (3/5, mean +0.00248, p<0.05 on 3)", "a0593bf"),
    "H3": ("FAIL (reframe: regularizer; H2 stands)", "e307e52"),
    "H4": ("PASS (5/5 hold floor; mediamill +0.0043)", "e307e52"),
    "H5": ("FAIL both (reframe: general gain; no additive composition)", "e307e52+"),
}


def _prereg_appendix() -> str:
    claude_md = (REPO / "CLAUDE.md").read_text(encoding="utf-8")
    gates = re.search(
        r"## Hypothesis Gates.*?(?=### Smoke vs Spec vs Full)", claude_md, re.DOTALL
    ).group(0)
    lines = [
        "# Pre-registration appendix",
        "",
        "## Gates exactly as committed in CLAUDE.md (commit 37ab2a5, before any run)",
        "", "```", gates.strip(), "```", "",
        "## Verdicts and commits (as recorded in result_report.md)",
        "", "| gate | verdict | commit |", "|---|---|---|",
    ]
    for g, (v, c) in GATE_COMMITS.items():
        lines.append(f"| {g} | {v} | {c} |")
    h5_verdict = RESULTS / "sweep_h5" / "verdict.md"
    if h5_verdict.exists():
        lines += ["", "## H5 verdict (verbatim)", "", h5_verdict.read_text(encoding="utf-8")]
    lines += [
        "",
        "## Selected hyperparameters and label counts",
        "",
        "lambda_c*/lambda_f*/delta_wd* per dataset: see the H2/H3/H4 tables (recomputed",
        "deterministically from the committed CSVs via the registered select_lambda rule).",
        "Per-dataset label counts L (from the loaders, data/prevalence/*.json):",
        "yeast 14, scene 6, emotions 6, mediamill 101, bibtex 159.",
        "Seeds: spec H0 [42,1337,2024]; full sweeps [42,1337,2024,7,9001].",
    ]
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "table_h0_replication.tex").write_text(tabs.h0_table() + "\n", encoding="utf-8")
    (OUT / "table_h2_same_encoder.tex").write_text(tabs.h2_table() + "\n", encoding="utf-8")
    (OUT / "table_h3_interaction.tex").write_text(tabs.h3_table() + "\n", encoding="utf-8")
    (OUT / "table_h4_per_feature.tex").write_text(tabs.h4_table() + "\n", encoding="utf-8")
    figs.gain_vs_label_count(OUT)
    figs.effrank_deltas(OUT)
    figs.lambda_val_curves(OUT)
    figs.h3_four_arm_bars(OUT)
    write_verdict(OUT / "prereg_appendix.md", _prereg_appendix())
    print(f"artifacts written to {OUT}")


if __name__ == "__main__":
    main()
