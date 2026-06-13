"""run_name ts+uuid, R8 artifact saving, utf-8 verdicts, mkdir-first (pitfall 7)."""
from __future__ import annotations

import json
import subprocess
import time
import uuid
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = REPO_ROOT / "runs" / "checkpoints"
RESULTS = REPO_ROOT / "runs" / "results"


def new_run_name(prefix: str) -> str:
    """<prefix>_<timestamp>_<uuid8>; never derived from user input."""
    return f"{prefix}_{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:8]}"


def git_info() -> str:
    """Commit hash + dirty flag; states plainly when there is no repo (result_report rule)."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        return f"commit: {commit}\ndirty: {'yes' if dirty else 'no'}\n"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "no git repo / commit hash unavailable\n"


def save_run_artifacts(
    run_name: str,
    resolved_cfg_yaml: str,
    model: torch.nn.Module,
    metrics: dict,
    param_count_text: str,
    prevalence: dict,
) -> Path:
    """R8 set under runs/checkpoints/<run_name>/ (mkdir first). Returns the dir."""
    out = CHECKPOINTS / run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(resolved_cfg_yaml, encoding="utf-8")
    torch.save(model.state_dict(), out / "model.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "param_count.txt").write_text(param_count_text, encoding="utf-8")
    (out / "git_info.txt").write_text(git_info(), encoding="utf-8")
    (out / "prevalence.json").write_text(json.dumps(prevalence, indent=2), encoding="utf-8")
    return out


def results_dir(run_name: str) -> Path:
    """runs/results/<run_name>/, created BEFORE the first CSV write (pitfall 7)."""
    out = RESULTS / run_name
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_verdict(path: Path, text: str) -> None:
    """Verdict files are ALWAYS utf-8 (the cp1252 'Δ' crash, twice recorded)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text.encode("ascii", errors="replace").decode("ascii"))  # console: ascii-replace
