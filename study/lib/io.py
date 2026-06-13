"""Tiny IO helpers: CSV checkpointing + paired seed bootstrap (re-exported)."""
from __future__ import annotations
import csv
from pathlib import Path
from src.experiments.stats import paired_seed_bootstrap_p  # noqa: F401

def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))
