"""Dataset loaders for the study — multi-label tabular, all free/public.

Core five resolve through the repo's validated LIBSVM/OpenML loaders; two extra
high-label sets (enron, delicious) and two continuous controls (birds, image) are added
for the generalization step. Everything returns (X float32 (n,d), Y float32 binary (n,L))
and caches under the repo `data/` directory.
"""
from __future__ import annotations

import bz2
from pathlib import Path

import numpy as np
import requests

from src.data_preprocess.datasets import densify, load_dataset, parse_libsvm_multilabel

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
_LIBSVM = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multilabel/"

CORE = ["yeast", "scene", "emotions", "mediamill", "bibtex"]
EXTRA_HIGH_L = ["enron", "delicious"]
CONTINUOUS_CTRL = ["birds", "image"]
OPENML_IDS = {"birds": 40588, "enron": 40590, "image": 40592}
N_LABELS = {"birds": 19, "enron": 53, "image": 5, "delicious": 983}


def _openml(name: str) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import fetch_openml

    b = fetch_openml(data_id=OPENML_IDS[name], as_frame=True, data_home=str(DATA / "openml"), parser="auto")
    Xdf, target = b.data, b.target
    if target is None or getattr(target, "ndim", 1) != 2 or target.shape[1] != N_LABELS[name]:
        raise ValueError(f"OpenML {name}: malformed target {None if target is None else target.shape}")
    X = Xdf.apply(lambda c: c.astype("category").cat.codes if c.dtype == object else c).to_numpy(dtype=np.float32)
    Y = np.zeros(target.shape, dtype=np.float32)
    for c, col in enumerate(target.columns):
        Y[:, c] = target[col].astype(str).str.upper().isin(["TRUE", "1", "1.0", "YES"]).to_numpy()
    return X, Y


def _delicious() -> tuple[np.ndarray, np.ndarray]:
    out = DATA / "raw" / "delicious.bz2"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(_LIBSVM + "delicious.bz2", timeout=600)
        r.raise_for_status()
        out.write_bytes(r.content)
    with bz2.open(out, "rt") as fh:
        feats, labels = parse_libsvm_multilabel(fh)
    return densify(feats, labels)


def load(name: str) -> tuple[np.ndarray, np.ndarray]:
    if name in CORE:
        return load_dataset(name)
    if name == "delicious":
        return _delicious()
    if name in OPENML_IDS:
        return _openml(name)
    raise ValueError(f"unknown dataset '{name}'")
