"""LibSVM/OpenML mirror loaders + label-less-row parser.

Raw format assumptions (commented per Stage-1 prompt):
- LibSVM multi-label line: "l1,l2,... idx:val idx:val ..." with 1-based feature indices
  and integer labels. yeast/scene/mediamill ship as train+test pairs which we CONCATENATE
  (split.py re-splits); bibtex is a single file.
- mediamill contains rows with an EMPTY label field (KPCL D1.2): the first token is then
  'idx:val' — detected by ':' membership — and the row is parsed as ZERO-LABEL.
- emotions comes from OpenML data_id=40589 (the scikit-multilearn download server is
  dead — KPCL D1.1): 72 numeric features, 6 binary label columns as the default target.
- Downloads are cached under data/ and never re-fetched if present.
"""
from __future__ import annotations

import bz2
from pathlib import Path

import numpy as np
import requests

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_LIBSVM_BASE = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multilabel/"
_LIBSVM_FILES = {
    "yeast": ["yeast_train.svm.bz2", "yeast_test.svm.bz2"],
    "scene": ["scene_train.bz2", "scene_test.bz2"],
    "mediamill": ["mediamill/train-exp1.svm.bz2", "mediamill/test-exp1.svm.bz2"],
    "bibtex": ["bibtex.bz2"],
}
_OPENML_EMOTIONS_ID = 40589
VALID_NAMES = sorted([*_LIBSVM_FILES, "emotions"])


def _download(rel: str) -> Path:
    """Fetch one LibSVM mirror file into data/raw/ (cached); raise on HTTP failure (R9)."""
    out = DATA_DIR / "raw" / rel.replace("/", "_")
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(_LIBSVM_BASE + rel, timeout=300)
    resp.raise_for_status()
    out.write_bytes(resp.content)
    return out


def parse_libsvm_multilabel(lines) -> tuple[list[dict[int, float]], list[tuple[int, ...]]]:
    """Parse multi-label svmlight lines -> (feature dicts, label tuples).

    A row whose FIRST token contains ':' has an empty label field -> zero labels (D1.2).
    """
    feats: list[dict[int, float]] = []
    labels: list[tuple[int, ...]] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        tokens = line.split()
        if ":" in tokens[0]:  # leading 'idx:val' -> empty label field (mediamill)
            row_labels: tuple[int, ...] = ()
            feat_tokens = tokens
        else:
            row_labels = tuple(int(tok) for tok in tokens[0].split(",") if tok != "")
            feat_tokens = tokens[1:]
        row: dict[int, float] = {}
        for tok in feat_tokens:
            idx, val = tok.split(":")
            row[int(idx)] = float(val)
        feats.append(row)
        labels.append(row_labels)
    return feats, labels


def densify(feats: list[dict[int, float]], labels: list[tuple[int, ...]]):
    """Dense float32 X (n, d) + binary float32 Y (n, L) from parsed rows.

    Feature indices are assumed 1-based (asserted); label columns are the sorted unique
    observed labels, so L is computed FROM THE DATA (the H5 mechanism variable).
    """
    n = len(feats)
    occupied = [r for r in feats if r]
    min_idx = min(min(r) for r in occupied)
    max_idx = max(max(r) for r in occupied)
    if min_idx < 1:
        raise ValueError(f"Expected 1-based LibSVM feature indices, found index {min_idx}")
    X = np.zeros((n, max_idx), dtype=np.float32)
    for i, row in enumerate(feats):
        for j, v in row.items():
            X[i, j - 1] = v
    uniq = sorted({lab for row in labels for lab in row})
    col = {lab: c for c, lab in enumerate(uniq)}
    Y = np.zeros((n, len(uniq)), dtype=np.float32)
    for i, row in enumerate(labels):
        for lab in row:
            Y[i, col[lab]] = 1.0
    return X, Y


def _load_emotions():
    """OpenML emotions (data_id=40589): 72 features + 6 binary label target columns."""
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(
        data_id=_OPENML_EMOTIONS_ID,
        as_frame=True,
        data_home=str(DATA_DIR / "openml"),
        parser="auto",
    )
    X = bunch.data.to_numpy(dtype=np.float32)
    target = bunch.target
    if target is None or target.ndim != 2 or target.shape[1] != 6:
        raise ValueError(
            f"OpenML id={_OPENML_EMOTIONS_ID} target malformed: expected 6 label columns, "
            f"got {None if target is None else target.shape} (R9)"
        )
    Y = np.zeros(target.shape, dtype=np.float32)
    for c, colname in enumerate(target.columns):
        vals = target[colname].astype(str).str.upper()
        Y[:, c] = vals.isin(["TRUE", "1", "1.0"]).to_numpy()
    return X, Y


def load_dataset(name: str):
    """Factory keyed by cfg.data.name -> (X float32 (n,d), Y float32 binary (n,L))."""
    if name not in VALID_NAMES:
        raise ValueError(f"Unknown dataset '{name}'. Valid names: {VALID_NAMES} (R9)")
    if name == "emotions":
        return _load_emotions()
    feats: list[dict[int, float]] = []
    labels: list[tuple[int, ...]] = []
    for rel in _LIBSVM_FILES[name]:
        path = _download(rel)
        with bz2.open(path, "rt") as fh:
            f, lab = parse_libsvm_multilabel(fh)
        feats.extend(f)
        labels.extend(lab)
    return densify(feats, labels)
