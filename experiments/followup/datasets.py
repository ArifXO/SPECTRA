"""New-dataset loaders for the STRATA follow-up (OpenML Mulan mirrors + LIBSVM).

Candidates (why):
  CAL500    continuous audio features, L=174 (high-L like mediamill, but tiny rows --
            also a deliberate stress test for the 1-SE selection rule)        [OpenML]
  birds     continuous audio features, L=19, 645 rows                          [OpenML]
  image     continuous color features, L=5, 2000 rows (low-L control)          [OpenML]
  enron     binary text features D=1001, L=53 (interface candidate)            [OpenML]
  delicious binary text features D=500, L=983, 16k rows (interface, high-L)    [LIBSVM]

Loaders return (X float32 (n,d), Y float32 binary (n,L)) like SCONE's load_dataset.
Cache under New folder/data/. OpenML ids resolved by name via the OpenML list API and
pinned here after first verification.
"""
from __future__ import annotations

import bz2
from pathlib import Path

import numpy as np
import requests

from src.data_preprocess.datasets import densify, parse_libsvm_multilabel  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data"
_LIBSVM_BASE = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multilabel/"

# OpenML data ids (resolved via /api/v1/json/data/list/data_name/<name>, then pinned)
OPENML_IDS: dict[str, int] = {
    "birds": 40588,
    "enron": 40590,
    "image": 40592,
    # "CAL500": resolved at runtime on first use (id varies across uploads)
}
N_LABELS_EXPECTED = {"birds": 19, "enron": 53, "image": 5, "CAL500": 174, "delicious": 983}


def _openml_id_by_name(name: str) -> int:
    url = f"https://www.openml.org/api/v1/json/data/list/data_name/{name}/status/active"
    js = requests.get(url, timeout=120).json()
    cands = js["data"]["dataset"]
    if isinstance(cands, dict):
        cands = [cands]
    # prefer the earliest active upload (Mulan block); report all for the record
    cands = sorted(cands, key=lambda d: int(d["did"]))
    print(f"[openml] '{name}' candidates: {[(d['did'], d['name']) for d in cands][:6]}")
    return int(cands[0]["did"])


def _load_openml_multilabel(name: str, n_labels: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import fetch_openml

    did = OPENML_IDS.get(name) or _openml_id_by_name(name)
    bunch = fetch_openml(data_id=did, as_frame=True, data_home=str(DATA / "openml"), parser="auto")
    Xdf, target = bunch.data, bunch.target
    if target is None or getattr(target, "ndim", 1) != 2:
        # labels may be inside .data: take the n_labels binary-ish trailing columns? refuse.
        raise ValueError(
            f"OpenML {name} (id {did}): expected a multi-column target, got "
            f"{None if target is None else target.shape}. Inspect and pin a better id (R9)."
        )
    if target.shape[1] != n_labels:
        raise ValueError(f"OpenML {name} (id {did}): {target.shape[1]} label cols, expected {n_labels} (R9)")
    # non-numeric feature columns (rare in these sets) are coerced; failures raise
    X = Xdf.apply(lambda c: c.astype("category").cat.codes if c.dtype == object else c)
    X = X.to_numpy(dtype=np.float32)
    Y = np.zeros(target.shape, dtype=np.float32)
    for c, col in enumerate(target.columns):
        vals = target[col].astype(str).str.upper()
        Y[:, c] = vals.isin(["TRUE", "1", "1.0", "YES"]).to_numpy()
    return X, Y


def _load_delicious() -> tuple[np.ndarray, np.ndarray]:
    out_files = []
    for rel in ("delicious.bz2",):
        out = DATA / "raw" / rel.replace("/", "_")
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            resp = requests.get(_LIBSVM_BASE + rel, timeout=600)
            resp.raise_for_status()
            out.write_bytes(resp.content)
        out_files.append(out)
    feats, labels = [], []
    for path in out_files:
        with bz2.open(path, "rt") as fh:
            f, lab = parse_libsvm_multilabel(fh)
        feats.extend(f)
        labels.extend(lab)
    return densify(feats, labels)


def load_new_dataset(name: str) -> tuple[np.ndarray, np.ndarray]:
    if name == "delicious":
        X, Y = _load_delicious()
    elif name in ("birds", "enron", "image", "CAL500"):
        X, Y = _load_openml_multilabel(name, N_LABELS_EXPECTED[name])
    else:
        raise ValueError(f"unknown new dataset '{name}' (R9)")
    exp = N_LABELS_EXPECTED[name]
    if Y.shape[1] != exp:
        raise ValueError(f"{name}: L={Y.shape[1]} != expected {exp} (R9)")
    return X, Y
