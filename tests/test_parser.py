"""Stage 1: label-less mediamill-style rows parse as zero-label, not crash (D1.2)."""
import numpy as np

from src.data_preprocess.datasets import densify, parse_libsvm_multilabel

LINES = [
    "1,3 1:0.5 4:1.0",   # two labels
    "2:0.25 3:0.5",      # EMPTY label field: leading 'idx:val' token (mediamill D1.2)
    "2 1:1.0",           # single label
]


def test_labelless_row_parses_as_zero_label():
    feats, labels = parse_libsvm_multilabel(LINES)
    assert len(feats) == 3
    assert labels[0] == (1, 3)
    assert labels[1] == ()  # the label-less row
    assert labels[2] == (2,)
    assert feats[1] == {2: 0.25, 3: 0.5}


def test_densify_shapes_and_zero_label_row():
    feats, labels = parse_libsvm_multilabel(LINES)
    X, Y = densify(feats, labels)
    assert X.shape == (3, 4) and X.dtype == np.float32  # max feature index 4, 1-based
    assert Y.shape == (3, 3) and Y.dtype == np.float32  # observed labels {1, 2, 3}
    assert Y[1].sum() == 0.0  # zero-label row stays all-zero
    assert X[0, 0] == 0.5 and X[0, 3] == 1.0
    np.testing.assert_array_equal(Y[0], [1.0, 0.0, 1.0])


def test_zero_based_index_raises():
    feats, labels = parse_libsvm_multilabel(["1 0:0.5 2:1.0"])
    try:
        densify(feats, labels)
    except ValueError as e:
        assert "1-based" in str(e)
    else:
        raise AssertionError("0-based feature index must raise (R9)")
