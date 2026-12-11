import numpy as np
import pytest

from ir_quant.data.readers.matlab import (
    MatlabReadError,
    _extract_mat_axis,
    _extract_mat_dataset,
    _extract_mat_meta,
)


def make_dataset(data, **fields):
    """构造简化版 MATLAB dataset：1x1 struct，data 字段存数值矩阵。"""
    dtype = np.dtype([("data", "O")] + [(name, "O") for name in fields])
    record = np.empty(1, dtype=dtype)
    record[0]["data"] = np.asarray(data)
    for name, value in fields.items():
        record[0][name] = value
    return record.reshape(1, 1)


def test_extract_dataset_unwraps_nested_object():
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    wrapped = np.empty((1, 1), dtype=object)
    wrapped[0, 0] = values
    dataset = make_dataset(wrapped)

    result = _extract_mat_dataset(dataset, "test/data")

    assert result.dtype == np.float32
    np.testing.assert_allclose(result, values)


def test_extract_dataset_rejects_non_numeric_data():
    wrapped = np.empty((1, 1), dtype=object)
    wrapped[0, 0] = "not-a-matrix"

    with pytest.raises(MatlabReadError, match="无法转换为数值矩阵"):
        _extract_mat_dataset(make_dataset(wrapped), "test/data")


def test_extract_meta_requires_dataset_structure():
    with pytest.raises(MatlabReadError, match="不是 MATLAB dataset 结构"):
        _extract_mat_meta(np.zeros(3), "label")


def test_extract_meta_reports_missing_field():
    dataset = make_dataset([[1.0, 2.0]])

    with pytest.raises(MatlabReadError, match="缺少字段"):
        _extract_mat_meta(dataset, "label", "test/label")


def test_extract_meta_returns_none_for_empty_candidates():
    empty_candidates = np.empty((1, 2), dtype=object)
    empty_candidates[0, 0] = np.array([], dtype=float)
    empty_candidates[0, 1] = np.array([], dtype=float)
    dataset = make_dataset([[1.0, 2.0]], axisscale=empty_candidates)

    assert _extract_mat_meta(dataset, "axisscale") is None


def test_extract_meta_picks_largest_candidate():
    empty = np.array([], dtype=float)
    labels = np.array(["protein", "moisture"])
    candidates = np.empty((1, 2), dtype=object)
    candidates[0, 0] = empty
    candidates[0, 1] = labels
    dataset = make_dataset([[1.0, 2.0]], label=candidates)

    result = _extract_mat_meta(dataset, "label")

    np.testing.assert_array_equal(result, labels)


def test_extract_axis_flattens_and_defaults_to_empty():
    axis = np.array([[400.0, 401.0, 402.0]])
    dataset = make_dataset([[1.0, 2.0, 3.0]], axisscale=axis)

    np.testing.assert_allclose(
        _extract_mat_axis(dataset, "axisscale"), [400.0, 401.0, 402.0]
    )

    empty = np.empty((1, 1), dtype=object)
    empty[0, 0] = np.array([], dtype=float)
    empty_dataset = make_dataset([[1.0, 2.0]], axisscale=empty)

    result = _extract_mat_axis(empty_dataset, "axisscale")
    assert result.size == 0
