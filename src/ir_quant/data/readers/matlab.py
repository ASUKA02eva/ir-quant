from typing import Optional

import numpy as np


class MatlabReadError(ValueError):
    """MATLAB dataset 结构不符合预期。"""


def _unwrap_singleton(value):
    """逐层拆开 1x1 的 object 数组，直到取到真正的 ndarray。"""
    while (
        isinstance(value, np.ndarray)
        and value.dtype == object
        and value.size == 1
    ):
        value = value.reshape(-1)[0]
    return value


def _extract_mat_dataset(
    mat_var: np.ndarray, context: str = "MATLAB dataset"
) -> np.ndarray:
    """
    从 scipy 读取的 MATLAB dataset 对象中提取数值矩阵。
    dataset 对象的真实矩阵在 .data 字段里，且外面可能还套着 1x1 object 数组。
    """
    value = mat_var
    for _ in range(6):
        if (
            isinstance(value, np.ndarray)
            and value.dtype.names
            and "data" in value.dtype.names
        ):
            value = value["data"]
        elif (
            isinstance(value, np.ndarray)
            and value.dtype == object
            and value.size == 1
        ):
            value = value.reshape(-1)[0]
        else:
            break

    value = np.asarray(value)
    if value.dtype == object:
        if value.size == 0:
            raise MatlabReadError(f"{context}: 没有可用的数据矩阵")
        value = np.asarray(value.reshape(-1)[0])

    try:
        return value.astype(np.float32)
    except (TypeError, ValueError) as exc:
        raise MatlabReadError(
            f"{context}: 无法转换为数值矩阵，实际 dtype={value.dtype}"
        ) from exc


def _extract_mat_meta(
    mat_var: np.ndarray,
    field: str,
    context: str = "MATLAB metadata",
) -> Optional[np.ndarray]:
    """
    提取 MATLAB dataset 的元数据字段（波长轴、标签名等）。
    label / axisscale 是 2x2 的 cell，里面既有空单元，也有真正的轴或标签数组，
    这里取其中非空且元素最多的那个。
    """
    if not isinstance(mat_var, np.ndarray) or not mat_var.dtype.names:
        raise MatlabReadError(f"{context}: 不是 MATLAB dataset 结构")

    if field not in mat_var.dtype.names:
        raise MatlabReadError(
            f"{context}: 缺少字段 {field!r}，"
            f"可用字段为 {list(mat_var.dtype.names)}"
        )

    value = _unwrap_singleton(mat_var[field])
    if not isinstance(value, np.ndarray):
        return np.asarray(value)
    if value.dtype != object:
        return value

    candidates = []
    for item in value.ravel():
        item = _unwrap_singleton(item)
        if isinstance(item, np.ndarray):
            if item.size == 0:
                continue
            if item.dtype.kind in "US" and all(
                str(x).strip() == "" for x in item.ravel()
            ):
                continue
            candidates.append(item)
        elif isinstance(item, str) and item.strip():
            candidates.append(np.asarray(item))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item.size)


def _extract_mat_axis(
    mat_var: np.ndarray,
    field: str,
    context: str = "MATLAB axis",
) -> np.ndarray:
    """提取一维坐标轴；字段缺失或为空时返回空数组。"""
    value = _extract_mat_meta(mat_var, field, context)
    if value is None:
        return np.array([])
    return np.asarray(value).flatten()
