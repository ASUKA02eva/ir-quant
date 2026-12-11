from typing import Dict, Optional, Tuple

import numpy as np
from scipy.signal import savgol_filter

_EPS = 1e-8


def snv(X: np.ndarray) -> np.ndarray:
    """标准正态变量变换 SNV（逐样本独立执行，无数据泄漏）。"""
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True)
    std[std < _EPS] = _EPS
    return (X - mean) / std


def msc(X: np.ndarray, reference: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
    """多元散射校正 MSC，返回校正后数据 + 参考光谱（用于测试集复用）。"""
    if reference is None:
        reference = np.mean(X, axis=0)

    X_msc = np.zeros_like(X)
    for i in range(X.shape[0]):
        coef = np.polyfit(reference, X[i, :], deg=1)
        if abs(coef[0]) < 1e-12:
            raise ValueError("MSC 拟合斜率为 0，无法校正该光谱")
        X_msc[i, :] = (X[i, :] - coef[1]) / coef[0]
    return X_msc, reference


def savgol_deriv(
    X: np.ndarray,
    window_length: int = 11,
    polyorder: int = 2,
    deriv: int = 1,
) -> np.ndarray:
    """Savitzky-Golay 平滑 + 导数。"""
    return savgol_filter(
        X,
        window_length=window_length,
        polyorder=polyorder,
        deriv=deriv,
        axis=1,
    ).astype(np.float32)


def apply_standardize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """使用已拟合的训练集 mean/std 做标准化。"""
    return (X - mean) / std


def apply_minmax(
    X: np.ndarray, x_min: np.ndarray, x_max: np.ndarray
) -> np.ndarray:
    """使用已拟合的训练集 min/max 做归一化。"""
    diff = x_max - x_min
    diff = np.where(np.abs(diff) < _EPS, _EPS, diff)
    return (X - x_min) / diff


def standardize(
    X_train: np.ndarray, X_eval: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict]:
    """Z-score 标准化，仅用训练集统计量。"""
    mean = np.mean(X_train, axis=0, keepdims=True).astype(np.float32)
    std = np.std(X_train, axis=0, keepdims=True).astype(np.float32)
    std[std < _EPS] = _EPS

    params = {"mean": mean, "std": std, "type": "standardize"}
    X_train_std = apply_standardize(X_train, mean, std)
    X_eval_std = (
        apply_standardize(X_eval, mean, std) if X_eval is not None else None
    )
    return X_train_std, X_eval_std, params


def minmax_scale(
    X_train: np.ndarray, X_eval: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict]:
    """Min-Max 归一化，仅用训练集统计量。"""
    x_min = np.min(X_train, axis=0, keepdims=True).astype(np.float32)
    x_max = np.max(X_train, axis=0, keepdims=True).astype(np.float32)
    diff = np.where(np.abs(x_max - x_min) < _EPS, _EPS, x_max - x_min)

    params = {"min": x_min, "max": x_max, "diff": diff, "type": "minmax"}
    X_train_norm = apply_minmax(X_train, x_min, x_max)
    X_eval_norm = (
        apply_minmax(X_eval, x_min, x_max) if X_eval is not None else None
    )
    return X_train_norm, X_eval_norm, params


def apply_preprocessing(
    X: np.ndarray,
    method_order: list,
    params: Dict,
    sg_params: Optional[Dict] = None,
) -> np.ndarray:
    """
    用已拟合的预处理参数处理数据，不重新拟合。

    训练 pipeline 和推理都调用这里，避免两套预处理逻辑漂移。
    """
    x = np.asarray(X, dtype=np.float32)
    was_1d = x.ndim == 1
    if was_1d:
        x = x.reshape(1, -1)
    if x.ndim != 2:
        raise ValueError(f"光谱应为二维 [样本数, 特征数]，实际为 {x.shape}")

    sg_params = sg_params or {}

    for method in method_order:
        if method == "snv":
            x = snv(x)

        elif method == "msc":
            if "msc_reference" not in params:
                raise KeyError("预处理参数缺少 msc_reference")
            reference = np.asarray(params["msc_reference"], dtype=np.float32)
            x, _ = msc(x, reference=reference)

        elif method == "sg_deriv":
            window = params.get("sg_window", sg_params.get("sg_window"))
            polyorder = params.get(
                "sg_polyorder", sg_params.get("sg_polyorder")
            )
            deriv = params.get("sg_deriv", sg_params.get("sg_deriv"))
            if window is None or polyorder is None or deriv is None:
                raise KeyError(
                    "预处理参数缺少 SG 参数: sg_window / sg_polyorder / sg_deriv"
                )
            x = savgol_deriv(
                x,
                window_length=int(window),
                polyorder=int(polyorder),
                deriv=int(deriv),
            )

        elif method == "standardize":
            if "mean" not in params or "std" not in params:
                raise KeyError("预处理参数缺少 mean/std")
            x = apply_standardize(
                x,
                np.asarray(params["mean"], dtype=np.float32),
                np.asarray(params["std"], dtype=np.float32),
            )

        elif method == "minmax":
            if "min" not in params or "max" not in params:
                raise KeyError("预处理参数缺少 min/max")
            x = apply_minmax(
                x,
                np.asarray(params["min"], dtype=np.float32),
                np.asarray(params["max"], dtype=np.float32),
            )

        else:
            raise ValueError(f"未知预处理方法: {method}")

    return x[0] if was_1d else x
