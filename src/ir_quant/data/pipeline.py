from typing import Dict, Optional, Tuple

import numpy as np

from .transforms import (
    minmax_scale,
    msc,
    savgol_deriv,
    snv,
    standardize,
)


def run_preprocess_pipeline(
    X_train: np.ndarray,
    X_val: Optional[np.ndarray],
    X_test: Optional[np.ndarray],
    method_list: list,
    params_cfg: Dict,
) -> Tuple[
    np.ndarray,
    Optional[np.ndarray],
    Optional[np.ndarray],
    Dict,
]:
    """
    按配置顺序执行预处理，所有拟合类操作仅在训练集执行。
    返回处理后的 train/val/test + 全套预处理参数（推理复用）。
    """
    pre_params = {}
    X_tr = X_train.copy()
    X_v = X_val.copy() if X_val is not None else None
    X_te = X_test.copy() if X_test is not None else None

    for method in method_list:
        if method == "snv":
            X_tr = snv(X_tr)
            if X_v is not None:
                X_v = snv(X_v)
            if X_te is not None:
                X_te = snv(X_te)

        elif method == "msc":
            X_tr, ref = msc(X_tr)
            if X_v is not None:
                X_v, _ = msc(X_v, reference=ref)
            if X_te is not None:
                X_te, _ = msc(X_te, reference=ref)
            pre_params["msc_reference"] = ref

        elif method == "sg_deriv":
            X_tr = savgol_deriv(
                X_tr,
                window_length=params_cfg["sg_window"],
                polyorder=params_cfg["sg_polyorder"],
                deriv=params_cfg["sg_deriv"],
            )
            if X_v is not None:
                X_v = savgol_deriv(
                    X_v,
                    window_length=params_cfg["sg_window"],
                    polyorder=params_cfg["sg_polyorder"],
                    deriv=params_cfg["sg_deriv"],
                )
            if X_te is not None:
                X_te = savgol_deriv(
                    X_te,
                    window_length=params_cfg["sg_window"],
                    polyorder=params_cfg["sg_polyorder"],
                    deriv=params_cfg["sg_deriv"],
                )
            pre_params["sg_window"] = params_cfg["sg_window"]
            pre_params["sg_polyorder"] = params_cfg["sg_polyorder"]
            pre_params["sg_deriv"] = params_cfg["sg_deriv"]

        elif method == "standardize":
            X_tr, X_v, std_p = standardize(X_tr, X_v)
            if X_te is not None:
                X_te = (X_te - std_p["mean"]) / std_p["std"]
            pre_params.update(std_p)

        elif method == "minmax":
            X_tr, X_v, norm_p = minmax_scale(X_tr, X_v)
            if X_te is not None:
                diff = norm_p["max"] - norm_p["min"]
                diff[diff < 1e-8] = 1e-8
                X_te = (X_te - norm_p["min"]) / diff
            pre_params.update(norm_p)

        else:
            raise ValueError(f"未知预处理方法: {method}")

    pre_params["method_order"] = method_list
    return X_tr, X_v, X_te, pre_params
