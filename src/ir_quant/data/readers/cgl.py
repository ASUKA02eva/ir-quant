from typing import Dict, Tuple

import numpy as np
import scipy.io as sio

from .matlab import _extract_mat_axis, _extract_mat_dataset, _extract_mat_meta


def read_cgl_mat(raw_path: str) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """读取 CGL_nir.mat，返回校正集/测试集 + 元数据。"""
    mat = sio.loadmat(raw_path)

    X_cal = _extract_mat_dataset(mat["Xcal"], "CGL_nir/Xcal")
    y_cal = _extract_mat_dataset(mat["Ycal"], "CGL_nir/Ycal")
    X_test = _extract_mat_dataset(mat["Xtest"], "CGL_nir/Xtest")
    y_test = _extract_mat_dataset(mat["Ytest"], "CGL_nir/Ytest")

    meta = {
        "wavelength": _extract_mat_axis(
            mat["Spectra"], "axisscale", "CGL_nir/Spectra.axisscale"
        ),
        "label_names": _extract_mat_meta(
            mat["PropVals"], "label", "CGL_nir/PropVals.label"
        ),
        "official_split": True,
        "cal_size": len(X_cal),
        "test_size": len(X_test),
    }

    return X_cal, y_cal, X_test, y_test, meta
