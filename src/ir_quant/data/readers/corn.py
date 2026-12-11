from typing import Dict, Tuple

import numpy as np
import scipy.io as sio

from .matlab import _extract_mat_axis, _extract_mat_dataset, _extract_mat_meta


def read_corn_mat(
    raw_path: str, instrument: str = "m5"
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """读取 corn.mat，指定仪器（m5/mp5/mp6）。"""
    mat = sio.loadmat(raw_path)
    spec_key = f"{instrument}spec"

    X = _extract_mat_dataset(mat[spec_key], f"corn/{spec_key}")
    y = _extract_mat_dataset(mat["propvals"], "corn/propvals")

    meta = {
        "wavelength": _extract_mat_axis(
            mat[spec_key], "axisscale", f"corn/{spec_key}.axisscale"
        ),
        "label_names": _extract_mat_meta(
            mat["propvals"], "label", "corn/propvals.label"
        ),
        "instrument": instrument,
        "official_split": False,
    }
    return X, y, meta
