from typing import Dict, Tuple

import numpy as np
import scipy.io as sio

# instrument -> (spectra key, axis key, sugar key, moisture key)
_INSTRUMENTS = {
    "NIRS1": ("NIRS1", "NIRS1_axis", "ref_sugar", "ref_moisture"),
    "NIRS2": ("NIRS2", "NIRS2_axis", "ref_sugar", "ref_moisture"),
    "Infraprover": (
        "infraprover",
        "infraprover_axis",
        "ref_sugar",
        "ref_moisture",
    ),
    "Bomem": ("bomem", "bomemaxis", "ref_sugar", "ref_moisture"),
    "IA260": ("IA260", "IA260_axis", "IA260_sugar", "IA260_moisture"),
}


def read_marzipan_mat(
    raw_path: str, instrument: str = "NIRS1"
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """读取 marzipanWEBdata.mat，选择指定 NIR 仪器。

    只支持项目使用的 5 个 NIR setup；NIT 和 IR 不进入 interim/processed。
    """
    if instrument not in _INSTRUMENTS:
        raise ValueError(
            f"不支持的 marzipan 仪器: {instrument!r}；"
            f"可用: {sorted(_INSTRUMENTS)}"
        )

    x_key, axis_key, sugar_key, moisture_key = _INSTRUMENTS[instrument]
    mat = sio.loadmat(raw_path, squeeze_me=True, struct_as_record=False)

    missing = [
        key
        for key in (x_key, axis_key, sugar_key, moisture_key)
        if key not in mat
    ]
    if missing:
        raise KeyError(f"marzipan 数据缺少字段: {missing}")

    X = np.asarray(mat[x_key], dtype=np.float32)
    sugar = np.asarray(mat[sugar_key], dtype=np.float32).ravel()
    moisture = np.asarray(mat[moisture_key], dtype=np.float32).ravel()
    if len(sugar) != len(X) or len(moisture) != len(X):
        raise ValueError(
            f"{instrument} 光谱数 {len(X)} 与标签数 "
            f"{len(sugar)}/{len(moisture)} 不一致"
        )
    y = np.column_stack([sugar, moisture]).astype(np.float32)

    wavelength = np.asarray(mat[axis_key]).ravel()
    if len(wavelength) != X.shape[1]:
        raise ValueError(
            f"{instrument} 波长数 {len(wavelength)} 与光谱列数 {X.shape[1]} 不一致"
        )

    if "samples" in mat:
        samples = np.asarray(mat["samples"]).ravel().astype(str)
        if len(samples) == len(X):
            sample_ids = samples
        else:
            sample_ids = np.arange(len(X), dtype=int).astype(str)
    else:
        sample_ids = np.arange(len(X), dtype=int).astype(str)

    meta = {
        "wavelength": wavelength,
        "label_names": ["Sugar (w/w %)", "Moisture (w/w %)"],
        "official_split": False,
        "instrument": instrument,
        "sample_ids": sample_ids,
        "groups": None,
        "source_file": raw_path,
    }
    return X, y, meta
