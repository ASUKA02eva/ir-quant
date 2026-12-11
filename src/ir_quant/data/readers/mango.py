from typing import Dict, Tuple

import numpy as np
import pandas as pd

_META_COLUMNS = [
    "Set",
    "Season",
    "Region",
    "Date",
    "Type",
    "Cultivar",
    "Pop",
    "Temp",
    "DM",
]


def read_mango_csv(raw_path: str) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """读取芒果 NIR CSV，保留官方 Cal/Tuning/Val Ext 划分标签。"""
    df = pd.read_csv(raw_path)
    missing = [col for col in _META_COLUMNS if col not in df.columns]
    if missing:
        raise KeyError(f"mango CSV 缺少字段: {missing}")

    spectral_cols = [col for col in df.columns if col not in _META_COLUMNS]
    if not spectral_cols:
        raise ValueError("mango CSV 没有光谱列")
    spectral_cols = sorted(spectral_cols, key=lambda col: float(col))

    X = df[spectral_cols].values.astype(np.float32)
    y = df[["DM"]].values.astype(np.float32)

    split_labels = df["Set"].astype(str).str.strip().values
    meta = {
        "wavelength": np.asarray([float(col) for col in spectral_cols]),
        "label_names": ["DM"],
        "official_split": True,
        "split_labels": split_labels,
        "sample_ids": np.arange(len(df), dtype=int).astype(str),
        "groups": df["Pop"].values,
        "cultivar": df["Cultivar"].values,
        "region": df["Region"].values,
        "source_file": raw_path,
    }
    return X, y, meta
