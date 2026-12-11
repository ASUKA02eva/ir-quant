from typing import Dict, Tuple

import numpy as np
import pandas as pd


def read_milk_csv(
    raw_path: str, spec_type: str = "Trans_Tot"
) -> Tuple[np.ndarray, np.ndarray, pd.Series, Dict]:
    """读取牛奶 data_table.csv，返回分组 ID 用于防泄漏划分。"""
    df = pd.read_csv(raw_path)

    spec_cols = [
        col for col in df.columns if col.startswith(f"{spec_type}_")
    ]
    X = df[spec_cols].values.astype(np.float32)

    label_cols = ["Fat", "Prot", "Lact", "SCC", "Urea", "Milk_yield"]
    y = df[label_cols].values.astype(np.float32)

    groups = df["Cow_ID"]

    meta = {
        "wavelength": np.arange(1, len(spec_cols) + 1, dtype=float),
        "wavelength_unit": "channel_index",
        "label_names": label_cols,
        "spec_type": spec_type,
        "n_cows": groups.nunique(),
        "official_split": False,
        "groups": groups,
    }
    return X, y, groups, meta
