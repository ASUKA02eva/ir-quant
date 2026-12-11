import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd


def find_true_values_file(spectrum_path: Path) -> Optional[Path]:
    """查找与光谱文件同名的真实值文件，例如 cgl_true.json。"""
    for suffix in ("_true.json", "_true.npy", "_true.csv"):
        candidate = spectrum_path.with_name(spectrum_path.stem + suffix)
        if candidate.exists():
            return candidate
    return None


def load_true_values(
    path: Path, target_names: Sequence[str]
) -> Dict[str, float]:
    """读取真实值，支持 JSON、NumPy 和单行/单列 CSV。"""
    target_names = list(target_names)
    suffix = path.suffix.lower()

    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            values = {
                str(key).strip(): float(value)
                for key, value in data.items()
            }
        elif isinstance(data, (list, tuple)):
            if len(data) != len(target_names):
                raise ValueError(
                    f"真实值数量 {len(data)} 与目标数 {len(target_names)} 不一致"
                )
            values = {
                name: float(value)
                for name, value in zip(target_names, data)
            }
        else:
            raise ValueError(f"不支持的 JSON 真实值格式: {path}")

    elif suffix == ".npy":
        data = np.load(path, allow_pickle=False).reshape(-1)
        if len(data) != len(target_names):
            raise ValueError(
                f"真实值数量 {len(data)} 与目标数 {len(target_names)} 不一致"
            )
        values = {
            name: float(value)
            for name, value in zip(target_names, data)
        }

    elif suffix == ".csv":
        df = pd.read_csv(path)
        if df.shape[0] == 1:
            row = df.iloc[0]
        elif df.shape[1] == 1:
            row = df.iloc[:, 0]
        else:
            raise ValueError(f"真实值 CSV 应只包含一行或一列: {path}")
        values = {
            str(key).strip(): float(value)
            for key, value in row.items()
        }

    else:
        raise ValueError(f"不支持的真实值文件格式: {path}")

    missing = [name for name in target_names if name not in values]
    if missing:
        raise ValueError(
            f"真实值文件缺少目标: {missing}；文件中的键为 {sorted(values.keys())}"
        )
    return {name: float(values[name]) for name in target_names}
