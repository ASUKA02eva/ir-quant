from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def detect_csv_sep(file_path: str) -> str:
    """根据第一行非空内容判断分隔符，默认逗号。"""
    with open(file_path, "r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            counts = {
                ",": line.count(","),
                ";": line.count(";"),
                "\t": line.count("\t"),
            }
            sep = max(counts, key=counts.get)
            return sep if counts[sep] > 0 else ","
    raise ValueError(f"CSV 文件为空: {file_path}")


def read_csv_spectrum(
    file_path: str, has_header: Optional[bool] = None
) -> np.ndarray:
    """读取 CSV 中的单条光谱，支持单行或单列。"""
    sep = detect_csv_sep(file_path)

    if has_header is None:
        raw = pd.read_csv(file_path, header=None, sep=sep, engine="python")
        if raw.empty:
            raise ValueError(f"CSV 文件为空: {file_path}")

        first_row = raw.iloc[0]
        try:
            first_values = pd.to_numeric(
                first_row, errors="raise"
            ).to_numpy(dtype=np.float64)
        except (ValueError, TypeError):
            has_header = True
        else:
            if np.isnan(first_values).any():
                has_header = True
            elif len(raw) == 1:
                has_header = False
            elif raw.shape[1] == 1:
                has_header = False
            else:
                diffs = np.diff(first_values)
                is_regular_wavelength = (
                    len(diffs) > 0
                    and np.all(diffs > 0)
                    and np.allclose(diffs, diffs[0], rtol=1e-6, atol=1e-8)
                )
                if is_regular_wavelength:
                    has_header = True
                else:
                    raise ValueError(
                        "CSV 首行是数字且存在多行，无法判断是否包含表头；"
                        "请使用 --has-header 或 --no-header 明确指定"
                    )

    df = pd.read_csv(
        file_path,
        header=0 if has_header else None,
        sep=sep,
        engine="python",
    )
    if has_header:
        # 去掉 to_csv(index=True) 产生的 Unnamed: 0
        df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]

    if len(df) == 1:
        series = df.iloc[0]
    elif df.shape[1] == 1:
        series = df.iloc[:, 0]
    else:
        raise ValueError(
            f"CSV 应只包含一条光谱（单行或单列），实际形状为 {df.shape}"
        )

    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    if np.isnan(values).any():
        raise ValueError("CSV 中存在非数值或缺失值")
    return values


def read_spectrum_file(
    file_path: str, has_header: Optional[bool] = None
) -> np.ndarray:
    """读取单条光谱，支持 .npy 和 .csv。"""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"光谱文件不存在: {file_path}")

    suffix = path.suffix.lower()
    if suffix == ".npy":
        spectrum = np.load(path, allow_pickle=False)
        if spectrum.ndim == 1:
            pass
        elif spectrum.ndim == 2 and 1 in spectrum.shape:
            spectrum = spectrum.reshape(-1)
        else:
            raise ValueError(
                f".npy 应只包含一条光谱，实际形状为 {spectrum.shape}"
            )
        return spectrum

    if suffix == ".csv":
        return read_csv_spectrum(str(path), has_header=has_header)

    raise ValueError("仅支持 .npy 和 .csv 格式的光谱文件")
