from typing import Dict, Tuple

import numpy as np
import pandas as pd


def read_cereal_csv(
    file_list: list,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict]:
    """读取谷物多 CSV 文件（同一台仪器），合并后返回光谱、标签、元数据。"""
    if not file_list:
        raise ValueError("file_list 不能为空")

    df_list = []
    meta_cols_ref = None
    spectral_cols_ref = None

    for file in file_list:
        df = pd.read_csv(file)
        if df.shape[1] <= 8:
            raise ValueError(f"CSV 列数不足: {file}")

        meta_cols = list(df.columns[:8])
        spec_cols = list(df.columns[8:])

        if meta_cols_ref is None:
            meta_cols_ref = meta_cols
        elif meta_cols != meta_cols_ref:
            raise ValueError(f"CSV 元数据列不一致: {file}")

        if spectral_cols_ref is None:
            spectral_cols_ref = spec_cols
        elif set(spec_cols) != set(spectral_cols_ref):
            raise ValueError(
                f"CSV 光谱波长列不一致: {file}\n"
                "如果混用 FOSS 5000（700 点）和 FOSS 6500（1050 点），"
                "请先统一波长范围并重采样，或分别建立数据集配置。"
            )

        df_list.append(df)

    spectral_cols = sorted(spectral_cols_ref, key=lambda col: float(col))
    frames = [
        df.reindex(columns=meta_cols_ref + spectral_cols)
        for df in df_list
    ]
    df_all = pd.concat(frames, ignore_index=True)

    if df_all[spectral_cols].isna().any().any():
        raise ValueError("合并后的 CSV 中存在光谱缺失值，请检查原始文件")
    if df_all[["Moisture", "Protein"]].isna().any().any():
        raise ValueError("CSV 中存在 Moisture/Protein 缺失值")

    X = df_all[spectral_cols].values.astype(np.float32)
    y = df_all[["Moisture", "Protein"]].values.astype(np.float32)

    meta_df = df_all[
        ["ID", "Spectrometer", "Cereal", "Variety", "Country", "Year"]
    ]

    instruments = (
        sorted(meta_df["Spectrometer"].dropna().astype(str).unique().tolist())
        if "Spectrometer" in meta_df
        else []
    )
    meta = {
        "wavelength": np.asarray([float(col) for col in spectral_cols]),
        "label_names": ["Moisture", "Protein"],
        "official_split": False,
        "meta_df": meta_df,
        "instrument": ";".join(instruments),
        "sample_ids": meta_df["ID"].astype(str).values,
        "groups": meta_df["Cereal"].astype(str).values,
        "stratify_labels": meta_df["Cereal"].astype(str).values,
        "source_file": list(file_list),
    }
    return X, y, meta_df, meta
