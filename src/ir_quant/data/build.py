import json
from pathlib import Path

import numpy as np
import yaml

from ir_quant.config import (
    DATA_INTERIM_DIR,
    DATA_PROCESSED_DIR,
    load_yaml,
    validate_dataset_config,
)
from .paths import resolve_config_path, resolve_data_path
from .pipeline import run_preprocess_pipeline
from .readers import (
    read_cereal_csv,
    read_cgl_mat,
    read_corn_mat,
    read_mango_csv,
    read_marzipan_mat,
    read_milk_csv,
)
from .splits import resolve_split_indices

SPLIT_NAMES = ("train", "val", "test")


def _annotate_meta(cfg: dict, meta: dict) -> dict:
    """补充跨仪器研究需要的对象、样本 ID 状态和光谱块信息。"""
    name = str(cfg["name"])
    object_name = name.split("_", 1)[0]
    meta.setdefault("object", object_name)
    meta.setdefault("cross_instrument_group", object_name)

    if "sample_id_status" not in meta:
        if name == "marzipan_ia260":
            status = "unmapped"
        elif cfg["dataset_type"] in {"cgl_mat", "mango_csv", "milk_csv"}:
            status = "single"
        elif object_name == "cereal":
            status = "disjoint"
        else:
            status = "shared"
        meta["sample_id_status"] = status

    if cfg["dataset_type"] == "milk_csv":
        meta.setdefault(
            "spectral_blocks",
            ["Trans_Dark", "Trans_White", "Trans_Sample", "Trans_Tot"],
        )
        meta.setdefault(
            "active_spectral_block",
            cfg.get("spec_type", "Trans_Tot"),
        )
    return meta


def _as_2d_targets(y) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2:
        raise ValueError(f"标签应为二维 [样本数, 目标数]，实际为 {y.shape}")
    return y


def _load_raw(cfg: dict):
    """读取原始数据，返回未做光谱预处理的 X/y/meta。"""
    dataset_type = cfg["dataset_type"]
    raw_path = cfg.get("raw_path")

    if dataset_type == "cgl_mat":
        X_cal, y_cal, X_test, y_test, meta = read_cgl_mat(
            str(resolve_data_path(raw_path))
        )
        X = np.vstack([X_cal, X_test]).astype(np.float32)
        y = np.vstack([y_cal, y_test]).astype(np.float32)
        meta = dict(meta)
        meta["official_split"] = True
        meta["official_split_indices"] = np.arange(len(X_cal), len(X))
        meta["cal_size"] = len(X_cal)
        meta["test_size"] = len(X_test)
        meta["sample_ids"] = np.arange(len(X), dtype=int).astype(str)
        meta["instrument"] = "unnamed"

    elif dataset_type == "corn_mat":
        X, y, meta = read_corn_mat(
            str(resolve_data_path(raw_path)),
            instrument=cfg["instrument"],
        )
        meta = dict(meta)
        meta["official_split"] = False
        meta["instrument"] = cfg["instrument"]
        meta["sample_ids"] = np.arange(len(X), dtype=int).astype(str)

    elif dataset_type == "milk_csv":
        X, y, groups, meta = read_milk_csv(
            str(resolve_data_path(raw_path)),
            spec_type=cfg.get("spec_type", "Trans_Tot"),
        )
        meta = dict(meta)
        meta["official_split"] = False
        meta["instrument"] = "unnamed"
        meta["groups"] = np.asarray(groups)
        meta["sample_ids"] = np.arange(len(X), dtype=int).astype(str)

    elif dataset_type == "cereal_csv":
        file_list = [
            str(resolve_data_path(path)) for path in cfg["file_list"]
        ]
        X, y, meta_df, meta = read_cereal_csv(file_list)
        meta = dict(meta)
        meta["official_split"] = False
        meta["sample_ids"] = meta_df["ID"].astype(str).values
        meta["groups"] = meta_df["Cereal"].astype(str).values
        meta["stratify_labels"] = meta_df["Cereal"].astype(str).values

    elif dataset_type == "marzipan_mat":
        X, y, meta = read_marzipan_mat(
            str(resolve_data_path(raw_path)),
            instrument=cfg["instrument"],
        )
        meta = dict(meta)
        meta["official_split"] = False

    elif dataset_type == "mango_csv":
        X, y, meta = read_mango_csv(
            str(resolve_data_path(raw_path))
        )
        meta = dict(meta)

    else:
        raise ValueError(f"未知数据集类型: {dataset_type}")

    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"光谱应为二维 [样本数, 波长数]，实际为 {X.shape}")
    y = _as_2d_targets(y)
    if len(X) != len(y):
        raise ValueError(
            f"光谱与标签样本数不一致: X={len(X)}, y={len(y)}"
        )

    meta = dict(meta or {})
    meta.setdefault("sample_ids", np.arange(len(X), dtype=int).astype(str))
    meta.setdefault("groups", None)
    meta.setdefault("instrument", "unnamed")
    meta.setdefault("official_split", False)
    if meta.get("label_names") is not None:
        meta["label_names"] = [
            str(name).strip()
            for name in np.asarray(meta["label_names"]).ravel()
        ]
    meta = _annotate_meta(cfg, meta)
    return X, y, meta


def _build_split(cfg: dict, X: np.ndarray, y: np.ndarray, meta: dict) -> dict:
    indices = resolve_split_indices(
        n_samples=len(X),
        split_cfg=cfg["split"],
        groups=meta.get("groups"),
        stratify_labels=meta.get("stratify_labels"),
        official_test_indices=meta.get("official_split_indices"),
        official_labels=meta.get("split_labels"),
    )

    for name in SPLIT_NAMES:
        if len(indices[name]) == 0:
            raise ValueError(f"{cfg['name']} 的 {name} 集为空")

    return {
        "split_type": cfg["split"]["test_type"],
        "random_seed": cfg["split"]["random_seed"],
        "n_samples": int(len(X)),
        "n_targets": int(y.shape[1]),
        "sizes": {name: int(len(indices[name])) for name in SPLIT_NAMES},
        **{name: indices[name].tolist() for name in SPLIT_NAMES},
    }


def _save_dataset_config(path: Path, cfg: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def build_interim_dataset(config_path: str) -> Path:
    """读取原始数据，按仪器拆分，保存未做光谱预处理的 interim 数据。"""
    config_path = resolve_config_path(config_path)
    cfg = validate_dataset_config(load_yaml(config_path))

    print(f"[{cfg['name']}] 读取原始数据，构建 interim...")
    X, y, meta = _load_raw(cfg)
    split = _build_split(cfg, X, y, meta)

    output_dir = DATA_INTERIM_DIR / cfg["name"]
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "X.npy", X.astype(np.float32))
    np.save(output_dir / "y.npy", y.astype(np.float32))
    np.save(output_dir / "meta.npy", meta, allow_pickle=True)
    with open(output_dir / "split.json", "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=2)
    _save_dataset_config(output_dir / "dataset_config.yaml", cfg)

    print(
        f"  样本 {len(X)} | 波长 {X.shape[1]} | 目标 {y.shape[1]} | "
        f"split={split['sizes']} | {output_dir}"
    )
    return output_dir


def build_processed_dataset(config_path: str) -> Path:
    """读取 interim，应用 split 和光谱预处理，保存 processed 数据。"""
    config_path = resolve_config_path(config_path)
    cfg = validate_dataset_config(load_yaml(config_path))

    interim_dir = DATA_INTERIM_DIR / cfg["name"]
    if not (interim_dir / "X.npy").exists():
        build_interim_dataset(config_path)
    else:
        interim_cfg_path = interim_dir / "dataset_config.yaml"
        if interim_cfg_path.exists():
            interim_cfg = load_yaml(interim_cfg_path)
            stale_keys = [
                key
                for key in (
                    "dataset_type",
                    "raw_path",
                    "file_list",
                    "instrument",
                    "spec_type",
                    "split",
                )
                if interim_cfg.get(key) != cfg.get(key)
            ]
            if stale_keys:
                raise ValueError(
                    f"{cfg['name']} 的 interim 配置与当前配置不一致: "
                    f"{stale_keys}；请运行 --stage all 重建 interim"
                )

    X = np.load(interim_dir / "X.npy")
    y = np.load(interim_dir / "y.npy")
    meta = np.load(interim_dir / "meta.npy", allow_pickle=True).item()
    with open(interim_dir / "split.json", "r", encoding="utf-8") as f:
        split = json.load(f)

    if int(split.get("n_samples", -1)) != len(X):
        raise ValueError(
            f"{cfg['name']} 的 interim split 样本数 {split.get('n_samples')} "
            f"与 X 样本数 {len(X)} 不一致；请用 --stage all 重建"
        )
    if int(split.get("n_targets", -1)) != y.shape[1]:
        raise ValueError(
            f"{cfg['name']} 的 interim split 目标数 {split.get('n_targets')} "
            f"与 y 列数 {y.shape[1]} 不一致；请用 --stage all 重建"
        )

    train_idx = np.asarray(split["train"], dtype=int)
    val_idx = np.asarray(split["val"], dtype=int)
    test_idx = np.asarray(split["test"], dtype=int)

    for split_name, idx in (
        ("train", train_idx),
        ("val", val_idx),
        ("test", test_idx),
    ):
        if idx.size == 0:
            raise ValueError(f"{cfg['name']} 的 interim {split_name} 索引为空")
        if idx.min() < 0 or idx.max() >= len(X):
            raise ValueError(
                f"{cfg['name']} 的 interim {split_name} 索引越界: "
                f"min={idx.min()}, max={idx.max()}, n={len(X)}"
            )

    all_indices = np.concatenate([train_idx, val_idx, test_idx])
    if len(all_indices) != len(np.unique(all_indices)):
        raise ValueError(
            f"{cfg['name']} 的 interim split 存在 train/val/test 重叠"
        )
    if len(np.unique(all_indices)) != len(X):
        raise ValueError(
            f"{cfg['name']} 的 interim split 没有覆盖全部样本: "
            f"覆盖 {len(np.unique(all_indices))} / {len(X)}"
        )

    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    print(f"[{cfg['name']}] 执行预处理...")
    X_train_p, X_val_p, X_test_p, pre_params = run_preprocess_pipeline(
        X_train,
        X_val,
        X_test,
        method_list=cfg["preprocess_methods"],
        params_cfg=cfg["preprocess_params"],
    )

    output_dir = DATA_PROCESSED_DIR / cfg["name"]
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "X_train.npy", X_train_p)
    np.save(output_dir / "X_val.npy", X_val_p)
    np.save(output_dir / "X_test.npy", X_test_p)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "y_val.npy", y_val)
    np.save(output_dir / "y_test.npy", y_test)
    np.save(output_dir / "preprocess_params.npy", pre_params, allow_pickle=True)
    np.save(output_dir / "meta.npy", meta, allow_pickle=True)
    with open(output_dir / "split.json", "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=2)
    _save_dataset_config(output_dir / "dataset_config.yaml", cfg)

    print(
        f"  train/val/test={len(X_train_p)}/{len(X_val_p)}/{len(X_test_p)} | "
        f"{output_dir}"
    )
    return output_dir


def build_dataset(config_path: str, stage: str = "all") -> None:
    """按阶段构建数据集：interim / processed / all。"""
    if stage not in {"interim", "processed", "all"}:
        raise ValueError(f"未知构建阶段: {stage}")

    if stage in {"interim", "all"}:
        build_interim_dataset(config_path)
    if stage in {"processed", "all"}:
        build_processed_dataset(config_path)


# 向后兼容旧名称
process_dataset = build_processed_dataset
