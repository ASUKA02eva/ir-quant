from pathlib import Path
from typing import Optional, Union

import yaml

from .paths import CONFIGS_DIR
from .schema import validate_training_config


def load_yaml(path: Union[str, Path]) -> dict:
    """读取 YAML 文件，空文件返回空 dict。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict, override: dict) -> dict:
    """递归合并配置，override 优先。"""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_train_config(
    dataset_name: str,
    configs_dir: Optional[Union[str, Path]] = None,
) -> dict:
    """
    加载训练配置：default.yaml 打底，再深合并 configs/train/<dataset>.yaml。

    数据集覆盖文件只需要写要调整的字段；不存在时直接使用 default.yaml。
    """
    root = Path(configs_dir) if configs_dir is not None else CONFIGS_DIR
    default_path = root / "train" / "default.yaml"
    if not default_path.exists():
        raise FileNotFoundError(f"默认训练配置不存在: {default_path}")

    cfg = load_yaml(default_path)
    override_path = root / "train" / f"{dataset_name}.yaml"
    if override_path.exists():
        cfg = deep_merge(cfg, load_yaml(override_path))
    return cfg


def load_training_config(
    dataset_name: str,
    model_name: str,
    base_path: Optional[Union[str, Path]] = None,
    train_path: Optional[Union[str, Path]] = None,
) -> dict:
    """加载 dataset/model/train 配置，并合并 base 配置。"""
    base_path = (
        Path(base_path)
        if base_path is not None
        else CONFIGS_DIR / "base.yaml"
    )
    dataset_path = CONFIGS_DIR / "dataset" / f"{dataset_name}.yaml"
    model_path = CONFIGS_DIR / "model" / f"{model_name}.yaml"

    # 显式传入 train_path 时完全使用该文件；否则 default + 数据集覆盖
    if train_path is not None:
        train_cfg = load_yaml(Path(train_path))
    else:
        train_cfg = load_train_config(dataset_name)

    base_cfg = load_yaml(base_path) if base_path.exists() else {}
    cfg = {
        "dataset": load_yaml(dataset_path),
        "model": load_yaml(model_path),
        "train": train_cfg,
    }
    return validate_training_config(deep_merge(base_cfg, cfg))
