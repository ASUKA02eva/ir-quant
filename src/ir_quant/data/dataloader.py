import os
from torch.utils.data import DataLoader
from .dataset import SpectralDataset
from typing import Dict

def get_dataloaders(dataset_cfg: Dict, train_cfg: Dict, root_dir: str = None) -> Dict[str, DataLoader]:
    """
    根据配置生成训练/验证/测试集DataLoader
    :param dataset_cfg: 数据集配置（来自configs/dataset/xxx.yaml）
    :param train_cfg: 训练配置（来自configs/train/default.yaml）
    :param root_dir: 项目根目录，用于拼接数据路径
    :return: 包含train/val/test三个DataLoader的字典
    """
    if train_cfg is None:
        raise ValueError("train_cfg 为空，请检查 configs/train/default.yaml")
    if not isinstance(train_cfg, dict):
        raise TypeError(f"train_cfg 应为 dict，实际为 {type(train_cfg).__name__}")
    if "batch_size" not in train_cfg:
        raise KeyError("train_cfg 缺少必要字段: batch_size")

    if dataset_cfg is None:
        raise ValueError("dataset_cfg 为空，请检查数据集配置文件")
    if not isinstance(dataset_cfg, dict):
        raise TypeError(f"dataset_cfg 应为 dict，实际为 {type(dataset_cfg).__name__}")
    if "name" not in dataset_cfg:
        raise KeyError("dataset_cfg 缺少必要字段: name")

    if root_dir is None:
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    data_dir = os.path.join(root_dir, "data", "processed", dataset_cfg["name"])
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"预处理数据目录不存在: {data_dir}\n"
            "请先运行 scripts/preprocess.py 生成对应数据集"
        )

    batch_size = int(train_cfg["batch_size"])
    if batch_size <= 0:
        raise ValueError(f"batch_size 必须为正整数，实际为 {batch_size}")

    num_workers = train_cfg.get("num_workers", 0)
    num_workers = 0 if num_workers is None else int(num_workers)
    if num_workers < 0:
        raise ValueError(f"num_workers 不能为负数，实际为 {num_workers}")

    # 构建三个数据集
    train_set = SpectralDataset(data_dir, split="train")
    val_set = SpectralDataset(data_dir, split="val")
    test_set = SpectralDataset(data_dir, split="test")

    # train/val/test 共用的参数
    loader_params = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": bool(train_cfg.get("pin_memory", False)),
    }

    # 只有训练集允许 drop_last；验证/测试必须保留全部样本
    train_loader = DataLoader(
        train_set,
        shuffle=True,
        drop_last=bool(train_cfg.get("drop_last", False)),
        **loader_params
    )

    val_loader = DataLoader(
        val_set,
        shuffle=False,
        drop_last=False,
        **loader_params
    )

    test_loader = DataLoader(
        test_set,
        shuffle=False,
        drop_last=False,
        **loader_params
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader
    }
