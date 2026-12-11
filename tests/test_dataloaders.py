import numpy as np
import pytest
import torch

from ir_quant.data.dataloader import get_dataloaders
from ir_quant.data.dataset import SpectralDataset


def write_toy_dataset(root, name="toy", one_dimensional_labels=False):
    data_dir = root / "data" / "processed" / name
    data_dir.mkdir(parents=True)
    splits = {
        "train": 6,
        "val": 2,
        "test": 2,
    }
    for split, n_samples in splits.items():
        X = np.arange(n_samples * 10, dtype=np.float32).reshape(n_samples, 10)
        if one_dimensional_labels:
            y = np.arange(n_samples, dtype=np.float32)
        else:
            y = np.arange(n_samples * 2, dtype=np.float32).reshape(n_samples, 2)
        np.save(data_dir / f"X_{split}.npy", X)
        np.save(data_dir / f"y_{split}.npy", y)
    return data_dir


def test_dataloaders_use_drop_last_only_for_train(tmp_path):
    write_toy_dataset(tmp_path)
    dataset_cfg = {"name": "toy"}
    train_cfg = {
        "batch_size": 4,
        "num_workers": 0,
        "pin_memory": False,
        "drop_last": True,
    }

    loaders = get_dataloaders(
        dataset_cfg, train_cfg, root_dir=str(tmp_path)
    )

    assert loaders["train"].drop_last is True
    assert loaders["val"].drop_last is False
    assert loaders["test"].drop_last is False

    batch_x, batch_y = next(iter(loaders["train"]))
    assert batch_x.shape == (4, 1, 10)
    assert batch_y.shape == (4, 2)
    assert batch_x.dtype == torch.float32
    assert batch_y.dtype == torch.float32


def test_dataset_accepts_one_dimensional_labels(tmp_path):
    data_dir = write_toy_dataset(
        tmp_path, name="toy_1d", one_dimensional_labels=True
    )

    dataset = SpectralDataset(str(data_dir), split="train")
    x, y = dataset[0]

    assert dataset.y.shape == (6, 1)
    assert x.shape == (1, 10)
    assert y.shape == (1,)


def test_dataloaders_report_missing_processed_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="预处理数据目录不存在"):
        get_dataloaders(
            {"name": "missing"},
            {"batch_size": 4},
            root_dir=str(tmp_path),
        )


def test_dataloaders_reject_empty_train_config(tmp_path):
    write_toy_dataset(tmp_path)
    with pytest.raises(ValueError, match="train_cfg"):
        get_dataloaders(
            {"name": "toy"}, None, root_dir=str(tmp_path)
        )
