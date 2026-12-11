from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedShuffleSplit,
    train_test_split,
)


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    split_cfg: Dict,
    meta: Optional[Dict] = None,
    groups: Optional[np.ndarray] = None,
    stratify_labels: Optional[np.ndarray] = None,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
]:
    """兼容接口：split 决策统一由 resolve_split_indices 完成。

    - official 模式不传官方 test，因此 X_test/y_test 返回 None；
    - 其他模式返回对应的 train/val/test 数组；
    - 数组顺序为索引升序（训练时 DataLoader 会另行 shuffle）。
    """
    indices = resolve_split_indices(
        n_samples=len(X),
        split_cfg=split_cfg,
        groups=groups,
        stratify_labels=stratify_labels,
        allow_empty_test=True,
    )

    X_train = X[indices["train"]]
    X_val = X[indices["val"]]
    y_train = y[indices["train"]]
    y_val = y[indices["val"]]

    if len(indices["test"]) == 0:
        X_test = None
        y_test = None
    else:
        X_test = X[indices["test"]]
        y_test = y[indices["test"]]

    return X_train, X_val, X_test, y_train, y_val, y_test


def resolve_split_indices(
    n_samples: int,
    split_cfg: Dict,
    groups: Optional[np.ndarray] = None,
    stratify_labels: Optional[np.ndarray] = None,
    official_test_indices: Optional[np.ndarray] = None,
    official_labels: Optional[np.ndarray] = None,
    allow_empty_test: bool = False,
) -> Dict[str, np.ndarray]:
    """返回 train/val/test 的样本索引，供 interim/processed 分层构建复用。"""
    seed = split_cfg["random_seed"]
    val_size = split_cfg["val_size"]
    test_type = split_cfg["test_type"]
    all_idx = np.arange(n_samples)

    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != n_samples:
            raise ValueError(
                f"groups 长度 {len(groups)} 与样本数 {n_samples} 不一致"
            )
    if stratify_labels is not None:
        stratify_labels = np.asarray(stratify_labels)
        if len(stratify_labels) != n_samples:
            raise ValueError(
                "stratify_labels 长度与样本数不一致"
            )

    if test_type == "official":
        if official_test_indices is None:
            if not allow_empty_test:
                raise ValueError(
                    "test_type=official 时必须提供 official_test_indices"
                )
            test_idx = np.array([], dtype=int)
            trainval_idx = all_idx
        else:
            test_idx = np.asarray(official_test_indices, dtype=int)
            if test_idx.size == 0:
                raise ValueError("official_test_indices 不能为空")
            if test_idx.min() < 0 or test_idx.max() >= n_samples:
                raise ValueError(
                    "official_test_indices 超出样本范围: "
                    f"min={test_idx.min()}, max={test_idx.max()}, n={n_samples}"
                )
            trainval_idx = np.setdiff1d(all_idx, test_idx)

    elif test_type == "official_three_way":
        if official_labels is None:
            raise ValueError(
                "test_type=official_three_way 时必须提供 official_labels"
            )
        labels = np.asarray([str(x).strip() for x in official_labels])
        if len(labels) != n_samples:
            raise ValueError(
                f"official_labels 长度 {len(labels)} 与样本数 {n_samples} 不一致"
            )
        train_label = str(split_cfg["train_label"]).strip()
        val_label = str(split_cfg["val_label"]).strip()
        test_label = str(split_cfg["test_label"]).strip()
        train_idx = np.where(labels == train_label)[0]
        val_idx = np.where(labels == val_label)[0]
        test_idx = np.where(labels == test_label)[0]
        for name, idx in (
            ("train", train_idx),
            ("val", val_idx),
            ("test", test_idx),
        ):
            if len(idx) == 0:
                raise ValueError(
                    f"official_three_way 的 {name} 划分为空；"
                    f"labels={sorted(set(labels))}"
                )
        covered = set(train_idx) | set(val_idx) | set(test_idx)
        if len(covered) != n_samples:
            missing = sorted(set(range(n_samples)) - covered)[:10]
            raise ValueError(
                "official_three_way 没有覆盖全部样本；"
                f"未覆盖索引前 10 个: {missing}"
            )
        return {
            "train": np.sort(train_idx),
            "val": np.sort(val_idx),
            "test": np.sort(test_idx),
        }

    elif test_type == "random":
        trainval_idx, test_idx = train_test_split(
            all_idx,
            test_size=split_cfg["test_size"],
            random_state=seed,
            shuffle=True,
        )

    elif test_type == "group":
        if groups is None:
            raise ValueError("test_type=group 时必须提供 groups")
        gss = GroupShuffleSplit(
            n_splits=1,
            test_size=split_cfg["test_size"],
            random_state=seed,
        )
        trainval_idx, test_idx = next(
            gss.split(all_idx, groups=groups)
        )

    elif test_type == "stratified":
        if stratify_labels is None:
            raise ValueError(
                "test_type=stratified 时必须提供 stratify_labels"
            )
        sss = StratifiedShuffleSplit(
            n_splits=1,
            test_size=split_cfg["test_size"],
            random_state=seed,
        )
        trainval_idx, test_idx = next(
            sss.split(all_idx, stratify_labels)
        )

    else:
        raise ValueError(f"未知测试集划分类型: {test_type}")

    if split_cfg["val_type"] == "random":
        train_idx, val_idx = train_test_split(
            trainval_idx,
            test_size=val_size,
            random_state=seed,
            shuffle=True,
        )
    elif split_cfg["val_type"] == "group":
        if groups is None:
            raise ValueError(
                "val_type=group 时必须提供 groups"
            )
        gss = GroupShuffleSplit(
            n_splits=1,
            test_size=val_size,
            random_state=seed,
        )
        train_rel, val_rel = next(
            gss.split(trainval_idx, groups=groups[trainval_idx])
        )
        # GroupShuffleSplit 返回的是相对 trainval_idx 的位置，
        # 必须映射回原始样本索引，否则 train/val 会与 test 重叠。
        train_idx = trainval_idx[train_rel]
        val_idx = trainval_idx[val_rel]
    else:
        raise ValueError(
            f"未知验证集划分类型: {split_cfg['val_type']}"
        )

    return {
        "train": np.sort(train_idx),
        "val": np.sort(val_idx),
        "test": np.sort(test_idx),
    }
