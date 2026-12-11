import torch.nn as nn

from .backbone import CNN1DBackbone
from .head import RegressionHead


def build_cnn1d(model_cfg: dict, n_targets: int = None) -> nn.Module:
    """构建 cnn1d 模型（一维卷积网络）。"""
    if not isinstance(n_targets, int) or n_targets <= 0:
        raise ValueError(f"n_targets 必须为正整数，实际为 {n_targets!r}")

    backbone = CNN1DBackbone(
        in_channels=model_cfg.get("in_channels", 1),
        base_channels=model_cfg.get("base_channels", 16),
        num_layers=model_cfg.get("num_layers", 4),
        kernel_size=model_cfg.get("kernel_size", 5),
        dropout=model_cfg.get("dropout", 0.1),
    )
    head = RegressionHead(
        in_channels=backbone.out_channels,
        n_targets=n_targets,
        dropout=model_cfg.get("head_dropout", 0.2),
    )
    return nn.Sequential(backbone, head)
