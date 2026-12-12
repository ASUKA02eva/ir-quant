import torch.nn as nn

from .backbone import Transformer1DBackbone
from .head import RegressionHead


def build_transformer1d(model_cfg: dict, n_targets: int = None) -> nn.Module:
    """构建 transformer1d 模型。"""
    if not isinstance(n_targets, int) or n_targets <= 0:
        raise ValueError(f"n_targets 必须为正整数，实际为 {n_targets!r}")

    backbone = Transformer1DBackbone(
        in_channels=model_cfg.get("in_channels", 1),
        patch_size=model_cfg.get("patch_size", 8),
        d_model=model_cfg.get("d_model", 64),
        nhead=model_cfg.get("nhead", 4),
        num_layers=model_cfg.get("num_layers", 3),
        dim_feedforward=model_cfg.get("dim_feedforward", 128),
        dropout=model_cfg.get("dropout", 0.1),
    )
    head = RegressionHead(
        in_channels=backbone.out_channels,
        n_targets=n_targets,
        dropout=model_cfg.get("head_dropout", 0.2),
    )
    return nn.Sequential(backbone, head)
