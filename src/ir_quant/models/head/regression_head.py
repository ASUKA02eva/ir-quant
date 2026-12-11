import torch
import torch.nn as nn


class RegressionHead(nn.Module):
    def __init__(self, in_channels: int, n_targets: int, dropout: float = 0.2):
        super().__init__()

        if in_channels <= 0:
            raise ValueError(f"in_channels 必须为正整数，实际为 {in_channels}")
        if n_targets <= 0:
            raise ValueError(f"n_targets 必须为正整数，实际为 {n_targets}")
        if not 0 <= dropout < 1:
            raise ValueError(f"dropout 必须在 [0, 1) 内，实际为 {dropout}")

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # 全局平均池化，将序列压缩为1个点
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_channels, n_targets),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)
