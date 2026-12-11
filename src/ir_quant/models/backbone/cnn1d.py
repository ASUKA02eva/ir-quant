import torch
import torch.nn as nn


class CNN1DBackbone(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 16,
        num_layers: int = 4,
        kernel_size: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()

        if in_channels <= 0:
            raise ValueError(f"in_channels 必须为正整数，实际为 {in_channels}")
        if base_channels <= 0:
            raise ValueError(f"base_channels 必须为正整数，实际为 {base_channels}")
        if num_layers <= 0:
            raise ValueError(f"num_layers 必须为正整数，实际为 {num_layers}")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size 必须为正奇数，实际为 {kernel_size}")
        if not 0 <= dropout < 1:
            raise ValueError(f"dropout 必须在 [0, 1) 内，实际为 {dropout}")

        self.in_channels = in_channels
        self.num_layers = num_layers
        # 每层 MaxPool1d(2)，输入长度至少为 2^num_layers，否则池化后会变成 0
        self.min_input_length = 2 ** num_layers

        layers = []
        cur_channels = in_channels
        for i in range(num_layers):
            out_channels = base_channels * (2 ** i)
            layers += [
                nn.Conv1d(
                    cur_channels,
                    out_channels,
                    kernel_size,
                    padding=kernel_size // 2,
                ),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
                nn.Dropout(dropout),
            ]
            cur_channels = out_channels

        self.conv_layers = nn.Sequential(*layers)
        self.out_channels = cur_channels  # 输出通道数，给回归头用

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"输入应为 [batch, channels, length]，实际为 {tuple(x.shape)}"
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"输入通道数应为 {self.in_channels}，实际为 {x.shape[1]}"
            )
        if x.shape[-1] < self.min_input_length:
            raise ValueError(
                f"输入光谱长度至少为 {self.min_input_length}，实际为 {x.shape[-1]}；"
                "可减少 num_layers 或使用更长的光谱"
            )
        return self.conv_layers(x)
