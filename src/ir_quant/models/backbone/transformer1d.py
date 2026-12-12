import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """按当前 token 数动态生成正弦位置编码，支持不同光谱长度。"""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model 必须为正整数，实际为 {d_model}")
        if not 0 <= dropout < 1:
            raise ValueError(f"dropout 必须在 [0, 1) 内，实际为 {dropout}")

        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"位置编码输入应为 [batch, tokens, d_model]，实际为 {tuple(x.shape)}"
            )
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"最后一维应为 d_model={self.d_model}，实际为 {x.shape[-1]}"
            )

        length = x.shape[1]
        position = torch.arange(
            length, dtype=torch.float32, device=x.device
        ).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(
                0, self.d_model, 2, dtype=torch.float32, device=x.device
            )
            * (-math.log(10000.0) / self.d_model)
        )

        pe = torch.zeros(
            1, length, self.d_model, dtype=x.dtype, device=x.device
        )
        pe[0, :, 0::2] = torch.sin(position * div_term)
        half_even = pe[0, :, 1::2].shape[-1]
        pe[0, :, 1::2] = torch.cos(position * div_term[:half_even])
        return self.dropout(x + pe)


class Transformer1DBackbone(nn.Module):
    """一维光谱 Transformer：patch embedding + 位置编码 + encoder。"""

    def __init__(
        self,
        in_channels: int = 1,
        patch_size: int = 8,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()

        if in_channels <= 0:
            raise ValueError(f"in_channels 必须为正整数，实际为 {in_channels}")
        if patch_size <= 0:
            raise ValueError(f"patch_size 必须为正整数，实际为 {patch_size}")
        if d_model <= 0:
            raise ValueError(f"d_model 必须为正整数，实际为 {d_model}")
        if nhead <= 0:
            raise ValueError(f"nhead 必须为正整数，实际为 {nhead}")
        if d_model % nhead != 0:
            raise ValueError(
                f"d_model={d_model} 必须能被 nhead={nhead} 整除"
            )
        if num_layers <= 0:
            raise ValueError(f"num_layers 必须为正整数，实际为 {num_layers}")
        if dim_feedforward <= 0:
            raise ValueError(
                f"dim_feedforward 必须为正整数，实际为 {dim_feedforward}"
            )
        if not 0 <= dropout < 1:
            raise ValueError(f"dropout 必须在 [0, 1) 内，实际为 {dropout}")

        self.in_channels = in_channels
        self.patch_size = patch_size
        self.d_model = d_model
        self.min_input_length = patch_size

        self.patch_embed = nn.Conv1d(
            in_channels,
            d_model,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.positional_encoding = SinusoidalPositionalEncoding(
            d_model=d_model, dropout=dropout
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.out_channels = d_model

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
                f"输入光谱长度至少为 {self.min_input_length}，实际为 {x.shape[-1]}"
            )

        tokens = self.patch_embed(x)
        tokens = tokens.transpose(1, 2)
        tokens = self.positional_encoding(tokens)
        tokens = self.encoder(tokens)
        return tokens.transpose(1, 2)
