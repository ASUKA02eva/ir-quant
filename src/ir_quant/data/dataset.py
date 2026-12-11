import os
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple

class SpectralDataset(Dataset):
    """
    光谱回归数据集，读取预处理后的npy文件
    输入形状: [样本数, 波长数]
    输出光谱形状: [1, 波长数] （增加通道维，适配1D模型）
    输出标签形状: [目标数]
    """
    def __init__(self, data_dir: str, split: str = "train"):
        """
        :param data_dir: 预处理后数据目录，如 data/processed/cgl
        :param split: 划分类型，可选 train/val/test
        """
        super().__init__()
        self.split = split
        
        # 加载对应划分的光谱和标签
        x_path = os.path.join(data_dir, f"X_{split}.npy")
        y_path = os.path.join(data_dir, f"y_{split}.npy")
        self.X = np.load(x_path)
        self.y = np.load(y_path)
        
        # 维度校验
        if self.X.ndim != 2:
            raise ValueError(
                f"{split}集光谱应为二维 [样本数, 波长数]，实际为 {self.X.shape}"
            )
        if self.y.ndim == 1:
            # 兼容单目标标签保存为 [样本数] 的情况
            self.y = self.y[:, None]
        elif self.y.ndim != 2:
            raise ValueError(
                f"{split}集标签应为一维或二维，实际为 {self.y.shape}"
            )
        if len(self.X) != len(self.y):
            raise ValueError(
                f"{split}集光谱与标签样本数不匹配: "
                f"X={len(self.X)}, y={len(self.y)}"
            )
        
        self.n_samples = len(self.X)
        self.spectral_len = self.X.shape[1]
        self.n_targets = self.y.shape[1]

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # 增加通道维度：[波长数] -> [1, 波长数]
        x = torch.from_numpy(self.X[index]).float().unsqueeze(0)
        y = torch.from_numpy(self.y[index]).float()
        return x, y
