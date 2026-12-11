from pathlib import Path

import numpy as np
import torch

from ir_quant.config import DATA_PROCESSED_DIR, load_yaml
from ir_quant.data.transforms import apply_preprocessing
from ir_quant.models.build_model import build_model
from ir_quant.training.checkpoint import load_checkpoint

from .report import (
    print_comparison,
    print_predictions,
    print_spectrum as print_spectrum_report,
)
from .spectrum_io import read_spectrum_file
from .true_values import find_true_values_file, load_true_values


class TorchSpectrumPredictor:
    def __init__(
        self,
        exp_dir: str,
        device: str = "cuda",
        print_spectrum: bool = False,
    ):
        """
        初始化推理器：加载配置、模型权重、预处理参数
        :param exp_dir: 训练生成的实验目录，如 outputs/exp_xxx
        :param print_spectrum: 是否打印输入光谱的原始值
        """
        self.exp_dir = str(Path(exp_dir).resolve())
        self.device = device
        self.print_spectrum = print_spectrum

        # 1. 加载训练备份的配置
        config_files = {
            "dataset_cfg": "dataset_config.yaml",
            "model_cfg": "model_config.yaml",
        }
        for attr, filename in config_files.items():
            path = Path(self.exp_dir) / filename
            if not path.exists():
                raise FileNotFoundError(f"实验目录缺少配置文件: {path}")
            setattr(self, attr, load_yaml(path))

        # 2. 加载预处理参数（训练集拟合的统计量，必须复用）
        processed_dir = DATA_PROCESSED_DIR / self.dataset_cfg["name"]
        pre_params_path = processed_dir / "preprocess_params.npy"
        if not pre_params_path.exists():
            raise FileNotFoundError(f"未找到预处理参数: {pre_params_path}")
        self.pre_params = np.load(
            pre_params_path, allow_pickle=True
        ).item()
        self.method_order = self.pre_params["method_order"]

        # 训练光谱长度，用于推理前校验
        x_train_path = processed_dir / "X_train.npy"
        self.spectral_len = None
        if x_train_path.exists():
            self.spectral_len = int(
                np.load(x_train_path, mmap_mode="r").shape[1]
            )
        elif "mean" in self.pre_params:
            self.spectral_len = int(
                np.asarray(self.pre_params["mean"]).shape[-1]
            )

        # 目标数优先从训练标签读取；元数据标签名作为显示名称
        y_train_path = processed_dir / "y_train.npy"
        if not y_train_path.exists():
            raise FileNotFoundError(f"未找到训练标签: {y_train_path}")
        y_train = np.load(y_train_path)
        n_targets = int(y_train.shape[1]) if y_train.ndim > 1 else 1

        meta_path = processed_dir / "meta.npy"
        if not meta_path.exists():
            raise FileNotFoundError(f"未找到预处理元数据: {meta_path}")
        meta = np.load(meta_path, allow_pickle=True).item()

        raw_names = meta.get("label_names")
        if raw_names is not None:
            self.target_names = [
                str(name).strip() for name in np.asarray(raw_names).ravel()
            ]
        else:
            self.target_names = [f"target_{i}" for i in range(n_targets)]

        if len(self.target_names) != n_targets:
            raise ValueError(
                f"标签名数量 {len(self.target_names)} 与训练标签列数 {n_targets} 不一致"
            )

        # 3. 构建并加载模型
        self.model = build_model(self.model_cfg, n_targets).to(device)
        best_ckpt = Path(self.exp_dir) / "checkpoints" / "best.pt"
        if not best_ckpt.exists():
            raise FileNotFoundError(f"未找到最优权重: {best_ckpt}")
        load_checkpoint(self.model, str(best_ckpt), device=device)
        self.model.eval()

        print(
            f"推理器初始化完成 | 模型: {self.model_cfg['name']} | "
            f"数据集: {self.dataset_cfg['name']}"
        )
        print(f"预测组分: {', '.join(self.target_names)}\n")

    def preprocess_single(self, spectrum: np.ndarray) -> np.ndarray:
        """对单条原始光谱执行与训练一致的预处理。"""
        x = np.asarray(spectrum, dtype=np.float32).reshape(1, -1)

        if self.spectral_len is not None and x.shape[1] != self.spectral_len:
            raise ValueError(
                f"输入光谱长度 {x.shape[1]} 与训练长度 {self.spectral_len} 不一致"
            )
        if not np.isfinite(x).all():
            raise ValueError("输入光谱包含 NaN 或 Inf")

        x = apply_preprocessing(
            x,
            method_order=self.method_order,
            params=self.pre_params,
            sg_params=self.dataset_cfg.get("preprocess_params", {}),
        )
        return np.asarray(x, dtype=np.float32).reshape(-1)

    # 兼容旧的私有方法调用
    _preprocess_single = preprocess_single

    def _print_spectrum(self, spectrum: np.ndarray) -> None:
        print_spectrum_report(spectrum)

    @torch.no_grad()
    def predict(self, spectrum: np.ndarray) -> dict:
        """
        预测单条光谱的组分含量
        :param spectrum: 原始光谱数组，形状 [波长数]
        :return: 组分名到预测值的字典
        """
        spectrum = np.asarray(spectrum, dtype=np.float32).reshape(-1)
        if spectrum.size == 0:
            raise ValueError("输入光谱为空")
        if self.print_spectrum:
            self._print_spectrum(spectrum)

        x_proc = self.preprocess_single(spectrum)
        x_tensor = (
            torch.from_numpy(x_proc)
            .float()
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device)
        )
        pred = self.model(x_tensor).cpu().numpy().flatten()

        if pred.size != len(self.target_names):
            raise RuntimeError(
                f"模型输出维度 {pred.size} 与目标名称数 {len(self.target_names)} 不一致"
            )
        return {
            name: float(val) for name, val in zip(self.target_names, pred)
        }

    def predict_from_file(
        self,
        file_path: str,
        has_header=None,
        true_values_path=None,
    ) -> dict:
        """从文件读取单条光谱并预测，支持 .npy 和 .csv。"""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"光谱文件不存在: {file_path}")
        print(f"光谱文件: {path}")

        spectrum = read_spectrum_file(str(path), has_header=has_header)
        result = self.predict(spectrum)

        if true_values_path:
            true_path = Path(true_values_path)
            if not true_path.exists():
                raise FileNotFoundError(f"真实值文件不存在: {true_path}")
        else:
            true_path = find_true_values_file(path)

        if true_path is not None:
            print(f"真实值文件: {true_path}")
            true_values = load_true_values(true_path, self.target_names)
            print_comparison(result, true_values, self.target_names)
        else:
            expected_path = path.with_name(path.stem + "_true.json")
            print(
                f"未找到真实值文件（期望: {expected_path}）；仅输出预测值。"
                "可用 --true-values 指定 JSON/NPY/CSV。"
            )
            print_predictions(result, self.target_names)

        return result

# 向后兼容旧名称
SpectrumPredictor = TorchSpectrumPredictor

