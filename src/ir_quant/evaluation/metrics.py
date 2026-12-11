import numpy as np
import torch
from typing import Dict, Optional, Sequence

_EPS = 1e-12


def _to_numpy_2d(value, name: str) -> np.ndarray:
    """把 tensor/array 统一成 [样本数, 目标数] 的 float64 数组。"""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()

    value = np.asarray(value)
    if value.ndim == 1:
        value = value[:, None]
    if value.ndim != 2:
        raise ValueError(f"{name} 应为二维 [样本数, 目标数]，实际为 {value.shape}")
    if not np.issubdtype(value.dtype, np.number):
        raise TypeError(f"{name} 必须是数值数组，实际 dtype 为 {value.dtype}")

    return value.astype(np.float64, copy=False)


def _check_pair(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    yt = _to_numpy_2d(y_true, "y_true")
    yp = _to_numpy_2d(y_pred, "y_pred")

    if yt.shape != yp.shape:
        raise ValueError(f"y_true 与 y_pred 形状不一致: {yt.shape} vs {yp.shape}")
    if yt.shape[0] == 0:
        raise ValueError("y_true/y_pred 不能为空")

    return yt, yp


class MetricAccumulator:
    """
    回归指标累加器，用于在 epoch 级别汇总指标。

    不要对每个 batch 分别算 R²/RPD 再求平均，那样会失真；
    应在每个 batch 调用 update()，epoch 结束时调用 compute()。
    """

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.n_samples = 0
        self.n_targets: Optional[int] = None
        self.sum_sq_error: Optional[np.ndarray] = None
        self.sum_abs_error: Optional[np.ndarray] = None
        self.sum_y: Optional[np.ndarray] = None
        self.sum_sq_y: Optional[np.ndarray] = None

    def update(self, y_true, y_pred) -> None:
        yt, yp = _check_pair(y_true, y_pred)
        n_samples, n_targets = yt.shape

        if self.n_targets is None:
            self.n_targets = n_targets
            self.sum_sq_error = np.zeros(n_targets, dtype=np.float64)
            self.sum_abs_error = np.zeros(n_targets, dtype=np.float64)
            self.sum_y = np.zeros(n_targets, dtype=np.float64)
            self.sum_sq_y = np.zeros(n_targets, dtype=np.float64)
        elif self.n_targets != n_targets:
            raise ValueError(
                f"目标数不一致: 之前为 {self.n_targets}，当前为 {n_targets}"
            )

        err = yt - yp
        self.sum_sq_error += np.sum(err * err, axis=0)
        self.sum_abs_error += np.sum(np.abs(err), axis=0)
        self.sum_y += np.sum(yt, axis=0)
        self.sum_sq_y += np.sum(yt * yt, axis=0)
        self.n_samples += n_samples

    def _per_target_values(self):
        """返回逐目标的 rmse/mae/r2/rpd 以及总平方和。"""
        if self.n_samples == 0 or self.n_targets is None:
            raise RuntimeError("MetricAccumulator 尚未 update 任何数据")

        n = self.n_samples
        mean = self.sum_y / n

        # ss_tot = sum((y - mean)^2)
        ss_tot = self.sum_sq_y - n * mean * mean
        ss_tot = np.maximum(ss_tot, 0.0)

        mse = self.sum_sq_error / n
        rmse = np.sqrt(mse)
        mae = self.sum_abs_error / n

        r2 = np.empty(self.n_targets, dtype=np.float64)
        for i in range(self.n_targets):
            if ss_tot[i] > _EPS:
                r2[i] = 1.0 - self.sum_sq_error[i] / ss_tot[i]
            else:
                # 常量目标：完全预测正确记 1，否则记 0
                r2[i] = 1.0 if self.sum_sq_error[i] <= _EPS else 0.0

        if n > 1:
            sd = np.sqrt(ss_tot / (n - 1))
        else:
            sd = np.zeros(self.n_targets, dtype=np.float64)

        rpd = sd / (rmse + _EPS)
        return rmse, mae, r2, rpd, ss_tot

    def compute_per_target(
        self, target_names: Optional[Sequence[str]] = None
    ) -> Dict[str, Dict[str, float]]:
        """按目标分别返回指标，RPD 为每个目标各自的 SD/RMSE。"""
        rmse, mae, r2, rpd, _ = self._per_target_values()

        if target_names is not None and len(target_names) != self.n_targets:
            raise ValueError(
                f"target_names 长度 {len(target_names)} 与目标数 {self.n_targets} 不一致"
            )

        result = {}
        for i in range(self.n_targets):
            name = target_names[i] if target_names is not None else f"target_{i}"
            result[name] = {
                "rmse": float(rmse[i]),
                "mae": float(mae[i]),
                "r2": float(r2[i]),
                "rpd": float(rpd[i]),
            }
        return result

    def compute(self) -> Dict[str, float]:
        """
        返回多目标汇总指标。

        - rmse/mae/r2/rpd: 各目标指标的宏平均（每个目标权重相同）
        - rmse_pooled / mae_pooled: 所有目标、所有样本混合计算
        - r2_pooled: 按各目标 SS_tot 加权的多输出 R²
          （等价于 sklearn 的 multioutput="variance_weighted"，
          不是把所有目标拼平后按全局均值计算）
        """
        rmse, mae, r2, rpd, ss_tot = self._per_target_values()

        metrics = {
            "rmse": float(np.mean(rmse)),
            "mae": float(np.mean(mae)),
            "r2": float(np.mean(r2)),
            "rpd": float(np.mean(rpd)),
        }

        total_n = self.n_samples * self.n_targets
        total_sq_error = float(np.sum(self.sum_sq_error))
        total_abs_error = float(np.sum(self.sum_abs_error))
        total_ss_tot = float(np.sum(ss_tot))

        metrics["rmse_pooled"] = float(np.sqrt(total_sq_error / total_n))
        metrics["mae_pooled"] = float(total_abs_error / total_n)
        if total_ss_tot > _EPS:
            metrics["r2_pooled"] = float(1.0 - total_sq_error / total_ss_tot)
        else:
            metrics["r2_pooled"] = 1.0 if total_sq_error <= _EPS else 0.0

        return metrics


def calculate_metrics(y_true, y_pred) -> Dict[str, float]:
    """
    计算多目标回归指标（宏平均 + pooled）。

    多输出时请优先看 rmse/mae/r2/rpd 的宏平均，或直接使用
    calculate_metrics_per_target() 查看每个目标的结果。
    """
    acc = MetricAccumulator()
    acc.update(y_true, y_pred)
    return acc.compute()


def calculate_metrics_per_target(
    y_true, y_pred, target_names: Optional[Sequence[str]] = None
) -> Dict[str, Dict[str, float]]:
    """按目标分别计算 RMSE/MAE/R²/RPD，用于最终测试报告。"""
    acc = MetricAccumulator()
    acc.update(y_true, y_pred)
    return acc.compute_per_target(target_names)
