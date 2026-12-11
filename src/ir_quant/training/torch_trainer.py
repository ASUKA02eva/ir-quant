import os

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    ReduceLROnPlateau,
    StepLR,
)
from typing import Dict

from ir_quant.evaluation.metrics import calculate_metrics
from ir_quant.evaluation.plots import plot_training_curves
from ir_quant.experiment import ExperimentWorkspace
from ir_quant.training.checkpoint import load_checkpoint, save_checkpoint
from ir_quant.training.logger import get_logger


class TorchTrainer:
    def __init__(
        self,
        model: nn.Module,
        dataloaders: Dict,
        train_cfg: Dict,
        exp_dir: str,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.dataloaders = dataloaders
        self.cfg = train_cfg
        self.device = device

        # 输出子目录
        self.workspace = ExperimentWorkspace(exp_dir).ensure()
        self.exp_dir = str(self.workspace.exp_dir)
        self.ckpt_dir = str(self.workspace.checkpoints_dir)
        self.log_dir = str(self.workspace.logs_dir)

        # 日志
        self.logger = get_logger(
            self.log_dir, exp_name=self.workspace.exp_dir.name
        )

        # 损失函数
        self.criterion = self._build_criterion(train_cfg.get("loss", "mse"))

        # 多目标 loss 的标签标准化统计量（只用于 loss，不影响模型输出和指标）
        self.target_mean = None
        self.target_std = None
        if train_cfg.get("normalize_targets", True):
            y_train = np.asarray(self.dataloaders["train"].dataset.y, dtype=np.float64)
            if y_train.ndim == 1:
                y_train = y_train[:, None]
            mean = y_train.mean(axis=0)
            std = y_train.std(axis=0)
            std = np.where(std < 1e-8, 1.0, std)
            self.target_mean = torch.tensor(mean, dtype=torch.float32, device=self.device)
            self.target_std = torch.tensor(std, dtype=torch.float32, device=self.device)

        # 优化器
        opt_name = str(train_cfg["optimizer"]).lower()
        lr = float(train_cfg["learning_rate"])
        wd = float(train_cfg.get("weight_decay", 0.0))
        if opt_name == "adam":
            self.optimizer = Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        elif opt_name == "adamw":
            self.optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        elif opt_name == "sgd":
            self.optimizer = SGD(
                self.model.parameters(),
                lr=lr,
                momentum=float(train_cfg.get("momentum", 0.9)),
                weight_decay=wd,
            )
        else:
            raise ValueError(f"不支持的优化器: {opt_name}")

        # 早停配置
        self.early_stop_cfg = train_cfg.get("early_stop", {}) or {}
        self.mode = self.early_stop_cfg.get("mode", "min")
        if self.mode not in {"min", "max"}:
            raise ValueError(f"early_stop.mode 只能是 min 或 max，实际为 {self.mode}")
        self.best_metric = float("inf") if self.mode == "min" else -float("inf")
        self.patience_counter = 0
        
        self.history = {
            "train_loss": [], "val_loss": [],
            "train_rmse": [], "val_rmse": [],
            "train_r2": [], "val_r2": []
        }
        self.fig_dir = str(self.workspace.figures_dir)
        
        self.best_path = os.path.join(self.ckpt_dir, "best.pt")
        self.last_path = os.path.join(self.ckpt_dir, "last.pt")

        # 学习率调度器
        self.scheduler = self._build_scheduler(train_cfg)

    @staticmethod
    def _build_criterion(loss_name: str) -> nn.Module:
        loss_name = str(loss_name).lower()
        if loss_name == "mse":
            return nn.MSELoss()
        if loss_name == "mae":
            return nn.L1Loss()
        if loss_name == "huber":
            return nn.HuberLoss()
        raise ValueError(f"不支持的损失函数: {loss_name}")

    def _build_scheduler(self, train_cfg: Dict):
        sched_cfg = train_cfg.get("lr_scheduler", {}) or {}
        if not sched_cfg.get("enable", False):
            return None

        sched_type = str(sched_cfg.get("type", "reduce_lr")).lower()
        if sched_type == "reduce_lr":
            return ReduceLROnPlateau(
                self.optimizer,
                mode=self.mode,
                patience=int(sched_cfg.get("patience", 10)),
                factor=float(sched_cfg.get("factor", 0.5)),
                min_lr=float(sched_cfg.get("min_lr", 0.0)),
            )
        if sched_type == "cosine":
            return CosineAnnealingLR(
                self.optimizer,
                T_max=int(train_cfg.get("max_epochs", 100)),
                eta_min=float(sched_cfg.get("min_lr", 0.0)),
            )
        if sched_type == "step":
            return StepLR(
                self.optimizer,
                step_size=int(sched_cfg.get("step_size", 10)),
                gamma=float(sched_cfg.get("factor", 0.5)),
            )
        raise ValueError(f"不支持的学习率调度器: {sched_type}")

    def _compute_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.target_mean is not None:
            pred = (pred - self.target_mean) / self.target_std
            target = (target - self.target_mean) / self.target_std
        return self.criterion(pred, target)

    def _train_one_epoch(self) -> Dict:
        """单轮训练"""
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        all_preds, all_labels = [], []

        for batch_x, batch_y in self.dataloaders["train"]:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            self.optimizer.zero_grad()
            pred = self.model(batch_x)
            loss = self._compute_loss(pred, batch_y)
            loss.backward()
            self.optimizer.step()

            batch_size = batch_x.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            all_preds.append(pred.detach())
            all_labels.append(batch_y.detach())

        # 计算整体指标（原始量纲）
        all_preds = torch.cat(all_preds, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        metrics = calculate_metrics(all_labels, all_preds)
        metrics["loss"] = total_loss / max(total_samples, 1)
        return metrics

    @torch.no_grad()
    def _val_one_epoch(self) -> Dict:
        """单轮验证"""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        all_preds, all_labels = [], []

        for batch_x, batch_y in self.dataloaders["val"]:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            pred = self.model(batch_x)
            loss = self._compute_loss(pred, batch_y)

            batch_size = batch_x.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            all_preds.append(pred)
            all_labels.append(batch_y)

        all_preds = torch.cat(all_preds, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        metrics = calculate_metrics(all_labels, all_preds)
        metrics["loss"] = total_loss / max(total_samples, 1)
        return metrics

    @staticmethod
    def _metric_key(monitor: str) -> str:
        """把配置里的 val_rmse 映射成 metrics 里的 rmse。"""
        return monitor[4:] if monitor.startswith("val_") else monitor

    def _log_epoch(self, epoch: int, train_metrics: Dict, val_metrics: Dict) -> None:
        self.logger.info(
            "Epoch %03d | Train Loss: %.4f RMSE: %.4f R2: %.4f | "
            "Val Loss: %.4f RMSE: %.4f R2: %.4f",
            epoch,
            train_metrics["loss"],
            train_metrics["rmse"],
            train_metrics["r2"],
            val_metrics["loss"],
            val_metrics["rmse"],
            val_metrics["r2"],
        )

    def _record_history(self, train_metrics: Dict, val_metrics: Dict) -> None:
        self.history["train_loss"].append(train_metrics["loss"])
        self.history["val_loss"].append(val_metrics["loss"])
        self.history["train_rmse"].append(train_metrics["rmse"])
        self.history["val_rmse"].append(val_metrics["rmse"])
        self.history["train_r2"].append(train_metrics["r2"])
        self.history["val_r2"].append(val_metrics["r2"])

    def _step_scheduler(self, current_metric: float) -> None:
        if isinstance(self.scheduler, ReduceLROnPlateau):
            self.scheduler.step(current_metric)
        elif self.scheduler is not None:
            self.scheduler.step()

    def _update_best(self, current_metric: float) -> bool:
        is_best = False
        if self.mode == "min" and current_metric < self.best_metric:
            self.best_metric = current_metric
            is_best = True
            self.patience_counter = 0
        elif self.mode == "max" and current_metric > self.best_metric:
            self.best_metric = current_metric
            is_best = True
            self.patience_counter = 0
        else:
            self.patience_counter += 1
        return is_best

    def _save_epoch(self, epoch: int, current_metric: float, is_best: bool) -> None:
        save_checkpoint(
            self.model,
            self.optimizer,
            epoch,
            current_metric,
            self.last_path,
            is_best=is_best,
            scheduler=self.scheduler,
        )

    def _finish_training(self, monitor: str) -> None:
        if self.history["train_loss"]:
            try:
                plot_training_curves(self.history, self.fig_dir)
            except Exception as e:
                self.logger.warning("训练曲线绘制失败: %s", e)

        if os.path.exists(self.best_path):
            best_info = load_checkpoint(
                self.model, self.best_path, device=self.device
            )
            self.logger.info(
                "已加载最优权重 | epoch=%d | %s=%.4f",
                best_info["epoch"],
                monitor,
                best_info["metric"],
            )
        self.logger.info(
            "训练结束 | 最佳验证 %s: %.4f", monitor, self.best_metric
        )

    def close(self) -> None:
        """关闭日志文件句柄，释放 Windows 下的文件占用。"""
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)

    def train(self):
        """完整训练循环。"""
        max_epochs = int(self.cfg["max_epochs"])
        monitor = str(self.early_stop_cfg.get("monitor", "val_rmse"))
        metric_key = self._metric_key(monitor)
        early_stop_enable = bool(self.early_stop_cfg.get("enable", True))
        early_stop_patience = int(self.early_stop_cfg.get("patience", 30))

        self.logger.info(
            "开始训练 | 总轮次: %d | 监控指标: %s (metrics[%s]) | 模式: %s",
            max_epochs,
            monitor,
            metric_key,
            self.mode,
        )

        for epoch in range(1, max_epochs + 1):
            train_metrics = self._train_one_epoch()
            val_metrics = self._val_one_epoch()

            if metric_key not in val_metrics:
                raise KeyError(
                    f"监控指标 {monitor} 对应 metrics['{metric_key}'] 不存在；"
                    f"当前可用指标: {sorted(val_metrics.keys())}"
                )
            current_metric = float(val_metrics[metric_key])

            self._log_epoch(epoch, train_metrics, val_metrics)
            self._record_history(train_metrics, val_metrics)
            self._step_scheduler(current_metric)
            is_best = self._update_best(current_metric)
            self._save_epoch(epoch, current_metric, is_best)

            if (
                early_stop_enable
                and self.patience_counter >= early_stop_patience
            ):
                self.logger.info(
                    "早停触发 | 最佳 %s: %.4f", monitor, self.best_metric
                )
                break

        self._finish_training(monitor)


# 向后兼容旧名称
DeepModelTrainer = TorchTrainer
Trainer = TorchTrainer
