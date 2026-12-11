"""torch 模型评估实现。"""

from pathlib import Path

import numpy as np
import torch

from ir_quant.config import PROJECT_ROOT, load_yaml
from ir_quant.data.dataloader import get_dataloaders
from ir_quant.experiment import (
    ExperimentWorkspace,
    plot_predictions,
    save_metrics_report,
    save_predictions,
)
from ir_quant.evaluation.metrics import (
    calculate_metrics,
    calculate_metrics_per_target,
)
from ir_quant.models.build_model import build_model
from ir_quant.training.checkpoint import load_checkpoint


class TorchEvaluator:
    def __init__(self, exp_dir: str, device: str = "cuda"):
        self.workspace = ExperimentWorkspace(exp_dir).ensure()
        self.exp_dir = str(self.workspace.exp_dir)
        self.result_dir = str(self.workspace.results_dir)
        self.device = device

        # 从实验目录读取备份配置，保证与训练参数完全一致
        config_files = {
            "dataset_cfg": "dataset_config.yaml",
            "model_cfg": "model_config.yaml",
            "train_cfg": "train_config.yaml",
        }
        for attr, filename in config_files.items():
            path = self.workspace.exp_dir / filename
            if not path.exists():
                raise FileNotFoundError(f"实验目录缺少配置文件: {path}")
            setattr(self, attr, load_yaml(path))

        # 项目根目录固定为 test.py 所在目录
        self.root_dir = str(PROJECT_ROOT)

        # 构建测试数据加载器
        dataloaders = get_dataloaders(
            self.dataset_cfg, self.train_cfg, root_dir=self.root_dir
        )
        self.test_loader = dataloaders["test"]

        # 构建模型
        n_targets = self.test_loader.dataset.n_targets
        self.model = build_model(self.model_cfg, n_targets).to(device)

        # 加载训练最优权重（best.pt）
        best_ckpt_path = self.workspace.checkpoints_dir / "best.pt"
        if not best_ckpt_path.exists():
            raise FileNotFoundError(f"未找到最优权重: {best_ckpt_path}")
        load_checkpoint(self.model, str(best_ckpt_path), device=device)
        print(f"已加载最优权重: {best_ckpt_path}")

        # 读取组分名称（从预处理保存的元数据中获取）
        meta_path = (
            Path(self.root_dir)
            / "data"
            / "processed"
            / self.dataset_cfg["name"]
            / "meta.npy"
        )
        if not meta_path.exists():
            raise FileNotFoundError(f"未找到预处理元数据: {meta_path}")
        self.meta = np.load(meta_path, allow_pickle=True).item()

        raw_names = self.meta.get("label_names")
        if raw_names is None:
            self.target_names = [f"target_{i}" for i in range(n_targets)]
        else:
            self.target_names = [
                str(name).strip() for name in np.asarray(raw_names).ravel()
            ]
        if len(self.target_names) != n_targets:
            raise ValueError(
                f"标签名数量 {len(self.target_names)} 与模型目标数 {n_targets} 不一致"
            )

    @torch.no_grad()
    def _predict_test_set(self):
        self.model.eval()
        all_preds = []
        all_labels = []

        for batch_x, batch_y in self.test_loader:
            batch_x = batch_x.to(self.device)
            pred = self.model(batch_x)
            all_preds.append(pred.cpu())
            all_labels.append(batch_y.cpu())

        if not all_preds:
            raise RuntimeError("测试集为空，无法计算指标")

        return torch.cat(all_labels, dim=0), torch.cat(all_preds, dim=0)

    def _compute_metrics(self, all_labels, all_preds):
        global_metrics = calculate_metrics(all_labels, all_preds)
        global_metrics["rmse_macro"] = global_metrics.pop("rmse")
        global_metrics["mae_macro"] = global_metrics.pop("mae")
        global_metrics["r2_macro"] = global_metrics.pop("r2")
        global_metrics["rpd_macro"] = global_metrics.pop("rpd")
        global_metrics["rmsep"] = global_metrics.pop("rmse_pooled")

        per_target_metrics = calculate_metrics_per_target(
            all_labels, all_preds, self.target_names
        )
        for metrics in per_target_metrics.values():
            metrics["rmsep"] = metrics.pop("rmse")
        return global_metrics, per_target_metrics

    @staticmethod
    def _print_metrics(global_metrics, per_target_metrics):
        print("\n" + "=" * 55)
        print("【测试集全局指标】")
        print(f"  RMSEP (pooled): {global_metrics['rmsep']:.4f}")
        print(f"  RMSE  (macro) : {global_metrics['rmse_macro']:.4f}")
        print(f"  MAE   (macro) : {global_metrics['mae_macro']:.4f}")
        print(f"  MAE   (pooled): {global_metrics['mae_pooled']:.4f}")
        print(f"  R2    (macro) : {global_metrics['r2_macro']:.4f}")
        print(f"  R2    (pooled): {global_metrics['r2_pooled']:.4f}")
        print(f"  RPD   (macro) : {global_metrics['rpd_macro']:.4f}")
        print("=" * 55)
        print("\n【分组分测试指标】")
        for name, metrics in per_target_metrics.items():
            print(f"\n  -> {name}")
            print(f"     RMSEP: {metrics['rmsep']:.4f}")
            print(f"     MAE  : {metrics['mae']:.4f}")
            print(f"     R2   : {metrics['r2']:.4f}")
            print(f"     RPD  : {metrics['rpd']:.4f}")
        print("=" * 55 + "\n")

    def _save_outputs(
        self, all_labels, all_preds, global_metrics, per_target_metrics
    ):
        save_predictions(
            self.result_dir, all_labels.numpy(), all_preds.numpy()
        )
        save_metrics_report(
            self.result_dir,
            global_metrics=global_metrics,
            per_target_metrics=per_target_metrics,
            target_names=self.target_names,
            n_samples=int(all_labels.shape[0]),
        )

        print(f"所有测试结果已保存至: {self.result_dir}")

        try:
            plot_predictions(
                str(self.workspace.figures_dir),
                y_true=all_labels.numpy(),
                y_pred=all_preds.numpy(),
                target_names=self.target_names,
            )
        except Exception as e:
            print(f"预测-真实值散点图绘制失败: {e}")

    def evaluate(self):
        """执行全量测试，计算指标并保存所有结果。"""
        all_labels, all_preds = self._predict_test_set()
        global_metrics, per_target_metrics = self._compute_metrics(
            all_labels, all_preds
        )
        self._print_metrics(global_metrics, per_target_metrics)
        self._save_outputs(
            all_labels, all_preds, global_metrics, per_target_metrics
        )
        return global_metrics, per_target_metrics

    # 向后兼容旧方法名
    test = evaluate


# 向后兼容旧名称
DeepModelEvaluator = TorchEvaluator
Tester = TorchEvaluator
