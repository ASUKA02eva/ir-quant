from pathlib import Path

import numpy as np

from ir_quant.config import (
    PROJECT_ROOT,
    load_train_config,
    load_yaml,
)
from ir_quant.data.dataloader import get_dataloaders
from ir_quant.evaluation.metrics import (
    calculate_metrics,
    calculate_metrics_per_target,
)
from ir_quant.experiment import (
    ExperimentWorkspace,
    plot_predictions,
    save_metrics_report,
    save_predictions,
)
from ir_quant.models.model_io import load_sklearn_model


class SklearnEvaluator:
    """评估 sklearn 风格模型。"""

    def __init__(self, exp_dir: str, device: str = "cpu"):
        self.workspace = ExperimentWorkspace(exp_dir).ensure()
        self.exp_dir = str(self.workspace.exp_dir)
        self.result_dir = str(self.workspace.results_dir)
        self.device = device

        self.dataset_cfg = load_yaml(self.workspace.exp_dir / "dataset_config.yaml")
        self.model_cfg = load_yaml(self.workspace.exp_dir / "model_config.yaml")

        train_cfg_path = self.workspace.exp_dir / "train_config.yaml"
        if train_cfg_path.exists():
            self.train_cfg = load_yaml(train_cfg_path)
        else:
            self.train_cfg = load_train_config(self.dataset_cfg["name"])

        self.root_dir = str(PROJECT_ROOT)

        dataloaders = get_dataloaders(
            self.dataset_cfg, self.train_cfg, root_dir=self.root_dir
        )
        self.test_loader = dataloaders["test"]

        best_path = self.workspace.checkpoints_dir / "best.pkl"
        if not best_path.exists():
            raise FileNotFoundError(f"未找到模型权重: {best_path}")
        self.model = load_sklearn_model(best_path)
        print(f"已加载模型权重: {best_path}")

        self.target_names = self._load_target_names(
            self.test_loader.dataset.n_targets
        )

    def _load_target_names(self, n_targets: int):
        meta_path = (
            Path(self.root_dir)
            / "data"
            / "processed"
            / self.dataset_cfg["name"]
            / "meta.npy"
        )
        if not meta_path.exists():
            return [f"target_{i}" for i in range(n_targets)]
        meta = np.load(meta_path, allow_pickle=True).item()
        raw_names = meta.get("label_names")
        if raw_names is None:
            return [f"target_{i}" for i in range(n_targets)]
        names = [
            str(name).strip() for name in np.asarray(raw_names).ravel()
        ]
        if len(names) != n_targets:
            raise ValueError(
                f"标签名数量 {len(names)} 与模型目标数 {n_targets} 不一致"
            )
        return names

    @staticmethod
    def _compute_metrics(all_labels, all_preds):
        global_metrics = calculate_metrics(all_labels, all_preds)
        global_metrics["rmse_macro"] = global_metrics.pop("rmse")
        global_metrics["mae_macro"] = global_metrics.pop("mae")
        global_metrics["r2_macro"] = global_metrics.pop("r2")
        global_metrics["rpd_macro"] = global_metrics.pop("rpd")
        global_metrics["rmsep"] = global_metrics.pop("rmse_pooled")
        return global_metrics

    @staticmethod
    def _print_metrics(global_metrics, per_target_metrics):
        print("\n" + "=" * 55)
        print("【测试集全局指标】")
        print(f"  RMSEP (pooled): {global_metrics['rmsep']:.4f}")
        print(f"  RMSE  (macro) : {global_metrics['rmse_macro']:.4f}")
        print(f"  MAE   (macro) : {global_metrics['mae_macro']:.4f}")
        print(f"  R2    (macro) : {global_metrics['r2_macro']:.4f}")
        print(f"  RPD   (macro) : {global_metrics['rpd_macro']:.4f}")
        print("=" * 55)
        for name, metrics in per_target_metrics.items():
            print(f"\n  -> {name}")
            print(f"     RMSEP: {metrics['rmsep']:.4f}")
            print(f"     MAE  : {metrics['mae']:.4f}")
            print(f"     R2   : {metrics['r2']:.4f}")
            print(f"     RPD  : {metrics['rpd']:.4f}")

    def evaluate(self):
        X_test = self.test_loader.dataset.X
        y_test = self.test_loader.dataset.y
        y_pred = self.model.predict(X_test)

        global_metrics = self._compute_metrics(y_test, y_pred)
        per_target_metrics = calculate_metrics_per_target(
            y_test, y_pred, self.target_names
        )
        for metrics in per_target_metrics.values():
            metrics["rmsep"] = metrics.pop("rmse")

        self._print_metrics(global_metrics, per_target_metrics)

        save_predictions(self.result_dir, y_test, y_pred)
        save_metrics_report(
            self.result_dir,
            global_metrics=global_metrics,
            per_target_metrics=per_target_metrics,
            target_names=self.target_names,
            n_samples=int(len(y_test)),
        )
        try:
            plot_predictions(
                str(self.workspace.figures_dir),
                y_true=y_test,
                y_pred=y_pred,
                target_names=self.target_names,
            )
        except Exception as exc:
            print(f"预测-真实值散点图绘制失败: {exc}")

        print(f"所有测试结果已保存至: {self.result_dir}")
        return global_metrics, per_target_metrics
