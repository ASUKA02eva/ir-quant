from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from ir_quant.evaluation.plots import plot_pred_vs_true


def save_predictions(
    results_dir: str, y_true: np.ndarray, y_pred: np.ndarray
) -> None:
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    np.save(results_path / "y_true.npy", y_true)
    np.save(results_path / "y_pred.npy", y_pred)


def save_metrics_report(
    results_dir: str,
    global_metrics: dict,
    per_target_metrics: dict,
    target_names=None,
    n_samples: Optional[int] = None,
) -> Path:
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    report = {
        "global_metrics": global_metrics,
        "per_target_metrics": per_target_metrics,
    }
    if n_samples is not None:
        report["n_test_samples"] = int(n_samples)
    if target_names is not None:
        report["target_names"] = [str(name) for name in target_names]

    report_path = results_path / "test_metrics.yaml"
    with open(report_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            report, f, allow_unicode=True, sort_keys=False
        )
    return report_path


def plot_predictions(
    figures_dir: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names=None,
) -> None:
    Path(figures_dir).mkdir(parents=True, exist_ok=True)
    plot_pred_vs_true(
        y_true=y_true,
        y_pred=y_pred,
        target_names=target_names,
        save_dir=figures_dir,
    )
