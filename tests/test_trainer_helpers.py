import pytest
import torch

from ir_quant.test import DeepModelEvaluator
from ir_quant.training.torch_trainer import DeepModelTrainer


def test_metric_key_strips_val_prefix():
    assert DeepModelTrainer._metric_key("val_rmse") == "rmse"
    assert DeepModelTrainer._metric_key("rmse") == "rmse"


def test_update_best_min_mode_resets_patience():
    trainer = DeepModelTrainer.__new__(DeepModelTrainer)
    trainer.mode = "min"
    trainer.best_metric = 10.0
    trainer.patience_counter = 3

    assert trainer._update_best(9.0) is True
    assert trainer.best_metric == 9.0
    assert trainer.patience_counter == 0

    assert trainer._update_best(9.5) is False
    assert trainer.patience_counter == 1


def test_update_best_max_mode():
    trainer = DeepModelTrainer.__new__(DeepModelTrainer)
    trainer.mode = "max"
    trainer.best_metric = 0.9
    trainer.patience_counter = 2

    assert trainer._update_best(0.95) is True
    assert trainer.best_metric == 0.95
    assert trainer.patience_counter == 0


def test_evaluator_compute_metrics_returns_global_and_per_target():
    evaluator = DeepModelEvaluator.__new__(DeepModelEvaluator)
    evaluator.target_names = ["a", "b"]
    y_true = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    y_pred = y_true + 1.0

    global_metrics, per_target = evaluator._compute_metrics(y_true, y_pred)

    assert global_metrics["rmsep"] == pytest.approx(1.0)
    assert global_metrics["rmse_macro"] == pytest.approx(1.0)
    assert set(per_target) == {"a", "b"}
    assert per_target["a"]["rmsep"] == pytest.approx(1.0)
