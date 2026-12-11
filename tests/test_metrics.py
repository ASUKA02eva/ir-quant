import numpy as np
import pytest

from ir_quant.evaluation.metrics import (
    MetricAccumulator,
    calculate_metrics,
    calculate_metrics_per_target,
)


def test_perfect_constant_shift_has_known_errors():
    y_true = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    y_pred = y_true + 1.0

    metrics = calculate_metrics(y_true, y_pred)
    per_target = calculate_metrics_per_target(y_true, y_pred, ["a", "b"])

    assert metrics["rmse"] == pytest.approx(1.0)
    assert metrics["mae"] == pytest.approx(1.0)
    assert set(per_target) == {"a", "b"}
    assert per_target["a"]["rmse"] == pytest.approx(1.0)
    assert per_target["b"]["rmse"] == pytest.approx(1.0)


def test_metric_accumulator_matches_single_shot():
    rng = np.random.default_rng(0)
    y_true = rng.normal(size=(30, 3))
    y_pred = y_true + rng.normal(scale=0.2, size=(30, 3))

    single = calculate_metrics(y_true, y_pred)

    accumulator = MetricAccumulator()
    accumulator.update(y_true[:10], y_pred[:10])
    accumulator.update(y_true[10:25], y_pred[10:25])
    accumulator.update(y_true[25:], y_pred[25:])
    batched = accumulator.compute()

    for key in single:
        assert batched[key] == pytest.approx(single[key])


def test_target_names_length_is_validated():
    y_true = np.zeros((3, 2))
    y_pred = np.zeros((3, 2))

    with pytest.raises(ValueError, match="target_names"):
        calculate_metrics_per_target(y_true, y_pred, ["only_one"])
