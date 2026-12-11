"""兼容入口：请使用 evaluation.metrics。"""

from ir_quant.evaluation.metrics import (
    MetricAccumulator,
    calculate_metrics,
    calculate_metrics_per_target,
)

__all__ = [
    "MetricAccumulator",
    "calculate_metrics",
    "calculate_metrics_per_target",
]
