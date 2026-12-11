"""兼容入口：新代码请使用 evaluation / training 包。"""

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
