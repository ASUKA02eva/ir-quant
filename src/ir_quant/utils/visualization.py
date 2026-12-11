"""兼容入口：请使用 evaluation.plots。"""

from ir_quant.evaluation.plots import (
    plot_pred_vs_true,
    plot_spectra,
    plot_training_curves,
)

__all__ = [
    "plot_training_curves",
    "plot_pred_vs_true",
    "plot_spectra",
]
