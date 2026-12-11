"""兼容入口：请使用 training.checkpoint。"""

from ir_quant.training.checkpoint import load_checkpoint, save_checkpoint

__all__ = ["save_checkpoint", "load_checkpoint"]
