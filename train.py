"""向后兼容：DeepModelTrainer 已迁移到 ir_quant.training.torch_trainer。"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_quant.training.torch_trainer import (  # noqa: E402
    DeepModelTrainer,
    TorchTrainer,
    Trainer,
)

__all__ = ["DeepModelTrainer", "TorchTrainer", "Trainer"]
