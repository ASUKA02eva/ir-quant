"""推理入口：委托给 ir_quant.infer。"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_quant.infer import SpectralInferencer, main  # noqa: E402
from ir_quant.inference import SpectrumPredictor  # noqa: E402

__all__ = ["SpectrumPredictor", "SpectralInferencer", "main"]

if __name__ == "__main__":
    main()
