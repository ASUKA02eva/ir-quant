"""测试入口：委托给 ir_quant.test。"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_quant.test import DeepModelEvaluator, Tester, main  # noqa: E402

__all__ = ["DeepModelEvaluator", "Tester", "main"]

if __name__ == "__main__":
    main()
