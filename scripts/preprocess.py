#!/usr/bin/env python
"""数据预处理入口：委托给 ir_quant.data.preprocess。"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_quant.data.preprocess import main  # noqa: E402

if __name__ == "__main__":
    main()
