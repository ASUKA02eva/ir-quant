"""项目训练入口：委托给 ir_quant.main。"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_quant.main import main, resolve_device, run_training  # noqa: E402

__all__ = ["main", "resolve_device", "run_training"]

if __name__ == "__main__":
    main()
