"""兼容入口：项目路径实现已统一到 ir_quant.config.paths。"""

from ir_quant.config.paths import (
    DATA_INTERIM_DIR,
    DATA_PROCESSED_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    resolve_config_path,
    resolve_data_path,
)

__all__ = [
    "PROJECT_ROOT",
    "RAW_DATA_DIR",
    "DATA_INTERIM_DIR",
    "DATA_PROCESSED_DIR",
    "resolve_data_path",
    "resolve_config_path",
]
