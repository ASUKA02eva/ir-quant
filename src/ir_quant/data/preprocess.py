"""
数据预处理兼容入口。

具体实现已经拆分到：
- ir_quant/data/paths.py        路径解析
- ir_quant/data/readers/        各数据集读取器
- ir_quant/data/transforms.py   预处理算法
- ir_quant/data/pipeline.py     训练集拟合 + val/test 复用
- ir_quant/data/splits.py       数据划分
- ir_quant/data/build.py        数据集构建编排

保留本文件是为了兼容 `python scripts/preprocess.py --config ...` 和原有导入。
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ir_quant.config import CONFIGS_DIR
from ir_quant.data.build import (
    build_dataset,
    build_interim_dataset,
    build_processed_dataset,
)
from ir_quant.data.paths import (
    DATA_INTERIM_DIR,
    DATA_PROCESSED_DIR,
    RAW_DATA_DIR,
    resolve_config_path,
    resolve_data_path,
)
from ir_quant.data.pipeline import run_preprocess_pipeline
from ir_quant.data.readers import (
    read_cereal_csv,
    read_cgl_mat,
    read_corn_mat,
    read_mango_csv,
    read_marzipan_mat,
    read_milk_csv,
)
from ir_quant.data.splits import split_dataset
from ir_quant.data.transforms import (
    apply_minmax,
    apply_preprocessing,
    apply_standardize,
    minmax_scale,
    msc,
    savgol_deriv,
    snv,
    standardize,
)

# 兼容旧的私有函数名
_resolve_data_path = resolve_data_path
_resolve_config_path = resolve_config_path

# 向后兼容旧名称
process_dataset = build_processed_dataset

__all__ = [
    "build_dataset",
    "build_interim_dataset",
    "build_processed_dataset",
    "process_dataset",
    "PROJECT_ROOT",
    "RAW_DATA_DIR",
    "DATA_INTERIM_DIR",
    "DATA_PROCESSED_DIR",
    "resolve_data_path",
    "resolve_config_path",
    "run_preprocess_pipeline",
    "read_cgl_mat",
    "read_corn_mat",
    "read_milk_csv",
    "read_cereal_csv",
    "read_marzipan_mat",
    "read_mango_csv",
    "split_dataset",
    "snv",
    "msc",
    "savgol_deriv",
    "standardize",
    "minmax_scale",
    "apply_preprocessing",
    "apply_standardize",
    "apply_minmax",
]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="光谱数据预处理")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "-d", "--dataset", type=str, help="数据集名，如 corn_m5"
    )
    source_group.add_argument(
        "--config", type=str, help="自定义数据集配置文件路径"
    )
    parser.add_argument(
        "--stage",
        choices=["interim", "processed", "all"],
        default="all",
        help="构建阶段：interim=仪器拆分；processed=预处理；all=两者",
    )
    args = parser.parse_args()

    if args.dataset:
        config_path = CONFIGS_DIR / "dataset" / f"{args.dataset}.yaml"
        if not config_path.exists():
            parser.error(f"数据集配置不存在: {config_path}")
    else:
        config_path = Path(args.config)

    build_dataset(str(config_path), stage=args.stage)


if __name__ == "__main__":
    main()
