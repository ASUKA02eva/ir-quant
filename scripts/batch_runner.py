#!/usr/bin/env python
"""
批量流水线：一个模型对多个数据集执行预处理、训练、测试、推理。

模型（-m 必填，默认设备 cuda）：
    python scripts/batch_runner.py -m cnn1d --stage all
    python scripts/batch_runner.py -m plsr  --stage all
    python scripts/batch_runner.py -m cnn1d --stage preprocess --datasets cgl corn_m5
    python scripts/batch_runner.py -m plsr  --stage train --datasets cgl milk
    python scripts/batch_runner.py -m cnn1d --stage test
    python scripts/batch_runner.py -m cnn1d --stage infer --spectrum_dir data/infer_samples
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_quant.batch import run_batch  # noqa: E402
from ir_quant.batch.commands import parse_spectrum_files, resolve_path  # noqa: E402
from ir_quant.models.registry import get_model_spec  # noqa: E402
from ir_quant.utils.device import resolve_device  # noqa: E402

DEFAULT_DATASETS = [
    "cgl",
    "corn_m5",
    "corn_mp5",
    "corn_mp6",
    "cereal_foss5000",
    "cereal_foss6500",
    "marzipan_nirs1",
    "marzipan_nirs2",
    "marzipan_infraprover",
    "marzipan_bomem",
    "marzipan_ia260",
    "mango",
    "milk",
]


def main():
    parser = argparse.ArgumentParser(
        description="一个模型对多个数据集的批量预处理/训练/测试/推理"
    )
    parser.add_argument(
        "--stage",
        choices=["preprocess", "train", "test", "infer", "all"],
        default="all",
        help="执行阶段",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        required=True,
        help="模型配置名，如 cnn1d / plsr / pcr / svr",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
        help="数据集配置名列表",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="cuda",
        help="cnn1d 等 torch 模型的设备；plsr/pcr/svr 固定 CPU",
    )
    parser.add_argument(
        "--batch_dir",
        type=str,
        default=None,
        help="批次目录；默认自动创建或使用最新的 batch_*_<model>",
    )
    parser.add_argument(
        "--spectrum_dir",
        type=str,
        default=None,
        help="推理光谱目录，按 <dataset>.csv/.npy 命名",
    )
    parser.add_argument(
        "--spectrum_files",
        nargs="*",
        default=None,
        help="推理文件映射，格式 dataset=path",
    )
    header_group = parser.add_mutually_exclusive_group()
    header_group.add_argument(
        "--has-header",
        dest="has_header",
        action="store_true",
        default=None,
        help="CSV 推理文件首行是表头；不指定时自动判断",
    )
    header_group.add_argument(
        "--no-header",
        dest="has_header",
        action="store_false",
        help="CSV 推理文件首行不是表头；不指定时自动判断",
    )
    parser.add_argument(
        "--fail_fast",
        action="store_true",
        help="任一数据集失败后立即停止",
    )
    args = parser.parse_args()

    model_cfg = PROJECT_ROOT / "configs" / "model" / f"{args.model}.yaml"
    if not model_cfg.exists():
        parser.error(f"模型配置不存在: {model_cfg}")

    if args.stage != "preprocess":
        try:
            spec = get_model_spec(args.model.lower())
            args.device = (
                resolve_device(args.device)
                if spec.backend == "torch"
                else "cpu"
            )
        except (RuntimeError, ValueError) as exc:
            parser.error(str(exc))

    spectrum_dir = (
        resolve_path(args.spectrum_dir) if args.spectrum_dir else None
    )
    spectrum_mapping = parse_spectrum_files(args.spectrum_files)

    return run_batch(
        stage=args.stage,
        model=args.model,
        datasets=args.datasets,
        device=args.device,
        batch_dir=args.batch_dir,
        spectrum_dir=spectrum_dir,
        spectrum_mapping=spectrum_mapping,
        has_header=args.has_header,
        fail_fast=args.fail_fast,
    )


if __name__ == "__main__":
    sys.exit(main())
