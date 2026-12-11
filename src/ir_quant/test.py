"""统一测试入口：按 -m 选择模型，自动寻找最新实验。"""

import argparse

from ir_quant.evaluation.evaluator import evaluate_experiment
from ir_quant.evaluation.torch_evaluator import (
    DeepModelEvaluator,
    Tester,
)
from ir_quant.experiment import resolve_experiment

__all__ = ["DeepModelEvaluator", "Tester", "main"]


def main() -> None:
    parser = argparse.ArgumentParser(description="光谱定量模型测试评估")
    parser.add_argument(
        "-m", "--model", type=str, required=True, help="模型名，如 cnn1d"
    )
    parser.add_argument(
        "-d", "--dataset", type=str, required=True, help="数据集名，如 corn_m5"
    )
    parser.add_argument(
        "-e",
        "--exp",
        "--exp_dir",
        dest="exp",
        type=str,
        default=None,
        help="实验目录名或路径；不指定时自动使用最新实验",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["auto", "cpu", "cuda"],
        help="cnn1d 等 torch 模型的设备；plsr/pcr/svr 固定 CPU",
    )
    args = parser.parse_args()

    try:
        exp_dir = resolve_experiment(args.model, args.dataset, args.exp)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    print(f"使用实验目录: {exp_dir}")
    evaluate_experiment(str(exp_dir), device=args.device)


if __name__ == "__main__":
    main()
