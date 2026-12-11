import argparse

from ir_quant.config import PROJECT_ROOT
from ir_quant.experiment import resolve_experiment
from ir_quant.inference import build_predictor
from ir_quant.inference.torch_predictor import TorchSpectrumPredictor

# 向后兼容：旧代码可以继续 from infer import SpectralInferencer
SpectralInferencer = TorchSpectrumPredictor


def main():
    parser = argparse.ArgumentParser(description="单条光谱定量推理")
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
        "-s",
        "--spectrum_file",
        type=str,
        default=None,
        help=(
            "待预测的光谱文件；省略时自动使用 "
            "data/infer_samples/<dataset>.csv 或 .npy"
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["auto", "cpu", "cuda"],
        help="cnn1d 等 torch 模型的设备；plsr/pcr/svr 固定 CPU",
    )
    header_group = parser.add_mutually_exclusive_group()
    header_group.add_argument(
        "--has-header",
        "--has_header",
        dest="has_header",
        action="store_true",
        default=None,
        help="CSV 首行是表头；不指定时自动判断（与模型 head 无关）",
    )
    header_group.add_argument(
        "--no-header",
        "--no_header",
        dest="has_header",
        action="store_false",
        help="CSV 不包含表头",
    )
    parser.add_argument(
        "-t",
        "--true-values",
        type=str,
        default=None,
        help="真实值文件；默认自动查找 <光谱名>_true.json/.npy/.csv",
    )
    parser.add_argument(
        "--print-spectrum",
        dest="print_spectrum",
        action="store_true",
        default=False,
        help="打印输入光谱的原始值",
    )
    args = parser.parse_args()

    try:
        exp_dir = resolve_experiment(args.model, args.dataset, args.exp)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    print(f"使用实验目录: {exp_dir}")

    predictor = build_predictor(
        str(exp_dir),
        device=args.device,
        print_spectrum=args.print_spectrum,
    )

    spectrum_path = args.spectrum_file
    if spectrum_path is None:
        infer_dir = PROJECT_ROOT / "data" / "infer_samples"
        candidates = [
            infer_dir / f"{args.dataset}{suffix}"
            for suffix in (".csv", ".npy")
        ]
        for candidate in candidates:
            if candidate.exists():
                spectrum_path = str(candidate)
                break
        if spectrum_path is None:
            parser.error(
                "未找到默认推理文件: "
                + " 或 ".join(str(path) for path in candidates)
                + "；请用 -s 指定光谱文件"
            )

    predictor.predict_from_file(
        spectrum_path,
        has_header=args.has_header,
        true_values_path=args.true_values,
    )


if __name__ == "__main__":
    main()
