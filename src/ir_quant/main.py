"""
统一训练入口：按 -m 选择模型，按模型后端自动分派训练实现。

测试请使用 test.py，推理请使用 infer.py。
"""

import argparse

from ir_quant.config import CONFIGS_DIR, PROJECT_ROOT, load_training_config
from ir_quant.experiment import ExperimentWorkspace
from ir_quant.training.seed import set_seed
from ir_quant.training.trainer import train_model
from ir_quant.data.dataloader import get_dataloaders
from ir_quant.models.build_model import build_model
from ir_quant.models.registry import get_model_spec
from ir_quant.utils.device import resolve_device


def run_training(cfg, exp_dir: str, root_dir: str, device: str = "cuda"):
    """使用已加载的配置执行一次完整训练，返回 trainer。"""
    set_seed(cfg["train"]["seed"])

    dataloaders = get_dataloaders(
        cfg["dataset"], cfg["train"], root_dir=root_dir
    )
    n_targets = dataloaders["train"].dataset.n_targets
    model = build_model(cfg["model"], n_targets=n_targets)

    return train_model(
        model,
        cfg["model"],
        dataloaders,
        cfg["train"],
        exp_dir,
        device=device,
    )


def main():
    parser = argparse.ArgumentParser(
        description="光谱定量分析项目训练入口；测试请用 test.py，推理请用 infer.py"
    )
    parser.add_argument(
        "-d", "--dataset", type=str, required=True, help="数据集配置名，如 cgl"
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        required=True,
        help="模型配置名，如 cnn1d",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["auto", "cpu", "cuda"],
        help="cnn1d 等 torch 模型的设备，默认 cuda；plsr/pcr/svr 固定 CPU",
    )
    parser.add_argument(
        "-e",
        "--exp_dir",
        type=str,
        default=None,
        help="手动指定实验目录；默认自动生成 outputs/exp_<timestamp>_...",
    )
    args = parser.parse_args()

    # 配置路径
    root_dir = str(PROJECT_ROOT)
    base_cfg_path = CONFIGS_DIR / "base.yaml"

    # 加载配置：train/default.yaml + train/<dataset>.yaml 覆盖
    cfg = load_training_config(
        args.dataset,
        args.model,
        base_path=base_cfg_path,
    )

    # 默认自动生成实验目录；批量脚本可显式指定
    workspace = ExperimentWorkspace.create_new(
        root_dir=root_dir,
        model_name=args.model,
        dataset_name=args.dataset,
        exp_dir=args.exp_dir,
    )
    exp_dir = str(workspace.exp_dir)
    print(f"实验目录: {exp_dir}")

    # 备份实际生效的配置，保证 per-dataset 覆盖也能复现
    workspace.backup_files({"base_config.yaml": base_cfg_path})
    workspace.save_yaml("dataset_config.yaml", cfg["dataset"])
    workspace.save_yaml("model_config.yaml", cfg["model"])
    workspace.save_yaml("train_config.yaml", cfg["train"])

    spec = get_model_spec(str(cfg["model"]["name"]).lower())
    if spec.backend == "torch":
        device = resolve_device(args.device)
        print(f"使用设备: {device}")
    else:
        # sklearn 后端没有 GPU 实现，设备参数不参与计算。
        device = "cpu"
        print(f"模型后端: {spec.backend}（CPU）")

    run_training(cfg, exp_dir, root_dir=root_dir, device=device)


if __name__ == "__main__":
    main()
