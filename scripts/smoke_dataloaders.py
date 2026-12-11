import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_quant.config import CONFIGS_DIR, load_train_config, load_yaml  # noqa: E402
from ir_quant.data import get_dataloaders  # noqa: E402


def main():
    dataset_cfg = load_yaml(CONFIGS_DIR / "dataset" / "cgl.yaml")
    train_cfg = load_train_config("cgl")

    loaders = get_dataloaders(
        dataset_cfg, train_cfg, root_dir=str(PROJECT_ROOT)
    )

    for split, loader in loaders.items():
        print(f"[{split}] 样本数: {len(loader.dataset)}, batch数: {len(loader)}")
        if len(loader) == 0:
            print("  该划分没有可用的 batch，跳过\n")
            continue

        batch_x, batch_y = next(iter(loader))
        print(f"  光谱batch形状: {batch_x.shape}  # 预期: [batch_size, 1, 波长数]")
        print(f"  标签batch形状: {batch_y.shape}  # 预期: [batch_size, 目标数]")
        print(
            f"  数值范围: 光谱[{batch_x.min():.2f}, {batch_x.max():.2f}] "
            f"标签[{batch_y.min():.2f}, {batch_y.max():.2f}]\n"
        )


if __name__ == "__main__":
    main()
