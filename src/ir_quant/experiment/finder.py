"""按 model + dataset 查找实验目录。"""

from pathlib import Path
from typing import Optional, Union

from ir_quant.config import OUTPUTS_DIR, load_yaml


def _is_matching_experiment(
    path: Path, model_name: str, dataset_name: str
) -> bool:
    model_cfg_path = path / "model_config.yaml"
    dataset_cfg_path = path / "dataset_config.yaml"
    best_pt = path / "checkpoints" / "best.pt"
    best_pkl = path / "checkpoints" / "best.pkl"
    if not (
        model_cfg_path.exists()
        and dataset_cfg_path.exists()
        and (best_pt.exists() or best_pkl.exists())
    ):
        return False

    try:
        model_cfg = load_yaml(model_cfg_path)
        dataset_cfg = load_yaml(dataset_cfg_path)
    except Exception:
        return False

    return (
        model_cfg.get("name") == model_name
        and dataset_cfg.get("name") == dataset_name
    )


def find_latest_experiment(
    model_name: str,
    dataset_name: str,
    outputs_dir: Union[str, Path] = OUTPUTS_DIR,
) -> Path:
    """返回匹配 model + dataset 的最新实验目录（按 best.pt/best.pkl mtime）。"""
    outputs_dir = Path(outputs_dir)
    if not outputs_dir.exists():
        raise FileNotFoundError(f"输出目录不存在: {outputs_dir}")

    candidates = [
        config_path.parent
        for config_path in outputs_dir.glob("**/dataset_config.yaml")
        if _is_matching_experiment(
            config_path.parent, model_name, dataset_name
        )
    ]
    if not candidates:
        raise FileNotFoundError(
            f"未找到 model={model_name}, dataset={dataset_name} 的实验。\n"
            f"请先运行: python main.py -m {model_name} -d {dataset_name}"
        )

    def checkpoint_mtime(path: Path) -> float:
        for name in ("best.pt", "best.pkl"):
            checkpoint = path / "checkpoints" / name
            if checkpoint.exists():
                return checkpoint.stat().st_mtime
        return 0.0

    candidates.sort(key=checkpoint_mtime, reverse=True)
    return candidates[0].resolve()


def resolve_experiment(
    model_name: str,
    dataset_name: str,
    exp: Optional[Union[str, Path]] = None,
    outputs_dir: Union[str, Path] = OUTPUTS_DIR,
) -> Path:
    """解析实验目录；不指定 exp 时取最新匹配实验。"""
    if exp is None:
        return find_latest_experiment(
            model_name, dataset_name, outputs_dir=outputs_dir
        )

    path = Path(exp)
    if not path.exists():
        candidate = Path(outputs_dir) / exp
        if candidate.exists():
            path = candidate

    if not path.is_dir():
        raise FileNotFoundError(
            f"实验目录不存在: {exp}\n"
            f"已尝试: {path}"
        )

    if not _is_matching_experiment(path, model_name, dataset_name):
        raise ValueError(
            f"实验目录与 -m/-d 不匹配: {path}\n"
            f"期望 model={model_name}, dataset={dataset_name}"
        )

    return path.resolve()
