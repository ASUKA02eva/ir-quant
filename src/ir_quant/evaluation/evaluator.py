from pathlib import Path

from ir_quant.config import load_yaml
from ir_quant.models.registry import get_model_spec
from ir_quant.utils.device import resolve_device

from .sklearn_evaluator import SklearnEvaluator
from .torch_evaluator import TorchEvaluator


def evaluate_experiment(exp_dir: str, device: str = "cuda"):
    """按实验里的模型配置自动选择评估实现。"""
    exp_path = Path(exp_dir)
    model_cfg_path = exp_path / "model_config.yaml"
    if not model_cfg_path.exists():
        raise FileNotFoundError(f"实验目录缺少模型配置: {model_cfg_path}")

    model_cfg = load_yaml(model_cfg_path)
    spec = get_model_spec(str(model_cfg["name"]).lower())

    if spec.backend == "torch":
        device = resolve_device(device)
        return TorchEvaluator(str(exp_path), device=device).evaluate()
    if spec.backend == "sklearn":
        return SklearnEvaluator(str(exp_path), device="cpu").evaluate()

    raise ValueError(f"未知模型后端: {spec.backend!r}")
