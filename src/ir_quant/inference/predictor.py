from pathlib import Path

from ir_quant.config import load_yaml
from ir_quant.models.registry import get_model_spec
from ir_quant.utils.device import resolve_device

from .sklearn_predictor import SklearnSpectrumPredictor
from .torch_predictor import SpectrumPredictor, TorchSpectrumPredictor

__all__ = [
    "build_predictor",
    "SpectrumPredictor",
    "TorchSpectrumPredictor",
    "SklearnSpectrumPredictor",
]


def build_predictor(
    exp_dir: str,
    device: str = "cuda",
    print_spectrum: bool = False,
):
    """按实验里的模型配置自动选择推理实现。"""
    model_cfg_path = Path(exp_dir) / "model_config.yaml"
    if not model_cfg_path.exists():
        raise FileNotFoundError(f"实验目录缺少模型配置: {model_cfg_path}")

    model_cfg = load_yaml(model_cfg_path)
    spec = get_model_spec(str(model_cfg["name"]).lower())

    if spec.backend == "torch":
        device = resolve_device(device)
        return TorchSpectrumPredictor(
            exp_dir, device=device, print_spectrum=print_spectrum
        )
    if spec.backend == "sklearn":
        return SklearnSpectrumPredictor(
            exp_dir, device="cpu", print_spectrum=print_spectrum
        )

    raise ValueError(f"未知模型后端: {spec.backend!r}")
