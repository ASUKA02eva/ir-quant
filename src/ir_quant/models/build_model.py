from .registry import get_model_spec


def build_model(model_cfg: dict, n_targets: int = None):
    """按模型名统一构建模型。

    - cnn1d 返回 torch.nn.Module；
    - plsr/pcr/svr 返回带 fit/predict 的 sklearn 包装器（CPU 实现）。
    """
    if not isinstance(model_cfg, dict):
        raise TypeError(f"model_cfg 应为 dict，实际为 {type(model_cfg).__name__}")
    if "name" not in model_cfg:
        raise KeyError("model_cfg 缺少必要字段: name")

    spec = get_model_spec(str(model_cfg["name"]).lower())
    return spec.build(model_cfg, n_targets=n_targets)
