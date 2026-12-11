from ir_quant.models.registry import get_model_spec


def train_model(
    model,
    model_cfg: dict,
    dataloaders: dict,
    train_cfg: dict,
    exp_dir: str,
    device: str = "cuda",
):
    """按模型后端分派训练，但不改变用户层的统一模型概念。"""
    spec = get_model_spec(str(model_cfg["name"]).lower())

    if spec.backend == "torch":
        from .torch_trainer import TorchTrainer

        trainer = TorchTrainer(
            model, dataloaders, train_cfg, exp_dir, device=device
        )
        try:
            trainer.train()
        finally:
            trainer.close()
        return trainer

    if spec.backend == "sklearn":
        from .sklearn_trainer import SklearnTrainer

        trainer = SklearnTrainer(
            model, dataloaders, exp_dir, device=device
        )
        trainer.train()
        return trainer

    raise ValueError(f"未知模型后端: {spec.backend!r}")
