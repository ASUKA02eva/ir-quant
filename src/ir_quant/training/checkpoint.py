import os

import torch
from typing import Dict


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metric: float,
    save_path: str,
    is_best: bool = False,
    scheduler=None,
):
    """
    保存模型权重
    :param is_best: 是否为当前最优模型，是则额外保存 best.pt
    :param scheduler: 可选的学习率调度器
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "metric": metric,
    }
    torch.save(state, save_path)
    if is_best:
        best_path = save_path.replace("last.pt", "best.pt")
        torch.save(state, best_path)


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str,
    optimizer: torch.optim.Optimizer = None,
    scheduler=None,
    device: str = "cpu",
) -> Dict:
    """加载权重，支持断点续训。"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return {
        "epoch": checkpoint["epoch"],
        "metric": checkpoint["metric"],
    }
