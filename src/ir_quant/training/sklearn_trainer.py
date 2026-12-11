from pathlib import Path

from ir_quant.experiment import ExperimentWorkspace
from ir_quant.models.model_io import save_sklearn_model


class SklearnTrainer:
    """训练 sklearn 风格模型（CPU），只负责 fit 和保存 best.pkl。"""

    def __init__(
        self, model, dataloaders: dict, exp_dir: str, device: str = "cpu"
    ):
        self.model = model
        self.dataloaders = dataloaders
        self.device = device
        self.workspace = ExperimentWorkspace(exp_dir).ensure()
        self.exp_dir = str(self.workspace.exp_dir)
        self.ckpt_dir = self.workspace.checkpoints_dir

    def train(self):
        train_set = self.dataloaders["train"].dataset
        print(f"训练样本: {len(train_set)}")
        self.model.fit(train_set.X, train_set.y)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        save_sklearn_model(self.model, Path(self.ckpt_dir) / "best.pkl")
        print(f"模型已保存: {Path(self.ckpt_dir) / 'best.pkl'}")
        return self.model
