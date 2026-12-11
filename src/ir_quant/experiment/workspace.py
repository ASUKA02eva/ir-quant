import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Union

import yaml


class ExperimentWorkspace:
    """一个实验目录的路径与文件操作封装。"""

    def __init__(self, exp_dir: Union[str, Path]):
        self.exp_dir = Path(exp_dir).resolve()
        self.checkpoints_dir = self.exp_dir / "checkpoints"
        self.logs_dir = self.exp_dir / "logs"
        self.results_dir = self.exp_dir / "results"
        self.figures_dir = self.exp_dir / "figures"

    def ensure(self) -> "ExperimentWorkspace":
        for directory in (
            self.exp_dir,
            self.checkpoints_dir,
            self.logs_dir,
            self.results_dir,
            self.figures_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        return self

    @classmethod
    def create_new(
        cls,
        root_dir: Union[str, Path],
        model_name: str,
        dataset_name: str,
        exp_dir: Optional[Union[str, Path]] = None,
    ) -> "ExperimentWorkspace":
        if exp_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            exp_path = (
                Path(root_dir)
                / "outputs"
                / f"exp_{timestamp}_{model_name}_{dataset_name}"
            )
        else:
            exp_path = Path(exp_dir)
            if not exp_path.is_absolute():
                exp_path = Path(root_dir) / exp_path
        return cls(exp_path).ensure()

    def backup_files(self, files: Dict[str, Union[str, Path]]) -> None:
        """把已有配置文件复制到实验目录。"""
        for destination_name, source_path in files.items():
            source = Path(source_path)
            if source.exists():
                shutil.copy2(source, self.exp_dir / destination_name)

    def save_yaml(self, filename: str, data: dict) -> Path:
        path = self.exp_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
        return path
