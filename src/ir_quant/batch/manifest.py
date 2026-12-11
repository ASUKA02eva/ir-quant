import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

from ir_quant.config import OUTPUTS_DIR, PROJECT_ROOT


def load_manifest(batch_dir: Union[str, Path]) -> dict:
    batch_dir = Path(batch_dir)
    manifest_path = batch_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"批次清单不存在: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_manifest(batch_dir: Union[str, Path], manifest: dict) -> None:
    batch_dir = Path(batch_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = batch_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def new_batch_dir(model: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return OUTPUTS_DIR / f"batch_{timestamp}_{model}"


def latest_batch_dir(model: str) -> Path:
    candidates = sorted(
        OUTPUTS_DIR.glob(f"batch_*_{model}"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        if (candidate / "manifest.json").exists():
            return candidate
    raise FileNotFoundError(
        f"outputs/ 下没有找到 model={model} 的批次目录，请先运行 --stage train"
    )


def resolve_batch_dir(
    batch_dir: Optional[Union[str, Path]], model: str
) -> Path:
    if batch_dir is None:
        return latest_batch_dir(model)
    path = Path(batch_dir)
    return path if path.is_absolute() else PROJECT_ROOT / path


def dataset_entry(manifest: dict, dataset: str) -> dict:
    return manifest["datasets"].setdefault(dataset, {})


def print_summary(manifest: dict) -> bool:
    print("\n" + "=" * 70)
    print("批量任务汇总")
    print("=" * 70)
    failed = False
    stages = ("preprocess", "train", "test", "infer")
    for dataset, entry in manifest.get("datasets", {}).items():
        statuses = [
            f"{stage}={entry.get(stage, '-')}" for stage in stages
        ]
        print(f"{dataset:<20} " + "  ".join(statuses))
        if any(entry.get(stage) == "failed" for stage in stages):
            failed = True
    print("=" * 70)
    return failed
