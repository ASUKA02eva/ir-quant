from datetime import datetime
from pathlib import Path
from typing import Optional

from ir_quant.config import CONFIGS_DIR
from ir_quant.models.registry import get_model_spec
from ir_quant.utils.device import resolve_device

from .commands import (
    run_infer,
    run_preprocess,
    run_test,
    run_train,
)
from .manifest import (
    dataset_entry,
    load_manifest,
    new_batch_dir,
    print_summary,
    resolve_batch_dir,
    save_manifest,
)


def run_batch(
    *,
    stage: str,
    model: str,
    datasets: list,
    device: str = "cuda",
    batch_dir: Optional[str] = None,
    spectrum_dir: Optional[Path] = None,
    spectrum_mapping: Optional[dict] = None,
    has_header=None,
    fail_fast: bool = False,
) -> int:
    """执行批量流水线，返回进程退出码。"""
    spectrum_mapping = spectrum_mapping or {}

    if stage == "preprocess":
        manifest = {"datasets": {dataset: {} for dataset in datasets}}
        for dataset in datasets:
            print(f"\n[{dataset}] 预处理")
            ok, error = run_preprocess(dataset)
            manifest["datasets"][dataset]["preprocess"] = (
                "ok" if ok else "failed"
            )
            if error:
                print(f"错误: {error}")
            if not ok and fail_fast:
                break
        failed = print_summary(manifest)
        return 1 if failed else 0

    model_cfg = CONFIGS_DIR / "model" / f"{model}.yaml"
    if not model_cfg.exists():
        raise FileNotFoundError(f"模型配置不存在: {model_cfg}")

    spec = get_model_spec(model.lower())
    if spec.backend == "torch":
        device = resolve_device(device)
    else:
        # sklearn 后端没有 GPU 实现，统一记录为 CPU。
        device = "cpu"

    if stage in {"all", "train"}:
        batch_path = (
            resolve_batch_dir(batch_dir, model)
            if batch_dir
            else new_batch_dir(model)
        )
        batch_path.mkdir(parents=True, exist_ok=True)
        manifest_path = batch_path / "manifest.json"
        if manifest_path.exists():
            manifest = load_manifest(batch_path)
        else:
            manifest = {
                "model": model,
                "device": device,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "datasets": {},
            }
        manifest["model"] = model
        manifest["device"] = device
    else:
        batch_path = resolve_batch_dir(batch_dir, model)
        manifest = load_manifest(batch_path)

    manifest["device"] = device
    print(f"批次目录: {batch_path}")

    for dataset in datasets:
        entry = dataset_entry(manifest, dataset)
        exp_dir = batch_path / dataset
        entry["exp_dir"] = str(exp_dir)

        if stage == "all":
            print(f"\n[{dataset}] 预处理")
            ok, error = run_preprocess(dataset)
            entry["preprocess"] = "ok" if ok else "failed"
            if error:
                print(f"错误: {error}")
            save_manifest(batch_path, manifest)
            if not ok:
                if fail_fast:
                    break
                continue

        if stage in {"all", "train"}:
            print(f"\n[{dataset}] 训练 -> {exp_dir}")
            ok, error = run_train(dataset, model, device, exp_dir)
            entry["train"] = "ok" if ok else "failed"
            if error:
                print(f"错误: {error}")
            save_manifest(batch_path, manifest)
            if not ok:
                if fail_fast:
                    break
                continue
            if stage == "train":
                continue

        if stage in {"all", "test"}:
            print(f"\n[{dataset}] 测试 -> {exp_dir}")
            ok, error = run_test(dataset, model, exp_dir, device)
            entry["test"] = "ok" if ok else "failed"
            if error:
                print(f"错误: {error}")
            save_manifest(batch_path, manifest)
            if not ok:
                if fail_fast:
                    break
                continue

        if stage in {"all", "infer"}:
            print(f"\n[{dataset}] 推理 -> {exp_dir}")
            ok, error = run_infer(
                model,
                dataset,
                exp_dir,
                device,
                has_header,
                spectrum_dir,
                spectrum_mapping,
            )
            entry["infer"] = (
                "ok" if ok else ("failed" if stage == "infer" else "skipped")
            )
            if error:
                print(f"错误: {error}")
            save_manifest(batch_path, manifest)
            if not ok and stage == "infer":
                if fail_fast:
                    break
                continue

    failed = print_summary(manifest)
    return 1 if failed else 0
