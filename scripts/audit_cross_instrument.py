#!/usr/bin/env python
"""审计 data/interim 下的跨仪器样本对齐情况。

默认只打印报告；加 --write 会把 manifest 写入
data/interim/_cross_instrument/<object>.json。
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MANIFEST_DIR = INTERIM_DIR / "_cross_instrument"


def load_dataset(dataset_dir: Path) -> dict:
    meta = np.load(dataset_dir / "meta.npy", allow_pickle=True).item()
    with open(dataset_dir / "split.json", "r", encoding="utf-8") as f:
        split = json.load(f)
    y = np.load(dataset_dir / "y.npy")
    sample_ids = np.asarray(meta.get("sample_ids", [])).ravel().tolist()
    return {
        "name": dataset_dir.name,
        "meta": meta,
        "split": split,
        "y": y,
        "sample_ids": sample_ids,
    }


def compare_splits(datasets: list) -> str:
    if len(datasets) < 2:
        return "not_applicable"
    first = datasets[0]["split"]
    for item in datasets[1:]:
        for key in ("train", "val", "test"):
            if first.get(key) != item["split"].get(key):
                return "different"
    return "identical"


def compare_targets(datasets: list) -> str:
    if len(datasets) < 2:
        return "not_applicable"
    first = datasets[0]["y"]
    for item in datasets[1:]:
        if first.shape != item["y"].shape:
            return "different"
        if not np.allclose(first, item["y"]):
            return "different"
    return "identical"


def build_manifest(group: str, datasets: list) -> dict:
    datasets = sorted(datasets, key=lambda item: item["name"])
    statuses = {
        item["name"]: item["meta"].get("sample_id_status", "unknown")
        for item in datasets
    }
    unmapped = [
        name for name, status in statuses.items() if status == "unmapped"
    ]
    shared = [
        item for item in datasets
        if item["meta"].get("sample_id_status") == "shared"
    ]
    disjoint = all(
        status == "disjoint" for status in statuses.values()
    )

    sample_id_sets = [
        set(item["sample_ids"]) for item in shared
    ]
    if sample_id_sets:
        intersection = set.intersection(*sample_id_sets)
    else:
        intersection = set()

    paired = (
        len(shared) >= 2
        and all(set(item["sample_ids"]) == intersection for item in shared)
    )

    if paired:
        if unmapped:
            alignment = "partially_paired"
            usage = "paired_subset_only"
        else:
            alignment = "paired_shared_samples"
            usage = "cross_instrument"
        split_consistency = compare_splits(shared)
        target_consistency = compare_targets(shared)
    elif disjoint:
        alignment = "disjoint_sample_sets"
        split_consistency = "not_applicable"
        target_consistency = "not_applicable"
        usage = "external_validation_or_domain_shift"
    elif unmapped and len(shared) >= 2:
        alignment = "partially_paired"
        split_consistency = compare_splits(shared)
        target_consistency = compare_targets(shared)
        usage = "paired_subset_only"
    else:
        alignment = "single_instrument"
        split_consistency = "not_applicable"
        target_consistency = "not_applicable"
        usage = "single_instrument"

    manifest = {
        "object": group,
        "datasets": [item["name"] for item in datasets],
        "sample_id_status": statuses,
        "sample_id_intersection": sorted(
            (str(value) for value in intersection)
        ),
        "paired": paired,
        "alignment": alignment,
        "split_consistency": split_consistency,
        "target_consistency": target_consistency,
        "usage": usage,
        "unmapped": unmapped,
    }

    if any("spectral_blocks" in item["meta"] for item in datasets):
        manifest["spectral_blocks"] = {
            item["name"]: item["meta"].get("spectral_blocks")
            for item in datasets
        }
        manifest["active_spectral_block"] = {
            item["name"]: item["meta"].get("active_spectral_block")
            for item in datasets
        }
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="审计 interim 数据集之间的跨仪器样本对齐"
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="写入 data/interim/_cross_instrument/<object>.json",
    )
    args = parser.parse_args()

    if not INTERIM_DIR.exists():
        raise FileNotFoundError(f"interim 目录不存在: {INTERIM_DIR}")

    groups = defaultdict(list)
    for dataset_dir in sorted(INTERIM_DIR.iterdir()):
        if not dataset_dir.is_dir() or dataset_dir.name.startswith("_"):
            continue
        item = load_dataset(dataset_dir)
        group = item["meta"].get(
            "cross_instrument_group",
            dataset_dir.name.split("_", 1)[0],
        )
        groups[group].append(item)

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    for group, datasets in sorted(groups.items()):
        manifest = build_manifest(group, datasets)
        print(
            f"{group:<12} datasets={len(datasets):<2} "
            f"paired={str(manifest['paired']):<5} "
            f"alignment={manifest['alignment']:<24} "
            f"split={manifest['split_consistency']:<14} "
            f"target={manifest['target_consistency']}"
        )
        if manifest["unmapped"]:
            print(f"  unmapped: {manifest['unmapped']}")
        if args.write:
            path = MANIFEST_DIR / f"{group}.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
            print(f"  wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
