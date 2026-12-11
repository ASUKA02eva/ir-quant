import subprocess
import sys
from pathlib import Path
from typing import Optional

from ir_quant.config import CONFIGS_DIR, DATA_PROCESSED_DIR, PROJECT_ROOT


def resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def run_command(cmd, capture: bool = False):
    print("\n>>> " + " ".join(str(part) for part in cmd), flush=True)
    result = subprocess.run(
        [str(part) for part in cmd],
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=capture,
    )
    if capture:
        if result.stdout:
            print(
                result.stdout,
                end="" if result.stdout.endswith("\n") else "\n",
            )
        if result.stderr:
            print(
                result.stderr,
                file=sys.stderr,
                end="" if result.stderr.endswith("\n") else "\n",
            )
    return result


def has_best_checkpoint(exp_dir: Path) -> bool:
    checkpoint_dir = exp_dir / "checkpoints"
    return (checkpoint_dir / "best.pt").exists() or (
        checkpoint_dir / "best.pkl"
    ).exists()


def run_preprocess(dataset: str) -> tuple[bool, str]:
    config = CONFIGS_DIR / "dataset" / f"{dataset}.yaml"
    if not config.exists():
        return False, f"数据集配置不存在: {config}"
    result = run_command(
        [
            sys.executable,
            "scripts/preprocess.py",
            "-d",
            dataset,
        ]
    )
    return result.returncode == 0, ""


def run_train(
    dataset: str, model: str, device: str, exp_dir: Path
) -> tuple[bool, str]:
    processed_dir = DATA_PROCESSED_DIR / dataset
    if not processed_dir.exists():
        return False, f"预处理数据不存在: {processed_dir}"
    result = run_command(
        [
            sys.executable,
            "main.py",
            "--dataset",
            dataset,
            "--model",
            model,
            "--device",
            device,
            "--exp_dir",
            str(exp_dir),
        ]
    )
    return result.returncode == 0, ""


def run_test(
    dataset: str, model: str, exp_dir: Path, device: str
) -> tuple[bool, str]:
    if not has_best_checkpoint(exp_dir):
        return False, f"缺少模型权重: {exp_dir / 'checkpoints'}"
    result = run_command(
        [
            sys.executable,
            "test.py",
            "-m",
            model,
            "-d",
            dataset,
            "-e",
            str(exp_dir),
            "--device",
            device,
        ]
    )
    return result.returncode == 0, ""


def parse_spectrum_files(items) -> dict:
    mapping = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(
                f"--spectrum_files 需要 dataset=path 格式: {item}"
            )
        dataset, path = item.split("=", 1)
        mapping[dataset] = path
    return mapping


def find_spectrum(
    dataset: str, spectrum_dir: Optional[Path], mapping: dict
) -> Optional[Path]:
    if dataset in mapping:
        return resolve_path(mapping[dataset])

    if spectrum_dir is not None:
        for suffix in (".csv", ".npy"):
            candidate = spectrum_dir / f"{dataset}{suffix}"
            if candidate.exists():
                return candidate
    return None


def run_infer(
    model: str,
    dataset: str,
    exp_dir: Path,
    device: str,
    has_header,
    spectrum_dir: Optional[Path],
    spectrum_mapping: dict,
) -> tuple[bool, str]:
    if not has_best_checkpoint(exp_dir):
        return False, f"缺少模型权重: {exp_dir / 'checkpoints'}"

    spectrum_path = find_spectrum(dataset, spectrum_dir, spectrum_mapping)
    if spectrum_path is None or not spectrum_path.exists():
        return False, f"未找到 {dataset} 的推理光谱文件"

    cmd = [
        sys.executable,
        "infer.py",
        "-m",
        model,
        "-d",
        dataset,
        "-e",
        str(exp_dir),
        "-s",
        str(spectrum_path),
        "--device",
        device,
    ]
    if has_header is True:
        cmd.append("--has-header")
    elif has_header is False:
        cmd.append("--no-header")

    result = run_command(cmd, capture=True)
    if result.returncode == 0:
        result_dir = exp_dir / "results"
        result_dir.mkdir(parents=True, exist_ok=True)
        output_path = result_dir / f"infer_{dataset}.txt"
        output_path.write_text(result.stdout or "", encoding="utf-8")
        print(f"推理结果已保存: {output_path}")
    return result.returncode == 0, ""
