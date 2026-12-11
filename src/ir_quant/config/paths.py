from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = PROJECT_ROOT / "configs"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def resolve_data_path(path: str) -> Path:
    """
    将配置中的相对路径解析为项目内的绝对路径。
    优先按项目根目录解析；若不存在，则在 data/raw 下按文件名兜底查找。
    """
    p = Path(path)

    if p.is_absolute():
        if p.exists():
            return p
        raise FileNotFoundError(f"数据文件不存在: {p}")

    candidates = [PROJECT_ROOT / p, RAW_DATA_DIR / p]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    matches = sorted(RAW_DATA_DIR.rglob(p.name))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise FileNotFoundError(
            f"找到多个同名数据文件，无法确定: {path}\n"
            + "\n".join(f"  - {m}" for m in matches)
        )

    raise FileNotFoundError(
        f"数据文件不存在: {path}\n"
        f"已尝试: {', '.join(str(c) for c in candidates)}\n"
        f"并在 {RAW_DATA_DIR} 下按文件名搜索，未找到 {p.name}"
    )


def resolve_config_path(path: str) -> Path:
    """配置文件路径统一按项目根目录解析，避免受运行目录影响。"""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p
