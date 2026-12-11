"""设备解析：默认使用 CUDA，避免静默回退到 CPU。"""


def resolve_device(requested: str = "cuda") -> str:
    """把 auto/cpu/cuda 解析为实际设备。

    - ``cuda``：要求当前环境有可用的 CUDA，否则直接报错；
    - ``auto``：有 CUDA 用 CUDA，否则用 CPU；
    - ``cpu``：显式使用 CPU。
    """
    import torch

    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError(
            f"不支持的设备: {requested!r}；可用: auto / cpu / cuda"
        )

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "当前环境没有可用的 CUDA；"
            "请安装 CUDA 版 PyTorch，或显式传 --device cpu"
        )

    return requested
