from dataclasses import dataclass
from typing import Callable

from .cnn1d import build_cnn1d
from .pcr import build_pcr
from .plsr import build_plsr
from .svr import build_svr
from .transformer1d import build_transformer1d


@dataclass(frozen=True)
class ModelSpec:
    name: str
    backend: str
    build: Callable
    checkpoint: str


MODEL_SPECS = {
    "cnn1d": ModelSpec(
        name="cnn1d",
        backend="torch",
        build=build_cnn1d,
        checkpoint="best.pt",
    ),
    "transformer1d": ModelSpec(
        name="transformer1d",
        backend="torch",
        build=build_transformer1d,
        checkpoint="best.pt",
    ),
    "plsr": ModelSpec(
        name="plsr",
        backend="sklearn",
        build=build_plsr,
        checkpoint="best.pkl",
    ),
    "pcr": ModelSpec(
        name="pcr",
        backend="sklearn",
        build=build_pcr,
        checkpoint="best.pkl",
    ),
    "svr": ModelSpec(
        name="svr",
        backend="sklearn",
        build=build_svr,
        checkpoint="best.pkl",
    ),
}


def get_model_spec(name: str) -> ModelSpec:
    try:
        return MODEL_SPECS[name]
    except KeyError as exc:
        raise ValueError(
            f"不支持的模型: {name!r}；可用: {sorted(MODEL_SPECS)}"
        ) from exc
