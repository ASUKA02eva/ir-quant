import pytest
import torch

from ir_quant.utils.device import resolve_device


def test_resolve_device_accepts_cpu():
    assert resolve_device("cpu") == "cpu"


def test_resolve_device_requires_cuda_when_requested(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda")


def test_resolve_device_auto_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert resolve_device("auto") == "cpu"


def test_resolve_device_uses_cuda_when_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert resolve_device("cuda") == "cuda"
    assert resolve_device("auto") == "cuda"


def test_resolve_device_rejects_unknown():
    with pytest.raises(ValueError, match="不支持的设备"):
        resolve_device("tpu")
