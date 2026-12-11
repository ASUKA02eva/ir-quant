import json

import numpy as np
import pytest

import ir_quant.batch.runner as batch_runner
from ir_quant.batch import run_batch
from ir_quant.batch.commands import find_spectrum, parse_spectrum_files
from ir_quant.batch.manifest import dataset_entry, load_manifest, save_manifest


def test_manifest_round_trip(tmp_path):
    manifest = {"model": "cnn1d", "datasets": {"cgl": {"train": "ok"}}}

    save_manifest(tmp_path, manifest)
    loaded = load_manifest(tmp_path)

    assert loaded == manifest
    assert json.loads((tmp_path / "manifest.json").read_text("utf-8")) == manifest


def test_dataset_entry_creates_missing_entry():
    manifest = {"datasets": {}}
    entry = dataset_entry(manifest, "cgl")
    entry["train"] = "ok"

    assert manifest["datasets"]["cgl"]["train"] == "ok"


def test_parse_spectrum_files():
    mapping = parse_spectrum_files(
        ["cgl=data/a.csv", "milk=data/b.npy"]
    )
    assert mapping == {"cgl": "data/a.csv", "milk": "data/b.npy"}

    with pytest.raises(ValueError, match="dataset=path"):
        parse_spectrum_files(["invalid"])


def test_find_spectrum_by_dataset_name(tmp_path):
    spectrum = tmp_path / "cgl.csv"
    spectrum.write_text("0.1,0.2\n", encoding="utf-8")

    found = find_spectrum("cgl", tmp_path, {})

    assert found == spectrum


def test_find_spectrum_respects_explicit_mapping(tmp_path):
    spectrum = tmp_path / "custom.npy"
    np.save(spectrum, np.zeros(5))

    found = find_spectrum("cgl", None, {"cgl": str(spectrum)})

    assert found == spectrum


def test_run_batch_records_manifest(tmp_path, monkeypatch):
    calls = []

    monkeypatch.setattr(
        batch_runner,
        "run_train",
        lambda dataset, model, device, exp_dir: (
            calls.append((dataset, model)) or (True, "")
        ),
    )

    batch_dir = tmp_path / "batch_cnn1d"
    code = run_batch(
        stage="train",
        model="cnn1d",
        datasets=["cgl", "milk"],
        device="cpu",
        batch_dir=str(batch_dir),
    )

    assert code == 0
    assert calls == [("cgl", "cnn1d"), ("milk", "cnn1d")]

    manifest = load_manifest(batch_dir)
    assert manifest["model"] == "cnn1d"
    assert manifest["datasets"]["cgl"]["train"] == "ok"
    assert manifest["datasets"]["milk"]["train"] == "ok"
