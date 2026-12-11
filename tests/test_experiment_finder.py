import os

import pytest
import yaml

from ir_quant.experiment import find_latest_experiment, resolve_experiment


def make_experiment(
    root, name, model, dataset, mtime, checkpoint_name="best.pt"
):
    path = root / name
    (path / "checkpoints").mkdir(parents=True)
    (path / "dataset_config.yaml").write_text(
        yaml.safe_dump({"name": dataset}), encoding="utf-8"
    )
    (path / "model_config.yaml").write_text(
        yaml.safe_dump({"name": model}), encoding="utf-8"
    )
    best = path / "checkpoints" / checkpoint_name
    best.write_bytes(b"checkpoint")
    os.utime(best, (mtime, mtime))
    return path


def test_find_latest_experiment_by_best_checkpoint_mtime(tmp_path):
    old = make_experiment(
        tmp_path, "exp_20260101_000000_cnn1d_cgl", "cnn1d", "cgl", 100
    )
    new = make_experiment(
        tmp_path, "exp_20260102_000000_cnn1d_cgl", "cnn1d", "cgl", 200
    )
    make_experiment(
        tmp_path, "exp_20260103_000000_cnn1d_corn_m5", "cnn1d", "corn_m5", 300
    )

    found = find_latest_experiment("cnn1d", "cgl", outputs_dir=tmp_path)

    assert found == new.resolve()
    assert found != old.resolve()


def test_find_latest_experiment_accepts_best_pkl(tmp_path):
    exp = make_experiment(
        tmp_path,
        "exp_20260101_000000_plsr_cgl",
        "plsr",
        "cgl",
        100,
        checkpoint_name="best.pkl",
    )

    found = find_latest_experiment("plsr", "cgl", outputs_dir=tmp_path)

    assert found == exp.resolve()


def test_resolve_experiment_accepts_directory_name_and_path(tmp_path):
    exp = make_experiment(
        tmp_path, "exp_20260101_000000_cnn1d_cgl", "cnn1d", "cgl", 100
    )

    by_name = resolve_experiment(
        "cnn1d", "cgl", "exp_20260101_000000_cnn1d_cgl", outputs_dir=tmp_path
    )
    by_path = resolve_experiment(
        "cnn1d", "cgl", exp, outputs_dir=tmp_path
    )

    assert by_name == exp.resolve()
    assert by_path == exp.resolve()


def test_resolve_experiment_rejects_model_dataset_mismatch(tmp_path):
    make_experiment(
        tmp_path, "exp_20260101_000000_cnn1d_cgl", "cnn1d", "cgl", 100
    )

    with pytest.raises(ValueError, match="不匹配"):
        resolve_experiment(
            "cnn1d", "milk", "exp_20260101_000000_cnn1d_cgl", outputs_dir=tmp_path
        )


def test_find_latest_experiment_reports_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="请先运行"):
        find_latest_experiment("cnn1d", "cgl", outputs_dir=tmp_path)
