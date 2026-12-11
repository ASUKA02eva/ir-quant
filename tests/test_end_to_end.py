"""端到端 smoke test：合成数据走完 preprocess -> train -> test -> infer。"""

import numpy as np
import pandas as pd
import yaml

import ir_quant.data.build as data_build
import ir_quant.evaluation.torch_evaluator as evaluation_module
import ir_quant.inference.torch_predictor as predictor_module
from ir_quant.config import load_training_config, validate_training_config
from ir_quant.data.build import build_processed_dataset
from ir_quant.experiment import ExperimentWorkspace
from ir_quant.inference.predictor import SpectrumPredictor
from ir_quant.main import run_training
from ir_quant.test import DeepModelEvaluator

TARGET_NAMES = ["Fat", "Prot", "Lact", "SCC", "Urea", "Milk_yield"]


def write_synthetic_milk_csv(
    path, n_samples=40, n_cows=8, n_wavelengths=32, seed=0
):
    """生成与 milk_csv 读取器兼容的小型合成数据集，返回原始光谱。"""
    rng = np.random.default_rng(seed)
    labels = rng.normal(0.0, 1.0, size=(n_samples, len(TARGET_NAMES)))
    spectra = rng.normal(0.6, 0.05, size=(n_samples, n_wavelengths))
    spectra += 0.02 * labels.sum(axis=1, keepdims=True)

    data = {"Cow_ID": np.repeat(np.arange(n_cows), n_samples // n_cows)}
    for index, name in enumerate(TARGET_NAMES):
        data[name] = labels[:, index]

    wavelengths = np.arange(n_wavelengths) + 400
    for index, wavelength in enumerate(wavelengths):
        data[f"Trans_Tot_{wavelength}"] = spectra[:, index]

    pd.DataFrame(data).to_csv(path, index=False)
    return spectra


def test_end_to_end_smoke(tmp_path, monkeypatch):
    interim_root = tmp_path / "data" / "interim"
    processed_root = tmp_path / "data" / "processed"
    raw_path = tmp_path / "milk_synthetic.csv"
    spectra = write_synthetic_milk_csv(raw_path)

    # 1. 配置：真实 milk 配置 + 合成数据路径
    cfg = load_training_config("milk", "cnn1d")
    cfg["dataset"]["name"] = "e2e_milk"
    cfg["dataset"]["raw_path"] = str(raw_path)
    cfg["dataset"]["preprocess_params"] = {
        "sg_window": 7,
        "sg_polyorder": 2,
        "sg_deriv": 1,
    }
    cfg["train"]["max_epochs"] = 1
    cfg["train"]["batch_size"] = 8
    cfg["train"]["pin_memory"] = False
    cfg["train"]["early_stop"]["enable"] = False
    cfg["train"]["lr_scheduler"]["enable"] = False
    validate_training_config(cfg)

    dataset_config_path = tmp_path / "dataset_config.yaml"
    with open(dataset_config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg["dataset"], f, allow_unicode=True, sort_keys=False)

    # 2. 预处理：输出重定向到临时目录
    monkeypatch.setattr(data_build, "DATA_INTERIM_DIR", interim_root)
    monkeypatch.setattr(data_build, "DATA_PROCESSED_DIR", processed_root)
    build_processed_dataset(str(dataset_config_path))

    processed_dir = processed_root / "e2e_milk"
    for name in ("X_train", "X_val", "X_test", "y_train", "y_val", "y_test"):
        assert (processed_dir / f"{name}.npy").exists()
    assert (processed_dir / "preprocess_params.npy").exists()

    # 3. 训练：走 main.run_training，实验目录内备份配置
    exp_dir = tmp_path / "experiment"
    workspace = ExperimentWorkspace(exp_dir).ensure()
    workspace.save_yaml("dataset_config.yaml", cfg["dataset"])
    workspace.save_yaml("model_config.yaml", cfg["model"])
    workspace.save_yaml("train_config.yaml", cfg["train"])

    trainer = run_training(
        cfg, str(exp_dir), root_dir=str(tmp_path), device="cpu"
    )

    assert len(trainer.history["train_loss"]) == 1
    assert (exp_dir / "checkpoints" / "best.pt").exists()
    assert (exp_dir / "figures" / "training_curves.png").exists()

    # 4. 测试：DeepModelEvaluator 从实验目录读取配置和权重
    monkeypatch.setattr(evaluation_module, "PROJECT_ROOT", tmp_path)
    evaluator = DeepModelEvaluator(str(exp_dir), device="cpu")
    global_metrics, per_target = evaluator.evaluate()

    assert np.isfinite(global_metrics["rmsep"])
    assert set(per_target) == set(TARGET_NAMES)
    assert (exp_dir / "results" / "y_true.npy").exists()
    assert (exp_dir / "results" / "y_pred.npy").exists()
    assert (exp_dir / "results" / "test_metrics.yaml").exists()

    # 5. 推理：单条原始光谱（数组 + CSV 文件）
    monkeypatch.setattr(
        predictor_module, "DATA_PROCESSED_DIR", processed_root
    )
    predictor = SpectrumPredictor(str(exp_dir), device="cpu")

    prediction = predictor.predict(spectra[0])
    assert set(prediction) == set(TARGET_NAMES)
    assert all(np.isfinite(value) for value in prediction.values())

    spectrum_path = tmp_path / "spectrum.csv"
    pd.DataFrame([spectra[0]]).to_csv(
        spectrum_path, index=False, header=False
    )
    file_prediction = predictor.predict_from_file(
        str(spectrum_path), has_header=False
    )
    assert set(file_prediction) == set(TARGET_NAMES)
    assert all(np.isfinite(value) for value in file_prediction.values())
