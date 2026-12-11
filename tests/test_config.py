from ir_quant.config import (
    PROJECT_ROOT,
    deep_merge,
    load_train_config,
    load_training_config,
    load_yaml,
    resolve_data_path,
)


def test_load_yaml_empty_file_returns_empty_dict(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    assert load_yaml(path) == {}


def test_deep_merge_overrides_nested_values():
    base = {"train": {"batch_size": 32, "seed": 42}, "name": "base"}
    override = {"train": {"batch_size": 16}}

    merged = deep_merge(base, override)

    assert merged["train"]["batch_size"] == 16
    assert merged["train"]["seed"] == 42
    assert merged["name"] == "base"


def test_load_training_config_returns_expected_sections():
    cfg = load_training_config("cgl", "cnn1d")

    assert set(cfg) >= {"dataset", "model", "train"}
    assert cfg["dataset"]["name"] == "cgl"
    assert cfg["model"]["name"] == "cnn1d"
    assert "batch_size" in cfg["train"]
    # cgl 的 per-dataset 配置覆盖 default.yaml 的 batch_size
    assert cfg["train"]["batch_size"] == 16


def test_load_train_config_applies_dataset_override():
    cfg = load_train_config("cgl")

    assert cfg["batch_size"] == 16
    # 未覆盖的字段仍然来自 default.yaml
    assert cfg["max_epochs"] == 200
    assert cfg["optimizer"] == "adam"


def test_load_train_config_falls_back_to_default(tmp_path):
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    (train_dir / "default.yaml").write_text(
        "batch_size: 12\nmax_epochs: 5\n", encoding="utf-8"
    )

    cfg = load_train_config("unknown_dataset", configs_dir=tmp_path)

    assert cfg == {"batch_size": 12, "max_epochs": 5}


def test_resolve_data_path_finds_raw_file():
    path = resolve_data_path("data/raw/cgl/CGL_nir.mat")
    assert path.exists()
    assert path.is_relative_to(PROJECT_ROOT)
