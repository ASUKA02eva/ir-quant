import copy

import pytest

from ir_quant.config import (
    CONFIGS_DIR,
    ConfigError,
    load_yaml,
    validate_dataset_config,
    validate_model_config,
    validate_train_config,
)


def load_config(kind, name):
    return load_yaml(CONFIGS_DIR / kind / f"{name}.yaml")


def test_real_configs_pass_validation():
    for name in (
        "cgl",
        "corn_m5",
        "corn_mp5",
        "corn_mp6",
        "milk",
        "cereal_foss5000",
        "cereal_foss6500",
        "marzipan_nirs1",
        "marzipan_nirs2",
        "marzipan_infraprover",
        "marzipan_bomem",
        "marzipan_ia260",
        "mango",
    ):
        validate_dataset_config(load_config("dataset", name))
    for name in ("cnn1d", "transformer1d", "plsr", "pcr", "svr"):
        validate_model_config(load_config("model", name))
    validate_train_config(load_config("train", "default"))


def test_dataset_requires_name_and_known_split():
    cfg = load_config("dataset", "cgl")

    missing_name = copy.deepcopy(cfg)
    del missing_name["name"]
    with pytest.raises(ConfigError, match="name"):
        validate_dataset_config(missing_name)

    bad_split = copy.deepcopy(cfg)
    bad_split["split"]["test_type"] = "unknown"
    with pytest.raises(ConfigError, match="test_type"):
        validate_dataset_config(bad_split)


def test_dataset_rejects_unknown_dataset_type():
    cfg = load_config("dataset", "cgl")
    cfg["dataset_type"] = "unknown_type"

    with pytest.raises(ConfigError, match="dataset_type"):
        validate_dataset_config(cfg)


def test_milk_rejects_unknown_spec_type():
    cfg = load_config("dataset", "milk")
    cfg["spec_type"] = "unknown_type"

    with pytest.raises(ConfigError, match="spec_type"):
        validate_dataset_config(cfg)


def test_dataset_rejects_even_savgol_window():
    cfg = load_config("dataset", "cgl")
    cfg["preprocess_params"]["sg_window"] = 8

    with pytest.raises(ConfigError, match="奇数"):
        validate_dataset_config(cfg)


def test_model_rejects_even_kernel_and_bad_dropout():
    cfg = load_config("model", "cnn1d")
    cfg["kernel_size"] = 4
    with pytest.raises(ConfigError, match="奇数"):
        validate_model_config(cfg)

    cfg = load_config("model", "cnn1d")
    cfg["dropout"] = 1.0
    with pytest.raises(ConfigError, match="dropout"):
        validate_model_config(cfg)


def test_train_rejects_invalid_values():
    cfg = load_config("train", "default")

    bad_batch = copy.deepcopy(cfg)
    bad_batch["batch_size"] = 0
    with pytest.raises(ConfigError, match="batch_size"):
        validate_train_config(bad_batch)

    bad_loss = copy.deepcopy(cfg)
    bad_loss["loss"] = "unknown"
    with pytest.raises(ConfigError, match="loss"):
        validate_train_config(bad_loss)

    bad_scheduler = copy.deepcopy(cfg)
    bad_scheduler["lr_scheduler"]["type"] = "unknown"
    with pytest.raises(ConfigError, match="lr_scheduler"):
        validate_train_config(bad_scheduler)


def test_sklearn_models_reject_invalid_values():
    plsr = load_config("model", "plsr")
    plsr["n_components"] = 0
    with pytest.raises(ConfigError, match="n_components"):
        validate_model_config(plsr)

    svr = load_config("model", "svr")
    svr["C"] = 0
    with pytest.raises(ConfigError, match="C"):
        validate_model_config(svr)

    unknown = {"name": "unknown"}
    with pytest.raises(ConfigError, match="不支持"):
        validate_model_config(unknown)


def test_transformer1d_rejects_invalid_values():
    cfg = load_config("model", "transformer1d")
    cfg["nhead"] = 3
    with pytest.raises(ConfigError, match="整除"):
        validate_model_config(cfg)

    cfg = load_config("model", "transformer1d")
    cfg["patch_size"] = 0
    with pytest.raises(ConfigError, match="patch_size"):
        validate_model_config(cfg)
