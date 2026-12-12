from typing import Any, Dict


class ConfigError(ValueError):
    """配置字段缺失或取值非法。"""


def _require_mapping(value: Any, path: str) -> Dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{path} 应为映射/dict，实际为 {type(value).__name__}")
    return value


def _require_keys(value: Dict, keys, path: str) -> None:
    missing = [key for key in keys if key not in value]
    if missing:
        raise ConfigError(f"{path} 缺少字段: {missing}")


def _require_int(
    value: Any, path: str, minimum: int = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path} 应为整数，实际为 {value!r}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{path} 应 >= {minimum}，实际为 {value}")
    return value


def _require_number(
    value: Any, path: str, minimum: float = None
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path} 应为数值，实际为 {value!r}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{path} 应 >= {minimum}，实际为 {value}")
    return float(value)


def _require_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{path} 应为布尔值，实际为 {value!r}")
    return value


def validate_dataset_config(cfg: Dict) -> Dict:
    cfg = _require_mapping(cfg, "dataset")
    _require_keys(
        cfg,
        ["name", "dataset_type", "split", "preprocess_methods", "preprocess_params"],
        "dataset",
    )

    name = cfg["name"]
    if not isinstance(name, str) or not name.strip():
        raise ConfigError("dataset.name 应为非空字符串")
    if not isinstance(cfg["dataset_type"], str):
        raise ConfigError("dataset.dataset_type 应为字符串")
    allowed_dataset_types = {
        "cgl_mat",
        "corn_mat",
        "milk_csv",
        "cereal_csv",
        "marzipan_mat",
        "mango_csv",
    }
    if cfg["dataset_type"] not in allowed_dataset_types:
        raise ConfigError(
            f"dataset.dataset_type 不支持: {cfg['dataset_type']!r}；"
            f"可用: {sorted(allowed_dataset_types)}"
        )

    split = _require_mapping(cfg["split"], "dataset.split")
    _require_keys(
        split,
        ["test_type", "val_type", "val_size", "random_seed"],
        "dataset.split",
    )
    test_type = split["test_type"]
    if test_type not in {
        "official",
        "official_three_way",
        "random",
        "group",
        "stratified",
    }:
        raise ConfigError(
            f"dataset.split.test_type 不支持: {test_type!r}"
        )
    if split["val_type"] not in {"random", "group"}:
        raise ConfigError(
            f"dataset.split.val_type 不支持: {split['val_type']!r}"
        )

    val_size = _require_number(split["val_size"], "dataset.split.val_size")
    if not 0 < val_size < 1:
        raise ConfigError("dataset.split.val_size 必须在 (0, 1) 内")
    _require_int(split["random_seed"], "dataset.split.random_seed", 0)

    if test_type not in {"official", "official_three_way"}:
        if "test_size" not in split:
            raise ConfigError("dataset.split 缺少字段: ['test_size']")
        test_size = _require_number(
            split["test_size"], "dataset.split.test_size"
        )
        if not 0 < test_size < 1:
            raise ConfigError("dataset.split.test_size 必须在 (0, 1) 内")

    if test_type == "official_three_way":
        for key in ("train_label", "val_label", "test_label"):
            value = split.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(
                    f"dataset.split.{key} 应为非空字符串"
                )

    methods = cfg["preprocess_methods"]
    if not isinstance(methods, list):
        raise ConfigError("dataset.preprocess_methods 应为列表")
    allowed_methods = {"snv", "msc", "sg_deriv", "standardize", "minmax"}
    unknown = [method for method in methods if method not in allowed_methods]
    if unknown:
        raise ConfigError(
            f"dataset.preprocess_methods 含未知方法: {unknown}"
        )

    params = _require_mapping(
        cfg["preprocess_params"], "dataset.preprocess_params"
    )
    if "sg_deriv" in methods:
        _require_keys(
            params,
            ["sg_window", "sg_polyorder", "sg_deriv"],
            "dataset.preprocess_params",
        )
        window = _require_int(
            params["sg_window"], "dataset.preprocess_params.sg_window", 3
        )
        if window % 2 == 0:
            raise ConfigError("sg_window 必须为奇数")
        polyorder = _require_int(
            params["sg_polyorder"],
            "dataset.preprocess_params.sg_polyorder",
            1,
        )
        if polyorder >= window:
            raise ConfigError("sg_polyorder 必须小于 sg_window")
        _require_int(
            params["sg_deriv"],
            "dataset.preprocess_params.sg_deriv",
            1,
        )

    dataset_type = cfg["dataset_type"]
    if dataset_type in {
        "cgl_mat",
        "corn_mat",
        "milk_csv",
        "marzipan_mat",
        "mango_csv",
    }:
        if not isinstance(cfg.get("raw_path"), str) or not cfg["raw_path"]:
            raise ConfigError(
                f"dataset_type={dataset_type} 需要非空 raw_path"
            )
    if dataset_type == "cereal_csv":
        file_list = cfg.get("file_list")
        if not isinstance(file_list, list) or not file_list:
            raise ConfigError(
                f"dataset_type={dataset_type} 需要非空 file_list"
            )

    if dataset_type == "milk_csv":
        spec_type = cfg.get("spec_type", "Trans_Tot")
        if spec_type not in {"Trans_Tot", "Trans_Sample"}:
            raise ConfigError(
                "milk_csv 的 dataset.spec_type 必须是 "
                f"Trans_Tot / Trans_Sample，实际为 {spec_type!r}"
            )
    if dataset_type == "corn_mat":
        instrument = cfg.get("instrument")
        if instrument not in {"m5", "mp5", "mp6"}:
            raise ConfigError(
                "corn_mat 的 dataset.instrument 必须是 m5 / mp5 / mp6，"
                f"实际为 {instrument!r}"
            )
    if dataset_type == "marzipan_mat":
        instrument = cfg.get("instrument")
        allowed = {"NIRS1", "NIRS2", "Infraprover", "Bomem", "IA260"}
        if instrument not in allowed:
            raise ConfigError(
                "marzipan_mat 的 dataset.instrument 必须是 "
                f"{sorted(allowed)}，实际为 {instrument!r}"
            )

    return cfg


def validate_model_config(cfg: Dict) -> Dict:
    cfg = _require_mapping(cfg, "model")
    _require_keys(cfg, ["name"], "model")
    name = cfg["name"]
    if not isinstance(name, str) or not name.strip():
        raise ConfigError("model.name 应为非空字符串")

    if name == "cnn1d":
        _require_int(cfg.get("base_channels", 16), "model.base_channels", 1)
        _require_int(cfg.get("num_layers", 4), "model.num_layers", 1)
        kernel_size = _require_int(
            cfg.get("kernel_size", 5), "model.kernel_size", 1
        )
        if kernel_size % 2 == 0:
            raise ConfigError("model.kernel_size 必须为奇数")
        dropout = _require_number(
            cfg.get("dropout", 0.1), "model.dropout", 0
        )
        if not dropout < 1:
            raise ConfigError("model.dropout 必须在 [0, 1) 内")
        head_dropout = _require_number(
            cfg.get("head_dropout", 0.2), "model.head_dropout", 0
        )
        if not head_dropout < 1:
            raise ConfigError("model.head_dropout 必须在 [0, 1) 内")

        if "in_channels" in cfg:
            _require_int(cfg["in_channels"], "model.in_channels", 1)
        return cfg

    if name == "transformer1d":
        _require_int(cfg.get("in_channels", 1), "model.in_channels", 1)
        _require_int(cfg.get("patch_size", 8), "model.patch_size", 1)
        d_model = _require_int(cfg.get("d_model", 64), "model.d_model", 1)
        nhead = _require_int(cfg.get("nhead", 4), "model.nhead", 1)
        if d_model % nhead != 0:
            raise ConfigError(
                f"model.d_model={d_model} 必须能被 model.nhead={nhead} 整除"
            )
        _require_int(cfg.get("num_layers", 3), "model.num_layers", 1)
        _require_int(
            cfg.get("dim_feedforward", 128), "model.dim_feedforward", 1
        )
        dropout = _require_number(
            cfg.get("dropout", 0.1), "model.dropout", 0
        )
        if not dropout < 1:
            raise ConfigError("model.dropout 必须在 [0, 1) 内")
        head_dropout = _require_number(
            cfg.get("head_dropout", 0.2), "model.head_dropout", 0
        )
        if not head_dropout < 1:
            raise ConfigError("model.head_dropout 必须在 [0, 1) 内")
        return cfg

    if name in {"plsr", "pcr"}:
        _require_int(
            cfg.get("n_components", 10), "model.n_components", 1
        )
        if name == "plsr" and "scale" in cfg:
            _require_bool(cfg["scale"], "model.scale")
        return cfg

    if name == "svr":
        kernel = cfg.get("kernel", "rbf")
        if kernel not in {"linear", "rbf", "poly", "sigmoid"}:
            raise ConfigError(f"model.kernel 不支持: {kernel!r}")
        c_value = _require_number(cfg.get("C", 1.0), "model.C", 0)
        if c_value <= 0:
            raise ConfigError("model.C 必须大于 0")
        _require_number(cfg.get("epsilon", 0.1), "model.epsilon", 0)
        return cfg

    raise ConfigError(f"不支持的 model.name: {name!r}")


def validate_train_config(cfg: Dict) -> Dict:
    cfg = _require_mapping(cfg, "train")
    _require_keys(
        cfg,
        [
            "batch_size",
            "max_epochs",
            "seed",
            "loss",
            "optimizer",
            "learning_rate",
            "weight_decay",
            "lr_scheduler",
            "early_stop",
        ],
        "train",
    )

    _require_int(cfg["batch_size"], "train.batch_size", 1)
    _require_int(cfg["max_epochs"], "train.max_epochs", 1)
    _require_int(cfg["seed"], "train.seed", 0)

    if cfg["loss"] not in {"mse", "mae", "huber"}:
        raise ConfigError(f"train.loss 不支持: {cfg['loss']!r}")
    if cfg["optimizer"] not in {"adam", "adamw", "sgd"}:
        raise ConfigError(
            f"train.optimizer 不支持: {cfg['optimizer']!r}"
        )

    _require_number(cfg["learning_rate"], "train.learning_rate", 0)
    if cfg["learning_rate"] <= 0:
        raise ConfigError("train.learning_rate 必须大于 0")
    _require_number(cfg["weight_decay"], "train.weight_decay", 0)

    if "normalize_targets" in cfg:
        _require_bool(cfg["normalize_targets"], "train.normalize_targets")
    if "num_workers" in cfg:
        _require_int(cfg["num_workers"], "train.num_workers", 0)
    if "pin_memory" in cfg:
        _require_bool(cfg["pin_memory"], "train.pin_memory")
    if "drop_last" in cfg:
        _require_bool(cfg["drop_last"], "train.drop_last")

    scheduler = _require_mapping(cfg["lr_scheduler"], "train.lr_scheduler")
    if "enable" not in scheduler:
        raise ConfigError("train.lr_scheduler 缺少字段: ['enable']")
    _require_bool(scheduler["enable"], "train.lr_scheduler.enable")
    if scheduler["enable"]:
        sched_type = scheduler.get("type")
        if sched_type not in {"reduce_lr", "cosine", "step"}:
            raise ConfigError(
                f"train.lr_scheduler.type 不支持: {sched_type!r}"
            )

    early_stop = _require_mapping(cfg["early_stop"], "train.early_stop")
    _require_keys(
        early_stop,
        ["enable", "patience", "monitor", "mode"],
        "train.early_stop",
    )
    _require_bool(early_stop["enable"], "train.early_stop.enable")
    _require_int(
        early_stop["patience"], "train.early_stop.patience", 0
    )
    if not isinstance(early_stop["monitor"], str) or not early_stop["monitor"]:
        raise ConfigError("train.early_stop.monitor 应为非空字符串")
    if early_stop["mode"] not in {"min", "max"}:
        raise ConfigError(
            f"train.early_stop.mode 不支持: {early_stop['mode']!r}"
        )

    return cfg


def validate_training_config(cfg: Dict) -> Dict:
    _require_keys(cfg, ["dataset", "model", "train"], "config")
    validate_dataset_config(cfg["dataset"])
    validate_model_config(cfg["model"])
    validate_train_config(cfg["train"])
    return cfg
