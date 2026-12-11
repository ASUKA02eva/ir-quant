import numpy as np
import pytest

from ir_quant.data.preprocess import (
    minmax_scale,
    run_preprocess_pipeline,
    snv,
    split_dataset,
    standardize,
)
from ir_quant.data.splits import resolve_split_indices
from ir_quant.data.transforms import apply_preprocessing


def test_snv_normalizes_each_spectrum():
    rng = np.random.default_rng(0)
    spectra = rng.normal(loc=3.0, scale=2.0, size=(5, 20))

    transformed = snv(spectra)

    assert np.allclose(transformed.mean(axis=1), 0.0, atol=1e-6)
    assert np.allclose(transformed.std(axis=1), 1.0, atol=1e-6)


def test_standardize_fits_on_train_and_reuses_params():
    train = np.array([[0.0, 10.0], [2.0, 20.0], [4.0, 30.0]])
    evaluation = np.array([[6.0, 40.0]])

    train_std, eval_std, params = standardize(train, evaluation)

    assert np.allclose(train_std.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(train_std.std(axis=0), 1.0, atol=1e-6)
    expected_eval = (evaluation - params["mean"]) / params["std"]
    assert np.allclose(eval_std, expected_eval)


def test_minmax_fits_on_train_and_reuses_params():
    train = np.array([[0.0, 10.0], [2.0, 20.0], [4.0, 30.0]])
    evaluation = np.array([[6.0, 40.0]])

    train_scaled, eval_scaled, params = minmax_scale(train, evaluation)

    assert np.allclose(train_scaled.min(axis=0), 0.0)
    assert np.allclose(train_scaled.max(axis=0), 1.0)
    diff = params["max"] - params["min"]
    diff[diff < 1e-8] = 1e-8
    expected_eval = (evaluation - params["min"]) / diff
    assert np.allclose(eval_scaled, expected_eval)


def test_pipeline_reuses_standardization_params_for_test():
    rng = np.random.default_rng(1)
    X_train = rng.normal(size=(10, 4))
    X_val = rng.normal(size=(3, 4))
    X_test = rng.normal(size=(2, 4))

    train_p, val_p, test_p, params = run_preprocess_pipeline(
        X_train,
        X_val,
        X_test,
        method_list=["standardize"],
        params_cfg={},
    )

    assert np.allclose(train_p.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(train_p.std(axis=0), 1.0, atol=1e-6)
    assert np.allclose(val_p, (X_val - params["mean"]) / params["std"])
    assert np.allclose(test_p, (X_test - params["mean"]) / params["std"])


def test_apply_preprocessing_matches_training_pipeline():
    rng = np.random.default_rng(2)
    X_train = rng.normal(size=(12, 20))
    X_val = rng.normal(size=(4, 20))
    X_test = rng.normal(size=(3, 20))
    method_order = ["snv", "sg_deriv", "standardize"]
    params_cfg = {
        "sg_window": 7,
        "sg_polyorder": 2,
        "sg_deriv": 1,
    }

    _, _, test_processed, params = run_preprocess_pipeline(
        X_train,
        X_val,
        X_test,
        method_list=method_order,
        params_cfg=params_cfg,
    )
    test_reapplied = apply_preprocessing(
        X_test,
        method_order=method_order,
        params=params,
        sg_params=params_cfg,
    )

    assert np.allclose(test_reapplied, test_processed)


def test_pipeline_rejects_unknown_method():
    X = np.ones((3, 4))

    with pytest.raises(ValueError, match="未知预处理方法"):
        run_preprocess_pipeline(
            X, None, None, method_list=["unknown"], params_cfg={}
        )


def test_split_official_leaves_test_to_caller():
    X = np.arange(20, dtype=float).reshape(10, 2)
    y = np.arange(10, dtype=float).reshape(10, 1)
    split_cfg = {
        "random_seed": 42,
        "test_type": "official",
        "val_type": "random",
        "val_size": 0.2,
    }

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        X, y, split_cfg
    )

    assert X_test is None
    assert y_test is None
    assert len(X_train) == 8
    assert len(X_val) == 2


def test_split_dataset_wrapper_matches_resolve_split_indices():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(20, 4))
    y = rng.normal(size=(20, 2))
    split_cfg = {
        "random_seed": 42,
        "test_type": "random",
        "test_size": 0.2,
        "val_type": "random",
        "val_size": 0.2,
    }

    indices = resolve_split_indices(len(X), split_cfg, allow_empty_test=True)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        X, y, split_cfg
    )

    assert np.allclose(X_train, X[indices["train"]])
    assert np.allclose(X_val, X[indices["val"]])
    assert np.allclose(X_test, X[indices["test"]])
    assert np.allclose(y_train, y[indices["train"]])
    assert np.allclose(y_val, y[indices["val"]])
    assert np.allclose(y_test, y[indices["test"]])


def test_split_random_has_no_overlap():
    X = np.arange(20, dtype=float).reshape(20, 1)
    y = np.arange(20, dtype=float).reshape(20, 1)
    split_cfg = {
        "random_seed": 42,
        "test_type": "random",
        "test_size": 0.2,
        "val_type": "random",
        "val_size": 0.2,
    }

    X_train, X_val, X_test, _, _, _ = split_dataset(X, y, split_cfg)

    train_ids = set(X_train.ravel())
    val_ids = set(X_val.ravel())
    test_ids = set(X_test.ravel())
    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0
    assert len(train_ids | val_ids | test_ids) == 20


def test_split_group_keeps_groups_disjoint():
    groups = np.repeat(np.arange(10), 4)
    X = groups.reshape(-1, 1).astype(float)
    y = groups.reshape(-1, 1).astype(float)
    split_cfg = {
        "random_seed": 42,
        "test_type": "group",
        "test_size": 0.2,
        "val_type": "group",
        "val_size": 0.2,
    }

    X_train, X_val, X_test, _, _, _ = split_dataset(
        X, y, split_cfg, groups=groups
    )

    train_groups = set(X_train.ravel())
    val_groups = set(X_val.ravel())
    test_groups = set(X_test.ravel())
    assert len(train_groups & val_groups) == 0
    assert len(train_groups & test_groups) == 0
    assert len(val_groups & test_groups) == 0


def test_split_stratified_keeps_classes_in_test():
    X = np.arange(40, dtype=float).reshape(40, 1)
    y = np.arange(40, dtype=float).reshape(40, 1)
    labels = np.array([0] * 20 + [1] * 20)
    split_cfg = {
        "random_seed": 42,
        "test_type": "stratified",
        "test_size": 0.25,
        "val_type": "random",
        "val_size": 0.2,
    }

    _, _, X_test, _, _, _ = split_dataset(
        X, y, split_cfg, stratify_labels=labels
    )

    test_labels = labels[X_test.ravel().astype(int)]
    assert set(test_labels) == {0, 1}
