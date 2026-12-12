import numpy as np
import pytest
import torch

from ir_quant.models import build_model


@pytest.fixture
def toy_regression_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 8))
    y = np.column_stack([X[:, 0] + X[:, 1], X[:, 2] - X[:, 3]])
    return X, y


def test_build_plsr_and_predict(toy_regression_data):
    X, y = toy_regression_data
    model = build_model({"name": "plsr", "n_components": 2})
    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == y.shape
    assert np.isfinite(predictions).all()
    assert model.coef_.shape[0] > 0


def test_build_pcr_and_predict(toy_regression_data):
    X, y = toy_regression_data
    model = build_model({"name": "pcr", "n_components": 2})
    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == y.shape
    assert np.isfinite(predictions).all()
    assert model.cumulative_variance_.shape == (2,)


def test_build_svr_and_predict(toy_regression_data):
    X, y = toy_regression_data
    model = build_model(
        {
            "name": "svr",
            "kernel": "rbf",
            "C": 1.0,
            "gamma": "scale",
            "epsilon": 0.1,
        }
    )
    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == y.shape
    assert np.isfinite(predictions).all()


@pytest.mark.parametrize("length", [19, 64, 129])
def test_build_transformer1d_and_forward(length):
    model = build_model(
        {
            "name": "transformer1d",
            "patch_size": 8,
            "d_model": 32,
            "nhead": 4,
            "num_layers": 2,
            "dim_feedforward": 64,
            "dropout": 0.0,
            "head_dropout": 0.0,
        },
        n_targets=2,
    )
    model.eval()

    with torch.no_grad():
        predictions = model(torch.randn(4, 1, length))

    assert predictions.shape == (4, 2)
    assert torch.isfinite(predictions).all()


def test_build_unknown_model_raises():
    with pytest.raises(ValueError, match="不支持的模型"):
        build_model({"name": "unknown"})
