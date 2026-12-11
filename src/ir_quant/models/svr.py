from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR
import numpy as np


class SVRModel:
    def __init__(
        self,
        kernel: str = "rbf",
        C: float = 1.0,
        gamma: str = "scale",
        epsilon: float = 0.1,
    ):
        base_svr = SVR(
            kernel=kernel, C=C, gamma=gamma, epsilon=epsilon
        )
        self.model = MultiOutputRegressor(base_svr)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """仅用训练集拟合"""
        self.model.fit(X_train, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


def build_svr(model_cfg: dict, n_targets: int = None) -> SVRModel:
    return SVRModel(
        kernel=model_cfg.get("kernel", "rbf"),
        C=model_cfg.get("C", 1.0),
        gamma=model_cfg.get("gamma", "scale"),
        epsilon=model_cfg.get("epsilon", 0.1),
    )
