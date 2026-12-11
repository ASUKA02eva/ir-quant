from sklearn.cross_decomposition import PLSRegression
import numpy as np


class PLSRModel:
    def __init__(self, n_components: int = 10, scale: bool = False):
        self.model = PLSRegression(n_components=n_components, scale=scale)
        self.n_components = n_components

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """仅用训练集拟合模型"""
        self.model.fit(X_train, y_train)
        self.coef_ = self.model.coef_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


def build_plsr(model_cfg: dict, n_targets: int = None) -> PLSRModel:
    return PLSRModel(
        n_components=model_cfg.get("n_components", 10),
        scale=model_cfg.get("scale", False),
    )
