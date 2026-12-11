from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
import numpy as np


class PCRModel:
    def __init__(self, n_components: int = 10):
        self.model = Pipeline(
            [
                ("pca", PCA(n_components=n_components)),
                ("regressor", LinearRegression()),
            ]
        )
        self.n_components = n_components

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """仅用训练集同时拟合 PCA 和回归器"""
        self.model.fit(X_train, y_train)
        self.explained_variance_ratio_ = self.model.named_steps[
            "pca"
        ].explained_variance_ratio_
        self.cumulative_variance_ = np.cumsum(self.explained_variance_ratio_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


def build_pcr(model_cfg: dict, n_targets: int = None) -> PCRModel:
    return PCRModel(n_components=model_cfg.get("n_components", 10))
