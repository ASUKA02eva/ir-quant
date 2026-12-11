from .predictor import build_predictor
from .torch_predictor import SpectrumPredictor, TorchSpectrumPredictor
from .sklearn_predictor import SklearnSpectrumPredictor

SpectralInferencer = SpectrumPredictor

__all__ = [
    "build_predictor",
    "SpectrumPredictor",
    "TorchSpectrumPredictor",
    "SklearnSpectrumPredictor",
    "SpectralInferencer",
]
