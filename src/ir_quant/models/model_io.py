import joblib


def save_sklearn_model(model, path) -> None:
    joblib.dump(model, path)


def load_sklearn_model(path):
    return joblib.load(path)
