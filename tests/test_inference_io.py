import json

import numpy as np
import pandas as pd
import pytest

from ir_quant.inference.predictor import SpectrumPredictor
from ir_quant.inference.report import print_comparison
from ir_quant.inference.spectrum_io import read_csv_spectrum
from ir_quant.inference.true_values import find_true_values_file, load_true_values


def make_predictor(target_names=("a", "b")):
    predictor = SpectrumPredictor.__new__(SpectrumPredictor)
    predictor.target_names = list(target_names)
    predictor.spectral_len = 5
    predictor.method_order = []
    predictor.pre_params = {}
    predictor.dataset_cfg = {}
    predictor.print_spectrum = False
    return predictor


def test_read_csv_with_header(tmp_path):
    wavelengths = [1100, 1102, 1104, 1106, 1108]
    spectrum = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    path = tmp_path / "spectrum.csv"
    pd.DataFrame([spectrum], columns=wavelengths).to_csv(path, index=False)

    loaded = read_csv_spectrum(str(path))

    assert np.allclose(loaded, spectrum)


def test_read_csv_without_header(tmp_path):
    spectrum = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    path = tmp_path / "spectrum.csv"
    pd.DataFrame([spectrum]).to_csv(path, index=False, header=False)

    loaded = read_csv_spectrum(str(path))

    assert np.allclose(loaded, spectrum)


def test_read_column_vector_csv(tmp_path):
    spectrum = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    path = tmp_path / "spectrum.csv"
    pd.DataFrame(spectrum.reshape(-1, 1)).to_csv(
        path, index=False, header=False
    )

    loaded = read_csv_spectrum(str(path))

    assert np.allclose(loaded, spectrum)


def test_read_csv_rejects_multiple_rows(tmp_path):
    path = tmp_path / "spectrum.csv"
    pd.DataFrame(
        [[0.1, 0.2, 0.3, 0.4, 0.5], [0.2, 0.3, 0.4, 0.5, 0.6]]
    ).to_csv(path, index=False, header=False)

    with pytest.raises(ValueError, match="一条光谱"):
        read_csv_spectrum(str(path), has_header=False)


def test_load_true_values_json_npy_and_csv(tmp_path):
    values = {"a": 1.5, "b": 2.5}

    json_path = tmp_path / "true.json"
    json_path.write_text(json.dumps(values), encoding="utf-8")
    assert load_true_values(json_path, ["a", "b"]) == pytest.approx(values)

    npy_path = tmp_path / "true.npy"
    np.save(npy_path, np.array([1.5, 2.5]))
    assert load_true_values(npy_path, ["a", "b"]) == pytest.approx(values)

    csv_path = tmp_path / "true.csv"
    pd.DataFrame([values]).to_csv(csv_path, index=False)
    assert load_true_values(csv_path, ["a", "b"]) == pytest.approx(values)


def test_find_sidecar_true_values(tmp_path):
    spectrum_path = tmp_path / "sample.npy"
    np.save(spectrum_path, np.zeros(5))
    sidecar = tmp_path / "sample_true.json"
    sidecar.write_text('{"a": 1, "b": 2}', encoding="utf-8")

    assert find_true_values_file(spectrum_path) == sidecar


def test_preprocess_rejects_wrong_length_and_unknown_method():
    predictor = make_predictor()
    predictor.spectral_len = 5

    with pytest.raises(ValueError, match="长度"):
        predictor.preprocess_single(np.zeros(4))

    predictor.method_order = ["unknown"]
    with pytest.raises(ValueError, match="未知预处理"):
        predictor.preprocess_single(np.zeros(5))


def test_comparison_prints_error_percent_and_handles_zero(capsys):
    predictions = {"a": 2.0, "b": 3.0}
    true_values = {"a": 1.0, "b": 0.0}

    print_comparison(predictions, true_values, ["a", "b"])

    output = capsys.readouterr().out
    assert "True" in output
    assert "Error%" in output
    assert "+100.00%" in output
    assert "N/A" in output
