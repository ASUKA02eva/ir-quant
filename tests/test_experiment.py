import yaml
import numpy as np

from ir_quant.experiment import (
    ExperimentWorkspace,
    plot_predictions,
    save_metrics_report,
    save_predictions,
)


def test_workspace_creates_directories_and_backs_up_files(tmp_path):
    source = tmp_path / "source.yaml"
    source.write_text("name: dummy\n", encoding="utf-8")

    workspace = ExperimentWorkspace.create_new(
        root_dir=tmp_path,
        model_name="cnn1d",
        dataset_name="toy",
        exp_dir=tmp_path / "experiment",
    )
    workspace.backup_files({"config.yaml": source})
    workspace.save_yaml("inline.yaml", {"a": 1})

    assert workspace.checkpoints_dir.exists()
    assert workspace.logs_dir.exists()
    assert workspace.results_dir.exists()
    assert workspace.figures_dir.exists()
    assert (workspace.exp_dir / "config.yaml").exists()
    assert yaml.safe_load(
        (workspace.exp_dir / "inline.yaml").read_text(encoding="utf-8")
    ) == {"a": 1}


def test_report_saves_predictions_and_metrics(tmp_path):
    results_dir = tmp_path / "results"
    y_true = np.array([[1.0, 2.0], [2.0, 3.0]])
    y_pred = y_true + 0.5

    save_predictions(results_dir, y_true, y_pred)
    report_path = save_metrics_report(
        results_dir,
        global_metrics={"rmse": 0.5, "r2": 0.9},
        per_target_metrics={"a": {"rmse": 0.5}},
        target_names=["a", "b"],
        n_samples=2,
    )

    assert (results_dir / "y_true.npy").exists()
    assert (results_dir / "y_pred.npy").exists()
    report = yaml.safe_load(report_path.read_text(encoding="utf-8"))
    assert report["n_test_samples"] == 2
    assert report["target_names"] == ["a", "b"]
    assert report["global_metrics"]["rmse"] == 0.5


def test_plot_predictions_creates_file(tmp_path):
    figures_dir = tmp_path / "figures"
    y_true = np.array([[1.0], [2.0], [3.0]])
    y_pred = np.array([[1.1], [1.9], [3.2]])

    plot_predictions(
        figures_dir,
        y_true=y_true,
        y_pred=y_pred,
        target_names=["a"],
    )

    assert (figures_dir / "pred_vs_true.png").exists()
