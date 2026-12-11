import numpy as np

from ir_quant.config import PROJECT_ROOT
from ir_quant.data.readers import (
    read_cereal_csv,
    read_corn_mat,
    read_mango_csv,
    read_marzipan_mat,
)
from ir_quant.data.splits import resolve_split_indices


def test_resolve_split_indices_group_val_maps_back_to_original_indices():
    n_samples = 40
    groups = np.repeat(np.arange(10), 4)

    result = resolve_split_indices(
        n_samples,
        {
            "test_type": "group",
            "test_size": 0.2,
            "val_type": "group",
            "val_size": 0.2,
            "random_seed": 42,
        },
        groups=groups,
    )

    train, val, test = result["train"], result["val"], result["test"]
    assert len(set(train) & set(val)) == 0
    assert len(set(train) & set(test)) == 0
    assert len(set(val) & set(test)) == 0
    assert set(train) | set(val) | set(test) == set(range(n_samples))
    assert len(set(groups[train]) & set(groups[val])) == 0
    assert len(set(groups[train]) & set(groups[test])) == 0
    assert len(set(groups[val]) & set(groups[test])) == 0


def test_resolve_split_indices_official_three_way():
    labels = np.array(["Cal", "Cal", "Tuning", "Val Ext", "Cal"])

    result = resolve_split_indices(
        5,
        {
            "test_type": "official_three_way",
            "train_label": "Cal",
            "val_label": "Tuning",
            "test_label": "Val Ext",
            "val_type": "random",
            "val_size": 0.2,
            "random_seed": 42,
        },
        official_labels=labels,
    )

    assert result["train"].tolist() == [0, 1, 4]
    assert result["val"].tolist() == [2]
    assert result["test"].tolist() == [3]


def test_corn_has_three_instrument_views():
    raw_path = PROJECT_ROOT / "data" / "raw" / "corn" / "corn.mat"

    shapes = {}
    for instrument in ("m5", "mp5", "mp6"):
        X, y, meta = read_corn_mat(str(raw_path), instrument=instrument)
        shapes[instrument] = X.shape
        assert y.shape == (80, 4)
        assert len(meta["wavelength"]) == 700
        assert meta["instrument"] == instrument

    assert shapes == {"m5": (80, 700), "mp5": (80, 700), "mp6": (80, 700)}


def test_marzipan_nirs1_reader():
    raw_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "marzipan"
        / "marzipanWEBdata.mat"
    )

    X, y, meta = read_marzipan_mat(str(raw_path), instrument="NIRS1")

    assert X.shape == (32, 1000)
    assert y.shape == (32, 2)
    assert len(meta["wavelength"]) == 1000
    assert meta["label_names"] == ["Sugar (w/w %)", "Moisture (w/w %)"]


def test_mango_reader_keeps_official_split_labels():
    raw_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "mango"
        / "NAnderson2020MendeleyMangoNIRData.csv"
    )

    X, y, meta = read_mango_csv(str(raw_path))

    assert X.shape == (11691, 306)
    assert y.shape == (11691, 1)
    assert len(meta["wavelength"]) == 306
    assert set(meta["split_labels"]) == {"Cal", "Tuning", "Val Ext"}


def test_cereal_foss6500_reader():
    raw_dir = PROJECT_ROOT / "data" / "raw" / "cereal" / "foss6500"
    files = [
        str(raw_dir / "BarleyGround_sensAIfood_UnivCordoba.csv"),
        str(raw_dir / "Wheat2_sensAIfood_UnivCordoba.csv"),
        str(raw_dir / "WheatGround_sensAIfood_UnivCordoba_v2.csv"),
    ]

    X, y, meta_df, meta = read_cereal_csv(files)

    assert X.shape == (21, 1050)
    assert y.shape == (21, 2)
    assert meta["instrument"] == "FOSS_NIRSystem6500"
    assert len(meta["wavelength"]) == 1050
