import numpy as np

from ir_quant.config import CONFIGS_DIR, load_yaml, validate_dataset_config
from ir_quant.data.build import _build_split, _load_raw


def load_dataset(name):
    cfg = validate_dataset_config(
        load_yaml(CONFIGS_DIR / "dataset" / f"{name}.yaml")
    )
    X, y, meta = _load_raw(cfg)
    split = _build_split(cfg, X, y, meta)
    return cfg, X, y, meta, split


def test_corn_instruments_share_sample_ids_and_splits():
    data = {}
    for instrument in ("m5", "mp5", "mp6"):
        cfg, X, y, meta, split = load_dataset(f"corn_{instrument}")
        data[instrument] = (X, y, meta, split)
        assert meta["object"] == "corn"
        assert meta["cross_instrument_group"] == "corn"
        assert meta["sample_id_status"] == "shared"

    base = data["m5"]
    for instrument in ("mp5", "mp6"):
        _, y, meta, split = data[instrument]
        assert np.array_equal(base[1], y)
        assert meta["sample_ids"].tolist() == base[2]["sample_ids"].tolist()
        for key in ("train", "val", "test"):
            assert split[key] == base[3][key]


def test_marzipan_shared_setups_and_unmapped_ia260():
    data = {}
    for instrument in ("nirs1", "nirs2", "infraprover", "bomem"):
        cfg, X, y, meta, split = load_dataset(f"marzipan_{instrument}")
        data[instrument] = (y, meta, split)
        assert meta["object"] == "marzipan"
        assert meta["sample_id_status"] == "shared"

    base = data["nirs1"]
    for instrument in ("nirs2", "infraprover", "bomem"):
        y, meta, split = data[instrument]
        assert np.array_equal(base[0], y)
        assert meta["sample_ids"].tolist() == base[1]["sample_ids"].tolist()
        for key in ("train", "val", "test"):
            assert split[key] == base[2][key]

    _, _, _, ia_meta, _ = load_dataset("marzipan_ia260")
    assert ia_meta["sample_id_status"] == "unmapped"


def test_cereal_instruments_have_disjoint_sample_ids():
    _, _, _, meta_5000, _ = load_dataset("cereal_foss5000")
    _, _, _, meta_6500, _ = load_dataset("cereal_foss6500")

    assert meta_5000["sample_id_status"] == "disjoint"
    assert meta_6500["sample_id_status"] == "disjoint"
    ids_5000 = set(meta_5000["sample_ids"].tolist())
    ids_6500 = set(meta_6500["sample_ids"].tolist())
    assert not (ids_5000 & ids_6500)


def test_milk_records_spectral_blocks():
    _, _, _, meta, _ = load_dataset("milk")

    assert meta["object"] == "milk"
    assert meta["sample_id_status"] == "single"
    assert meta["active_spectral_block"] == "Trans_Tot"
    assert set(meta["spectral_blocks"]) == {
        "Trans_Dark",
        "Trans_White",
        "Trans_Sample",
        "Trans_Tot",
    }
