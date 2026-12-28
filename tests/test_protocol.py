import numpy as np
import pandas as pd
import pytest

from ml.data.dataset import build_slide_table, get_official_wilds_indices, get_loco_indices
from ml.data.protocol import reference_rows, feature_dir, read_features


@pytest.fixture
def patches():
    return pd.DataFrame(dict(image_id=range(6), filename=list("abcdef"),
        center=[0, 0, 1, 2, 3, 4], patient=[0, 0, 20, 40, 60, 80],
        node=0, slide=[0, 0, 10, 20, 30, 40], x_coord=range(6), y_coord=0,
        label=0, hf_split=["train", "validation", "validation", "test", "train", "train"]))


def test_stage_wins_over_patch_sample(tmp_path, patches):
    path = tmp_path / "stages.csv"
    path.write_text("patient,stage,center\npatient_000_node_0.tif,micro,0\n"
                    "patient_020_node_0.tif,itc,1\npatient_040_node_0.tif,negative,2\n")
    assert build_slide_table(patches.iloc[:4], path).slide_label.tolist() == [1, 1, 0]
    with pytest.raises(ValueError, match="stage"):
        build_slide_table(patches, path)


def test_split_formats(patches):
    for frame in (patches, patches.assign(split=[0, 1, 0, 0, 0, 0])):
        parts = get_official_wilds_indices(frame)
        assert {k: v.tolist() for k, v in parts.items()} == {
            "train": [0, 4, 5], "id_val": [1], "val": [2], "test": [3]}
        assert set(reference_rows(frame).image_id) == {0, 4, 5}
    with pytest.raises(ValueError):
        get_official_wilds_indices(patches.drop(columns="hf_split"))
    with pytest.raises(ValueError):
        get_official_wilds_indices(patches.assign(x_coord=0))


def test_fold_isolation(patches):
    for c in range(5):
        assert c not in reference_rows(patches, c).center.values
    assert len({feature_dir(patches, "phikon", "macenko_norm", c)
                for c in [None, *range(5)]}) == 6
    patches.loc[2, "patient"] = 0
    with pytest.raises(AssertionError, match="patient"):
        get_loco_indices(patches, 1)


def test_cache_order(tmp_path, patches):
    path = tmp_path / "features.npz"
    np.savez(path, features=np.ones((6, 2)), **patches.to_dict("list"))
    assert read_features(path, patches).shape == (6, 2)
    with pytest.raises(ValueError, match="image_id"):
        read_features(path, patches.iloc[::-1])


def test_official_file_layout(tmp_path):
    from ml.data.dataset import load_manifest
    path = tmp_path / "metadata.csv"
    path.write_text(",patient,node,x_coord,y_coord,center,tumor,slide,split\n"
                    "12,004,4,32,64,0,1,0,1\n")
    row = load_manifest(path).iloc[0]
    assert row.image_id == 12 and row.label == 1 and row.split == 1
    assert row.filename == "patient_004_node_4/patch_patient_004_node_4_x_32_y_64.png"


def test_slide_budgets_are_balanced_and_nested():
    from ml.experiments.slide_loco import support_indices
    train = pd.DataFrame({"slide_label": [0, 1] * 4}, index=range(3, 11))
    small = support_indices(train, 1, 42)
    large = support_indices(train, 2, 42)
    assert set(small) <= set(large)
    assert len(set(large)) == 4 and train.loc[large].slide_label.sum() == 2
    assert support_indices(train, 8, 42) is None
