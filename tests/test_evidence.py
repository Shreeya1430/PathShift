import numpy as np
import pandas as pd
import pytest
from ml.experiments.evidence import metrics, support
from ml.data.protocol import cache_identity
from ml.data.dataset import build_slide_table, get_official_wilds_indices


def test_metrics():
    res = metrics([0,0,1,1],[.1,.8,.7,.9])
    assert res["matrix"] == [1,1,0,2] and res["balanced_accuracy"] == .75
    assert res["precision"] == pytest.approx(2/3) and res["recall"] == 1
    assert metrics([0,0],[.1,.1])["auroc"] is None
    assert metrics([0,0],[.1,.1])["recall"] is None
    with pytest.raises(ValueError):
        metrics([1],[np.nan])


def test_nested_patch_support():
    df = pd.DataFrame(dict(label=[0,1]*80))
    eligible = np.arange(100)
    choices = [support(df,eligible,k,42) for k in [1,2,4,8,16,32]]
    for small, big in zip(choices,choices[1:]):
        assert set(small) < set(big) <= set(eligible)
        assert len(set(big))==len(big)
        assert df.label.values[big].sum()==len(big)//2
    with pytest.raises(ValueError):
        support(df,eligible,51,42)


def test_archive_and_unknown(tmp_path):
    df = pd.DataFrame(dict(patient=[4,4],slide=0,center=0,node=4,label=0,
                           image_id=[1,2],filename=["a","b"],hf_split=["train","test"],
                           x_coord=[1,2],y_coord=0))
    with pytest.raises(ValueError,match="assignment"):
        get_official_wilds_indices(df)
    path=tmp_path/"stages.csv"
    path.write_text("patient,stage,center\npatient_004_node_4.tif,other,0\n")
    assert build_slide_table(df,path,strict=False).slide_label.isna().all()
    assert cache_identity(df,"phikon","raw") != cache_identity(df,"phikon","stain_aug")
    assert cache_identity(df,"phikon","raw") != cache_identity(df.iloc[::-1],"phikon","raw")
