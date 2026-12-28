import hashlib
import json
from types import SimpleNamespace
import numpy as np
import pytest

from ml.experiments import full_raw as raw


def test_reserve_accounts_for_both_jobs(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    cohort = [{"patient":"slide.tif","bytes":raw.GIB}]
    monkeypatch.setattr(raw.shutil,"disk_usage",lambda _:SimpleNamespace(free=53*raw.GIB))
    with pytest.raises(OSError):
        raw.guard(cohort,1)
    assert raw.guard(cohort,0)==52*raw.GIB


def test_pack_and_validate():
    x = np.array([[1.2345, -5.4321]],dtype=np.float32)
    data, error = raw.pack(x,1,2)
    assert len(data)==4 and 0 < error < .001
    with pytest.raises(ValueError):
        raw.pack(np.array([[np.nan]]),1,1)


def test_fail_closed(monkeypatch,tmp_path):
    monkeypatch.setattr(raw,'WILDS_ROOT',str(tmp_path))
    monkeypatch.setattr(raw,'OUT',tmp_path)
    monkeypatch.setattr(raw,'STATE',tmp_path/'progress.json')
    monkeypatch.setattr(raw,'cache_identity',lambda *a:'expected')
    bb = 'phikon'
    block = np.ones((1,768),dtype='<f2').tobytes()
    raw.matrix(bb).write_bytes(block)
    meta = dict(status='running',rows=1,identity={bb:'expected'},
                sha256={bb:hashlib.sha256(block).hexdigest()})
    raw.STATE.write_text(json.dumps(meta))
    assert raw.read_complete([1],bb) is None
    meta['status']='completed'
    raw.STATE.write_text(json.dumps(meta))
    assert raw.read_complete([1],bb).shape==(1,768)
    raw.matrix(bb).write_bytes(block[:-1])
    with pytest.raises(ValueError):
        raw.read_complete([1],bb)
    meta['identity'][bb]='other'
    raw.STATE.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='identity'):
        raw.read_complete([1],bb)
