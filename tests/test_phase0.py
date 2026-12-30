import pytest

from src import data, store
from src.config import CFG


def test_save_is_all_or_nothing(tmp_path):
    p = tmp_path / "a.json"
    store.save_json(p, {"x": 1})
    with pytest.raises(TypeError):
        store.save_json(p, {"x": object()})
    assert store.load_json(p) == {"x": 1}


def test_resume_never_repeats_finished_work(tmp_path):
    done = []

    def work(i):
        if i == 3 and len(done) == 3:
            raise KeyboardInterrupt            # the session dies here
        done.append(i)
        return i * i
    args = (range(6), lambda i: tmp_path / f"{i}.json", work)
    with pytest.raises(KeyboardInterrupt):
        store.resume(*args, log=lambda *_: None)
    done.append("restart")
    assert store.resume(*args, log=lambda *_: None) == [0, 1, 4, 9, 16, 25]
    assert done == [0, 1, 2, "restart", 3, 4, 5]


def test_test_split_is_locked(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "FROZEN", tmp_path / "none.json")
    with pytest.raises(data.TestIsLocked):
        data.load_cord("test")


def test_config_is_consistent():
    assert sum(CFG["split"][k] for k in ("R", "C1", "C2")) == CFG["dataset"]["sizes"]["train"]


def test_loading_reads_only_the_split_it_was_asked_for(monkeypatch, tmp_path):
    datasets = pytest.importorskip("datasets")
    import huggingface_hub
    from fake_cord import dataset
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    (tmp_path / "data").mkdir()
    rows = dataset(4)
    feats = datasets.Features({"image": datasets.Image(), "ground_truth": datasets.Value("string")})
    for k in range(2):                                   # two files, to check that published order is kept
        datasets.Dataset.from_list(rows[2 * k:2 * k + 2], features=feats).to_parquet(tmp_path / f"data/train-0000{k}-of-00002-x.parquet")
    asked = {}

    def fake(name, **kw):
        asked.update(kw)
        return str(tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    monkeypatch.setitem(CFG["dataset"]["sizes"], "train", 4)
    ds = data.load_cord("train")
    assert asked["allow_patterns"] == ["data/train-*.parquet"] and asked["revision"] == CFG["dataset"]["revision"]
    assert list(ds["ground_truth"]) == [r["ground_truth"] for r in rows]
    assert data.image_of(ds[3]).size == rows[3]["image"].size
    monkeypatch.setitem(CFG["dataset"]["sizes"], "train", 5)
    with pytest.raises(ValueError, match="expected 5"):
        data.load_cord("train")
