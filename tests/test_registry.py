import io
import json
import sqlite3
import threading

import pytest

from stremm import ArtifactStore, Config, Registry


def test_records_survive_restart(tmp_path):
    path = tmp_path / "reg.db"
    r = Registry(path, config_hash="abc", seed=7)
    r.record("trigger", {"score": 0.8}, champion_version="v1")
    r.close()
    r2 = Registry(path)
    (event,) = list(r2.events())
    assert event["type"] == "trigger" and event["payload"] == {"score": 0.8}
    assert event["config_hash"] == "abc" and event["seed"] == 7


def test_registry_is_append_only(tmp_path):
    r = Registry(tmp_path / "reg.db")
    r.record("promotion", {"n": 1})
    with pytest.raises(sqlite3.DatabaseError):
        r._db.execute("UPDATE events SET type = 'rollback'")
    with pytest.raises(sqlite3.DatabaseError):
        r._db.execute("DELETE FROM events")
    assert r.count() == 1


def test_unknown_event_type_rejected():
    with pytest.raises(ValueError):
        Registry().record("made_up")


def test_export_jsonl_preserves_order():
    r = Registry()
    for t in ("run_started", "window_scored", "trigger"):
        r.record(t)
    buf = io.StringIO()
    assert r.export_jsonl(buf) == 3
    types = [json.loads(line)["type"] for line in buf.getvalue().splitlines()]
    assert types == ["run_started", "window_scored", "trigger"]


def test_concurrent_writes_are_all_recorded():
    r = Registry()

    def write():
        for _ in range(200):
            r.record("window_scored", {"s": 0.1})

    threads = [threading.Thread(target=write) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert r.count("window_scored") == 1200


def test_artifact_roundtrip_and_hash(tmp_path, sklearn_adapter, data):
    reg = Registry(tmp_path / "reg.db")
    store = ArtifactStore(tmp_path / "artifacts", reg)
    digest = store.save("v1", sklearn_adapter)
    assert len(digest) == 64 and reg.count("model_registered") == 1
    restored = store.load("v1")
    probe = data[0][0]
    assert restored.predict(probe) == sklearn_adapter.predict(probe)


def test_config_hash_is_stable_and_sensitive():
    assert Config().hash() == Config().hash()
    assert Config().hash() != Config(tau=0.6).hash()
    with pytest.raises(ValueError):
        Config(weights=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        Config(delta=0.0)


def test_artifact_store_rejects_traversal_and_unregistered_or_tampered_files(
    tmp_path, sklearn_adapter
):
    with Registry(tmp_path / "reg.db") as reg:
        store = ArtifactStore(tmp_path / "artifacts", reg)
        for bad in ("", ".", "..", "../escape", "v1/sub", "v*"):
            with pytest.raises(ValueError):
                store.save(bad, sklearn_adapter)
            with pytest.raises(ValueError):
                store.load(bad)

        # unregistered .pkl file in the store directory must never be unpickled
        (tmp_path / "artifacts" / "rogue-deadbeef0000.pkl").write_bytes(b"not-a-pickle")
        with pytest.raises(FileNotFoundError):
            store.load("rogue")

        # tampered artefact fails hash verification
        digest = store.save("v1", sklearn_adapter)
        art_path = tmp_path / "artifacts" / f"v1-{digest[:12]}.pkl"
        art_path.write_bytes(b"corrupted")
        with pytest.raises(ValueError):
            store.load("v1")
