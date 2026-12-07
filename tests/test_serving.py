import threading

import pytest

from stremm import (
    EncoderVersionMismatch,
    IdentityEncoder,
    Predictor,
    ServedModel,
    ServingPointer,
)


class Const:
    def __init__(self, tag):
        self.tag = tag

    def predict(self, x):
        return self.tag

    def clone(self):
        return Const(self.tag)

    def loss(self, x, y):
        return 0.0

    def update(self, batch):
        pass


def served(version, tag, encoder="identity-1"):
    return ServedModel(version, Const(tag), IdentityEncoder(encoder))


def test_response_carries_versions():
    p = Predictor(ServingPointer(served("v1", "A")))
    r = p.predict([1.0])
    assert (r.value, r.model_version, r.encoder_version) == ("A", "v1", "identity-1")
    assert r.latency_ms >= 0.0


def test_swap_returns_previous_champion():
    ptr = ServingPointer(served("v1", "A"))
    old = ptr.swap(served("v2", "B"))
    assert old.version == "v1" and ptr.current().version == "v2" and ptr.swaps == 1


def test_encoder_mismatch_is_rejected():
    ptr = ServingPointer(served("v1", "A", encoder="enc-1"))
    with pytest.raises(EncoderVersionMismatch):
        ptr.swap(served("v2", "B", encoder="enc-2"))
    assert ptr.current().version == "v1"  # unchanged
    ptr.swap(served("v2", "B", encoder="enc-2"), allow_encoder_change=True)
    assert ptr.current().version == "v2"


def test_no_mixed_version_responses_under_concurrent_swaps():
    """A response must never pair one model's output with another model's version tag."""
    ptr = ServingPointer(served("v1", "A"))
    predictor = Predictor(ptr)
    expected = {"v1": "A", "v2": "B"}
    stop = threading.Event()
    errors: list[str] = []
    counts = {"requests": 0}

    def swapper():
        flip = 0
        while not stop.is_set():
            flip ^= 1
            ptr.swap(served("v2", "B") if flip else served("v1", "A"))

    def worker():
        n = 0
        while not stop.is_set() and n < 4000:
            r = predictor.predict([0.0])
            if expected[r.model_version] != r.value:
                errors.append(f"{r.model_version} returned {r.value}")
            n += 1
        counts["requests"] += n

    swap_thread = threading.Thread(target=swapper)
    workers = [threading.Thread(target=worker) for _ in range(8)]
    swap_thread.start()
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    stop.set()
    swap_thread.join()
    assert not errors, errors[:3]
    assert counts["requests"] == 8 * 4000
    assert ptr.swaps > 100  # the test really exercised swapping


def test_predictor_recent_inputs_is_thread_safe_under_concurrent_predict():
    ptr = ServingPointer(served("v1", "A"))
    predictor = Predictor(ptr, history=16)
    stop = threading.Event()
    errors: list[str] = []

    def writer():
        for i in range(5000):
            try:
                predictor.predict([float(i)])
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))
                break
        stop.set()

    def reader():
        while not stop.is_set():
            try:
                recent = predictor.recent_inputs(10)
                assert len(recent) <= 10
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))
                break

    t_w = threading.Thread(target=writer)
    t_r = threading.Thread(target=reader)
    t_w.start()
    t_r.start()
    t_w.join()
    t_r.join()
    assert not errors, errors
    with pytest.raises(ValueError):
        Predictor(ptr, history=-1)
