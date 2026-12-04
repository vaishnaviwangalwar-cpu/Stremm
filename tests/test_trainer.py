import os
import signal
import time
from concurrent.futures.process import BrokenProcessPool

import pytest
from sklearn.linear_model import LogisticRegression

from stremm import (
    BoundedAdapter,
    IdentityEncoder,
    Item,
    Predictor,
    ServedModel,
    ServingPointer,
    ShadowTrainer,
    sea_stream,
)
from stremm.testing import SlowAdapter
from stremm.wrappers import RiverAdapter, SklearnBatchAdapter


def labelled(n, seed=0, theta=8.0):
    return [Item(id=i, x=x, y=y) for i, (x, y) in enumerate(sea_stream(n, [(0, theta)], seed=seed))]


@pytest.fixture
def trainer():
    t = ShadowTrainer(nice=5)
    yield t
    t.shutdown()


def test_incremental_job_runs_in_another_process_and_leaves_the_champion_alone(trainer):
    from river import tree

    champion = RiverAdapter(tree.HoeffdingTreeClassifier())
    champion.update([(i.x, i.y) for i in labelled(300)])
    probe = [1.0, 1.0, 1.0]
    before = champion.predict(probe)
    out = trainer.submit("train", champion.clone(), labelled(500, seed=1, theta=3.0)).result()
    assert out.worker_pid != os.getpid()
    assert out.seconds > 0.0
    assert champion.predict(probe) == before  # the champion object was never touched


def test_fit_only_job_uses_replay_and_delta(trainer):
    champion = SklearnBatchAdapter(LogisticRegression(max_iter=300))
    champion.fit([(i.x, i.y) for i in labelled(300)])
    base = labelled(200, seed=1, theta=4.0)
    replay = labelled(50, seed=2, theta=8.0)
    delta = labelled(100, seed=3, theta=4.0)
    out1 = trainer.submit("train", champion.clone(), base, replay).result()
    out2 = trainer.submit("replay", out1.candidate, base, replay, delta, delta).result()
    assert out1.worker_pid == out2.worker_pid != os.getpid()
    assert out2.candidate is not champion
    with pytest.raises(ValueError):
        trainer.submit("nonsense", champion.clone(), base).result()


def test_killing_the_worker_does_not_affect_serving_and_the_trainer_recovers(trainer):
    model = BoundedAdapter(SlowAdapter(seconds=30.0), 1.0)
    pointer = ServingPointer(ServedModel("v1", model, IdentityEncoder()))
    predictor = Predictor(pointer)
    future = trainer.submit("train", model.clone(), labelled(10))
    deadline = time.monotonic() + 20
    while not trainer.worker_pids and time.monotonic() < deadline:
        time.sleep(0.05)
    (pid,) = trainer.worker_pids
    os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    for _ in range(100):  # serving keeps answering while the worker dies
        assert predictor.predict([0.0]).model_version == "v1"
    with pytest.raises(BrokenProcessPool):
        future.result(timeout=30)
    trainer.reset()
    fast = BoundedAdapter(SlowAdapter(seconds=0.0), 1.0)
    out = trainer.submit("train", fast.clone(), labelled(10)).result(timeout=60)
    assert out.worker_pid not in (pid, os.getpid())
