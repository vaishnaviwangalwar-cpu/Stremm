"""Systems under comparison. All share one interface: predict, feed, label, finish, summary.

A system predicts with its *current* model before it sees the label (prequential
evaluation). ``feed`` registers the item; ``label`` delivers its label, possibly late.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from river import tree
from sklearn.linear_model import LogisticRegression

from ..adapter import BoundedAdapter, supports_update
from ..config import Config
from ..encoder import IdentityEncoder
from ..gate import Gate, GateScore, NoveltyReference
from ..ingestion import Ingestion, Item, ReplayReservoir
from ..registry import Registry
from ..runtime import Runtime
from ..serving import ServedModel, ServingPointer
from ..trainer import InlineTrainer, run_job
from ..validator import BlockBootstrapTest, MeanOnlyTest
from ..wrappers import RiverAdapter, SklearnBatchAdapter
from .scenarios import Example, holdout, initial_training

# Settings used by the pilot. They differ from the PRD defaults (delta 0.05, n about 2,800)
# because an 8,000-item stream cannot supply 2,800 validation labels per decision.
PILOT = dict(window_size=100, loss_bound=1.5, buffer_cap=800, min_train_items=200,
             validation_size=1000, delta=0.1, replay_size=100)


def make_model(family: str, train: list[Example], cfg: Config) -> BoundedAdapter:
    if family == "lr":
        model: Any = SklearnBatchAdapter(LogisticRegression(max_iter=300))
        model.fit(train)
    elif family == "ht":
        model = RiverAdapter(tree.HoeffdingTreeClassifier())
        model.update(train)
    else:
        raise ValueError(f"unknown model family: {family!r}")
    return BoundedAdapter(model, cfg.loss_bound)


class System:
    name = "system"

    def predict(self, x: Any) -> Any: ...

    def feed(self, i: int, x: Any) -> None: ...

    def label(self, i: int, y: Any) -> None: ...

    def finish(self) -> None:
        pass

    def summary(self) -> dict[str, Any]:
        return {}


class StaticSystem(System):
    def __init__(self, name: str, family: str, seed: int) -> None:
        self.name = name
        self.model = make_model(family, initial_training(seed), Config(**PILOT))

    def predict(self, x: Any) -> Any:
        return self.model.predict(x)


class NativeStreamSystem(System):
    """A specialised stream learner (River): predict, then learn when the label arrives."""

    def __init__(self, name: str, kind: str, seed: int) -> None:
        self.name = name
        model = (tree.HoeffdingTreeClassifier() if kind == "ht"
                 else tree.HoeffdingAdaptiveTreeClassifier(seed=seed))
        for x, y in initial_training(seed):
            model.learn_one({j: v for j, v in enumerate(x)}, y)
        self.model = model
        self._x: dict[int, dict[int, float]] = {}

    @staticmethod
    def _d(x: Any) -> dict[int, float]:
        return {j: float(v) for j, v in enumerate(x)}

    def predict(self, x: Any) -> Any:
        out = self.model.predict_one(self._d(x))
        return 0 if out is None else out

    def feed(self, i: int, x: Any) -> None:
        self._x[i] = self._d(x)

    def label(self, i: int, y: Any) -> None:
        x = self._x.pop(i, None)
        if x is not None:
            self.model.learn_one(x, y)


@dataclass(frozen=True)
class StremmSpec:
    """One Stremm configuration. Ablations differ from the base in exactly one field."""

    name: str
    family: str = "lr"
    weights: tuple[float, float, float] = (0.4, 0.3, 0.3)
    gate: str = "composite"  # composite | always
    use_loss: bool = True
    k: int = 3
    test: str = "hoeffding"  # hoeffding | mean_only | block_bootstrap
    delta_replay: bool = True
    replay_size: int = 100
    delta_allocation: str = "sequence"
    cooldown_cap: int = 5
    candidate_init: str = "clone"
    training_window: str = "buffer"
    extra: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)


class AlwaysGate:
    """Ablation (a): every window triggers. The budget controller still limits job rate."""

    def __init__(self) -> None:
        self._n = 0

    def score(self, items: Any, model: Any) -> GateScore:
        self._n += 1
        return GateScore(D=1.0, U=None, N=1.0, S=1.0, counter=self._n, triggered=True,
                         mode="label-free", weights_used=(1.0, 0.0, 0.0))

    def reset(self) -> None:
        pass

    def on_model_change(self, baseline_losses: Any = None) -> None:
        pass

    def seed_loss_baseline(self, losses: Any) -> None:
        pass


class StremmSystem(System):
    def __init__(self, spec: StremmSpec, seed: int) -> None:
        self.name = spec.name
        self.spec = spec
        params = {**PILOT, "replay_size": spec.replay_size}
        cfg = Config(**params, weights=spec.weights, k=spec.k, delta_replay=spec.delta_replay,
                     delta_allocation=spec.delta_allocation, cooldown_cap=spec.cooldown_cap,
                     candidate_init=spec.candidate_init, training_window=spec.training_window,
                     seed=seed, log_windows=False)
        train = initial_training(seed)
        model = make_model(spec.family, train, cfg)
        if spec.gate == "always":
            gate: Any = AlwaysGate()
        else:
            gate = Gate(cfg, NoveltyReference(q=cfg.q, seed=seed).fit([x for x, _ in train]),
                        n_features=3, use_loss=spec.use_loss)
            gate.seed_loss_baseline([model.loss(x, y) for x, y in holdout(seed)])
        self.registry = Registry(config_hash=cfg.hash(), seed=seed)
        self.pointer = ServingPointer(ServedModel("v1", model, IdentityEncoder()))
        test = {"hoeffding": None, "mean_only": MeanOnlyTest(),
                "block_bootstrap": BlockBootstrapTest(seed=seed)}[spec.test]
        self.runtime = Runtime(self.pointer, self.registry, cfg, gate, trainer=InlineTrainer(),
                               promotion_test=test)

    def predict(self, x: Any) -> Any:
        return self.pointer.current().model.predict(x)

    def feed(self, i: int, x: Any) -> None:
        self.runtime.feed(Item(id=i, x=x, y=None))

    def label(self, i: int, y: Any) -> None:
        self.runtime.attach_label(i, y)

    def finish(self) -> None:
        self.runtime.wait_idle(timeout=30)

    def summary(self) -> dict[str, Any]:
        s = dict(self.runtime.stats)
        accepted = {e["candidate_version"]: e["payload"]["promote"]
                    for e in self.registry.events("validation")
                    if e["payload"].get("kind") == "promotion_check"}
        details = [
            {"S": e["payload"]["S"], "D": e["payload"]["D"], "accepted": accepted.get(
                e["candidate_version"])}
            for e in self.registry.events("trigger")
        ]
        s["trigger_details"] = [d for d in details if d["accepted"] is not None]
        s["swaps"] = self.pointer.swaps
        return s


class _RetrainBase(System):
    """Shared plumbing for the retraining baselines (window, buffer, replay reservoir)."""

    def __init__(self, name: str, family: str, seed: int, fresh: bool = False) -> None:
        self.name = name
        self.fresh = fresh
        self.cfg = Config(**PILOT, seed=seed)
        self.train = initial_training(seed)
        self.model = make_model(family, self.train, self.cfg)
        self.ing = Ingestion(self.cfg.window_size, self.cfg.buffer_cap, self.cfg.buffer_cap, seed)
        self.reservoir = ReplayReservoir(self.cfg.replay_size, seed)
        self.retrains = 0
        self.train_items = 0
        self._t = 0

    def predict(self, x: Any) -> Any:
        return self.model.predict(x)

    def label(self, i: int, y: Any) -> None:
        outcome = self.ing.attach_label(i, y)
        if outcome not in ("dropped", "duplicate"):
            item = self.ing.get(i)
            if item is not None:
                self.reservoir.add(item)

    def _retrain(self, since_seq: int | None = None) -> bool:
        batch = self.ing.snapshot_labelled()
        if since_seq is not None:
            recent = self.ing.snapshot_labelled(since_seq=since_seq)
            if len(recent) >= self.cfg.min_train_items:
                batch = recent
        if len(batch) < self.cfg.min_train_items:
            return False
        cand = self.model.fresh() if self.fresh else self.model.clone()
        replay = self.reservoir.sample({b.id for b in batch})
        out = run_job("train", cand, batch, replay, (), ())
        self.train_items += len(batch) + (0 if supports_update(cand) else len(replay))
        self.model = out.candidate
        self.retrains += 1
        return True

    def summary(self) -> dict[str, Any]:
        return {"promotions": self.retrains, "triggers": self.retrains, "rejections": 0,
                "rollbacks": 0, "train_items": self.train_items, "swaps": self.retrains}


class PeriodicRetrainSystem(_RetrainBase):
    """Blind periodic retraining on the labelled buffer, swapped in without validation."""

    def __init__(self, name: str, family: str, seed: int, period: int = 1000,
                 fresh: bool = False) -> None:
        super().__init__(name, family, seed, fresh)
        self.period = period

    def feed(self, i: int, x: Any) -> None:
        self.ing.add(Item(id=i, x=x, y=None))
        self._t += 1
        if self._t % self.period == 0:
            self._retrain()


class DetectorRetrainSystem(_RetrainBase):
    """Drift detector (the gate with drift-only weights), then retrain, with no validation."""

    def __init__(self, name: str, family: str, seed: int, cooldown_windows: int = 5,
                 fresh: bool = False, onset: bool = False) -> None:
        super().__init__(name, family, seed, fresh)
        self.onset = onset
        cfg = Config(**{**self.cfg.to_dict(), "weights": (1.0, 0.0, 0.0)})
        self.gate = Gate(cfg, NoveltyReference(q=cfg.q, seed=seed).fit(
            [x for x, _ in self.train]), n_features=3)
        self.gate.seed_loss_baseline([self.model.loss(x, y) for x, y in holdout(seed)])
        self.cooldown = cooldown_windows
        self._quiet_until = 0
        self._windows = 0

    def feed(self, i: int, x: Any) -> None:
        window = self.ing.add(Item(id=i, x=x, y=None))
        if window is None:
            return
        self._windows += 1
        score = self.gate.score(window, self.model)
        if score.triggered and self._windows >= self._quiet_until:
            since = (score.onset_seq - self.cfg.window_size
                     if self.onset and score.onset_seq is not None else None)
            if self._retrain(since):
                self.gate.on_model_change(None)
                self._quiet_until = self._windows + self.cooldown


def build_system(name: str, seed: int) -> System:
    return REGISTRY[name](seed)


def _sl(spec: StremmSpec):
    return lambda seed: StremmSystem(spec, seed)


BASE = StremmSpec("stremm_composite_lr")
ABLATIONS: dict[str, StremmSpec] = {
    "stremm_gate_off": StremmSpec("stremm_gate_off", gate="always"),                      # (a)
    "stremm_label_free": StremmSpec("stremm_label_free", use_loss=False),                 # (i)
    "stremm_k1": StremmSpec("stremm_k1", k=1),                                            # (c)
    "stremm_no_bound": StremmSpec("stremm_no_bound", test="mean_only"),                   # (d)
    "stremm_no_delta_replay": StremmSpec("stremm_no_delta_replay", delta_replay=False),   # (e)
    "stremm_no_replay": StremmSpec("stremm_no_replay", replay_size=0),                    # (f)
    "stremm_block_bootstrap": StremmSpec("stremm_block_bootstrap", test="block_bootstrap"),  # (g)
    "stremm_fixed_delta": StremmSpec("stremm_fixed_delta", delta_allocation="fixed"),     # (h)
    "stremm_no_cooldown": StremmSpec("stremm_no_cooldown", cooldown_cap=0),               # (k)
}
STREMM_SPECS: dict[str, StremmSpec] = {
    "stremm_composite_lr": BASE,
    # (b) drift-only gate; this is the primary competitor (detector, retrain, validation)
    "stremm_drift_only_lr": StremmSpec("stremm_drift_only_lr", weights=(1.0, 0.0, 0.0)),
    "stremm_composite_ht": StremmSpec("stremm_composite_ht", family="ht"),
    # incremental model, candidate trained from scratch on the recent buffer
    "stremm_composite_ht_fresh": StremmSpec("stremm_composite_ht_fresh", family="ht",
                                    candidate_init="fresh"),
    # train on data since the estimated change point instead of the whole buffer
    "stremm_composite_lr_onset": StremmSpec("stremm_composite_lr_onset",
                                            training_window="since_onset"),
    "stremm_composite_ht_fresh_onset": StremmSpec("stremm_composite_ht_fresh_onset", family="ht",
                                          candidate_init="fresh",
                                          training_window="since_onset"),
    **ABLATIONS,
}

REGISTRY = {
    "static_lr": lambda seed: StaticSystem("static_lr", "lr", seed),
    "static_ht": lambda seed: StaticSystem("static_ht", "ht", seed),
    "periodic_lr": lambda seed: PeriodicRetrainSystem("periodic_lr", "lr", seed),
    "detector_retrain_lr": lambda seed: DetectorRetrainSystem("detector_retrain_lr", "lr", seed),
    "periodic_ht_fresh": lambda seed: PeriodicRetrainSystem(
        "periodic_ht_fresh", "ht", seed, fresh=True),
    "detector_retrain_ht_fresh": lambda seed: DetectorRetrainSystem(
        "detector_retrain_ht_fresh", "ht", seed, fresh=True),
    "detector_retrain_lr_onset": lambda seed: DetectorRetrainSystem(
        "detector_retrain_lr_onset", "lr", seed, onset=True),
    "detector_retrain_ht_fresh_onset": lambda seed: DetectorRetrainSystem(
        "detector_retrain_ht_fresh_onset", "ht", seed, fresh=True, onset=True),
    "native_ht": lambda seed: NativeStreamSystem("native_ht", "ht", seed),
    "native_hat": lambda seed: NativeStreamSystem("native_hat", "hat", seed),
    **{name: _sl(spec) for name, spec in STREMM_SPECS.items()},
}
