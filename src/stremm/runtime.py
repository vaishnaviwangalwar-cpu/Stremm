"""Runtime: the learning loop (Algorithm 1 of the manuscript) with promotion safety.

``feed`` and ``attach_label`` run on the caller's thread and never wait for the worker.
``poll`` advances the shadow job through its phases:

    train -> replay (zero or more rounds) -> wait_v -> validate -> promote | reject

Promotion (PRM-1, PRM-2, PRM-4):

* The candidate is warmed on recent inputs, then the serving pointer is swapped in one
  operation. The previous champion is retained.
* For the next ``n_m`` labelled items that arrived after the swap, the retained champion is
  shadow-scored against the promoted model. If the promoted model is worse by more than the
  radius, the pointer reverts (rollback) and the budget controller backs off.
* Operators can freeze updates, force a rollback, and (with ``require_approval``) approve or
  reject a candidate that passed validation. Every action is recorded.

All public methods take one re-entrant lock, so API threads and the stream thread can call
them concurrently. Prediction does not use this lock.
"""

from __future__ import annotations

import itertools
import random
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from typing import Any

from .adapter import clip_loss, supports_fresh, supports_update
from .budget import BudgetController
from .config import Config
from .gate import Gate, GateScore
from .ingestion import Ingestion, Item, ReplayReservoir
from .registry import Registry
from .serving import Predictor, ServedModel, ServingPointer
from .trainer import ShadowTrainer
from .validator import Validator, default_validation_size


@dataclass
class Job:
    version: str
    champion_version: str
    candidate: Any
    training: list[Item]
    replay: list[Item]
    future: Future
    started_window: int
    phase: str = "train"  # train | replay | wait_v | pending_approval
    delta_all: list[Item] = field(default_factory=list)
    rounds: int = 0
    t_train: float = 0.0
    t_replay: float = 0.0
    ready_at: float | None = None
    worker_pid: int | None = None


@dataclass
class Monitor:
    """Post-promotion shadow scoring of the retained champion."""

    previous: ServedModel
    current_version: str
    start_seq: int
    target: int
    items: list[Item] = field(default_factory=list)


@dataclass
class Pending:
    job: Job
    result: Any
    timings: dict[str, Any]
    validation: list[Item]


class Runtime:
    def __init__(
        self,
        pointer: ServingPointer,
        registry: Registry,
        cfg: Config,
        gate: Gate,
        trainer: ShadowTrainer | None = None,
        clock: Callable[[], float] = time.monotonic,
        version_prefix: str = "shadow-",
        predictor: Predictor | None = None,
        promotion_test: Any | None = None,
    ) -> None:
        self.pointer = pointer
        self.predictor = predictor
        self._lock = threading.RLock()
        self.frozen = False
        self._prev: ServedModel | None = None
        self._monitor: Monitor | None = None
        self._pending: Pending | None = None
        self.registry = registry
        self.cfg = cfg
        self.gate = gate
        self.ingestion = Ingestion(
            cfg.window_size, cfg.buffer_cap, cfg.delta_log_cap or cfg.buffer_cap, cfg.seed
        )
        self.reservoir = ReplayReservoir(cfg.replay_size, cfg.seed)
        self.validator = Validator(cfg, registry, test=promotion_test)
        self.budget = BudgetController(cfg)
        self.trainer = trainer or ShadowTrainer(cfg.worker_nice)
        self.clock = clock
        self.window_index = 0
        self.stats = {"triggers": 0, "promotions": 0, "rejections": 0, "aborted": 0, "discarded": 0,
                      "rollbacks": 0, "train_items": 0}
        self._job: Job | None = None
        self._versions = itertools.count(1)
        self._prefix = version_prefix
        self._rng = random.Random(cfg.seed)

    # -- stream interface -------------------------------------------------------------
    def feed(self, item: Item) -> GateScore | None:
        with self._lock:
            window = self.ingestion.add(item)
            if window is None:
                return None
            return self._on_window(window)

    def attach_label(self, item_id: Any, y: Any) -> str:
        with self._lock:
            outcome = self.ingestion.attach_label(item_id, y)
            if outcome not in ("dropped", "duplicate"):
                item = self.ingestion.get(item_id)
                if item is not None:
                    self.reservoir.add(item)
                    self._observe_for_monitor(item)
            return outcome

    @property
    def job_active(self) -> bool:
        with self._lock:
            return self._job is not None

    @property
    def training_in_flight(self) -> bool:
        """True while the worker is training or replaying (not while waiting for labels)."""
        with self._lock:
            return self._job is not None and self._job.phase in ("train", "replay")

    # -- window handling --------------------------------------------------------------
    def _on_window(self, window: list[Item]) -> GateScore:
        self.window_index += 1
        champion = self.pointer.current()
        score = self.gate.score(window, champion.model)
        if self.cfg.log_windows:
            self.registry.record(
                "window_scored",
                {"window": self.window_index, **score.to_dict()},
                champion_version=champion.version,
            )
        if score.triggered:
            self._maybe_start_job(score, champion)
        self.poll()
        return score

    def _maybe_start_job(self, score: GateScore, champion: ServedModel) -> None:
        if self._job is not None or self.frozen or self._monitor is not None:
            return  # one job at a time; no new job while frozen or while the swap is monitored
        if not self.budget.can_start(self.window_index):
            return
        window_used = "buffer"
        training = self.ingestion.snapshot_labelled()
        if self.cfg.training_window == "since_onset" and score.onset_seq is not None:
            # train on data since the estimated change, with one window of margin
            since = score.onset_seq - self.cfg.window_size
            recent = self.ingestion.snapshot_labelled(since_seq=since)
            if len(recent) >= self.cfg.min_train_items:
                training, window_used = recent, "since_onset"
            else:
                window_used = "buffer (too few items since onset)"
        elif self.cfg.training_window == "since_onset":
            window_used = "buffer (no onset estimate)"
        if len(training) < self.cfg.min_train_items:
            return
        self.gate.reset()
        self.budget.start()
        self.stats["triggers"] += 1
        version = f"{self._prefix}{next(self._versions)}"
        n = default_validation_size(self.cfg)
        self.ingestion.begin_collection(n)
        train_ids = {i.id for i in training}
        replay = self.reservoir.sample(exclude_ids=train_ids)
        init = self.cfg.candidate_init
        if init == "fresh" and supports_fresh(champion.model):
            candidate = champion.model.fresh()
        else:
            # "fresh" was requested but the model cannot build one: fall back and say so
            init = "clone" if init == "clone" else "clone (fresh unsupported)"
            candidate = champion.model.clone()
        self.stats["train_items"] += len(training) + (
            0 if supports_update(candidate) else len(replay))
        future = self.trainer.submit("train", candidate, training, replay)
        self._job = Job(version, champion.version, candidate, training, replay, future,
                        self.window_index)
        self.registry.record("trigger", {"window": self.window_index, **score.to_dict()},
                             champion_version=champion.version, candidate_version=version)
        self.registry.record(
            "job_started",
            {"n_train": len(training), "n_replay": len(replay), "validation_size": n,
             "candidate_init": init, "training_window": window_used,
             "onset_seq": score.onset_seq},
            champion_version=champion.version,
            candidate_version=version,
        )

    # -- job lifecycle ----------------------------------------------------------------
    def poll(self) -> None:
        with self._lock:
            self._poll()

    def _poll(self) -> None:
        job = self._job
        if job is None:
            return
        if job.phase in ("train", "replay"):
            if not job.future.done():
                return
            try:
                out = job.future.result()
            except BrokenProcessPool as exc:
                self.trainer.reset()
                self._end(job, "job_aborted", {"reason": "worker_failed", "detail": str(exc)})
                return
            except Exception as exc:  # noqa: BLE001 - any worker error aborts the job
                self._end(job, "job_aborted", {"reason": "worker_error", "detail": repr(exc)})
                return
            job.candidate = out.candidate
            job.worker_pid = out.worker_pid
            if job.phase == "train":
                job.t_train += out.seconds
            else:
                job.t_replay += out.seconds
            self._next_phase(job)
        if self._job is job and job.phase == "wait_v":
            self._try_validate(job)

    def _next_phase(self, job: Job) -> None:
        new = self.ingestion.drain_delta()
        if not new or not self.cfg.delta_replay:  # replay off: the delta is dropped (ablation e)
            job.phase, job.ready_at = "wait_v", self.clock()
            return
        job.rounds += 1
        if job.rounds > self.cfg.max_replay_rounds:
            self._end(job, "job_aborted", {"reason": "replay_not_converging",
                                           "rounds": job.rounds, "pending": len(new)})
            return
        job.delta_all.extend(new)
        cap = self.ingestion.delta_cap
        if len(job.delta_all) > cap:
            job.delta_all = self._rng.sample(job.delta_all, cap)
        job.phase = "replay"
        self.stats["train_items"] += (
            len(new) if supports_update(job.candidate)
            else len(job.training) + len(job.replay) + len(job.delta_all)
        )
        job.future = self.trainer.submit("replay", job.candidate, job.training, job.replay,
                                         job.delta_all, new)

    def _try_validate(self, job: Job) -> None:
        assert job.ready_at is not None
        if not self.ingestion.validation_ready:
            elapsed = self.clock() - job.ready_at
            a_max = max(self.cfg.a_max_factor * (job.t_train + job.t_replay),
                        self.cfg.a_max_floor_seconds)
            if elapsed > a_max:
                self._end(job, "candidate_discarded", {"reason": "a_max", "waited_s": elapsed,
                                                       "a_max_s": a_max})
            return
        champion = self.pointer.current()
        if champion.version != job.champion_version:
            self._end(job, "candidate_discarded", {"reason": "champion_changed"})
            return
        validation = self.ingestion.validation_items
        result = self.validator.evaluate(
            champion.model, job.candidate, validation, job.training, job.delta_all,
            champion_version=champion.version, candidate_version=job.version,
        )
        timings = {
            "t_train_s": job.t_train,
            "t_replay_s": job.t_replay,
            "t_validation_wait_s": self.clock() - job.ready_at,
            "replay_rounds": job.rounds,
            "n": result.n,
            "worker_pid": job.worker_pid,
        }
        if not result.promote:
            self.stats["rejections"] += 1
            self._end(job, "rejection", {**result.to_dict(), **timings})
            return
        if self.frozen:
            self._end(job, "candidate_discarded",
                      {"reason": "frozen", **result.to_dict(), **timings})
            return
        if self.cfg.require_approval:
            job.phase = "pending_approval"
            self._pending = Pending(job, result, timings, list(validation))
            self.registry.record("control_action", {"action": "approval_requested",
                                                    **result.to_dict()},
                                 champion_version=champion.version,
                                 candidate_version=job.version)
            return
        self._apply_promotion(job, result, timings, champion, validation)

    # -- promotion, monitoring, rollback ------------------------------------------------
    def _warm_up(self, candidate: Any) -> dict[str, Any]:
        """Run the candidate on recent inputs so the first live request is not its first."""
        n = self.cfg.warmup_requests
        inputs = self.predictor.recent_inputs(n) if self.predictor else []
        if not inputs:
            inputs = [i.x for i in self.ingestion.recent(n)]
        start = time.perf_counter()
        for x in inputs:
            candidate.predict(x)
        return {"warmup_inputs": len(inputs), "warmup_ms": (time.perf_counter() - start) * 1e3}

    def _apply_promotion(self, job: Job, result: Any, timings: dict[str, Any],
                         champion: ServedModel, validation: list[Item]) -> None:
        warm = self._warm_up(job.candidate)
        swap_start = time.perf_counter()
        self.pointer.swap(ServedModel(job.version, job.candidate, champion.encoder))
        swap_ms = (time.perf_counter() - swap_start) * 1e3
        self._prev = champion
        self.gate.on_model_change(
            [clip_loss(job.candidate.loss(i.x, i.y), self.cfg.loss_bound) for i in validation]
        )
        n_m = self.cfg.rollback_window
        n_m = default_validation_size(self.cfg) if n_m is None else n_m
        self._monitor = (
            Monitor(champion, job.version, self.ingestion.last_seq, n_m) if n_m > 0 else None
        )
        self.stats["promotions"] += 1
        self._end(job, "promotion",
                  {**result.to_dict(), **timings, **warm, "swap_ms": swap_ms,
                   "monitor_window": n_m}, success=True)

    def _observe_for_monitor(self, item: Item) -> None:
        mon = self._monitor
        if mon is None or item.seq <= mon.start_seq:
            return  # only items that arrived after the swap count
        mon.items.append(item)
        if len(mon.items) >= mon.target:
            self._finish_monitor(mon)

    def _finish_monitor(self, mon: Monitor) -> None:
        self._monitor = None
        current = self.pointer.current()
        if current.version != mon.current_version:
            return  # the champion changed in the meantime; nothing to compare
        result = self.validator.evaluate_rollback(
            mon.previous.model, current.model, mon.items,
            previous_version=mon.previous.version, current_version=current.version,
        )
        if result.revert:
            self._do_rollback("monitor", {**result.to_dict()}, mon.items)

    def _do_rollback(self, reason: str, payload: dict[str, Any],
                     items: list[Item] | None = None) -> None:
        prev = self._prev
        if prev is None:
            raise RuntimeError("no retained champion to roll back to")
        current = self.pointer.current()
        self.pointer.swap(prev)
        self._prev, self._monitor = None, None
        baseline = None
        if items:
            baseline = [clip_loss(prev.model.loss(i.x, i.y), self.cfg.loss_bound)
                        for i in items]
        self.gate.on_model_change(baseline)
        self.stats["rollbacks"] += 1
        self.budget.on_rollback(self.window_index)
        self.registry.record("rollback", {"reason": reason, "from": current.version,
                                          "to": prev.version, **payload},
                             champion_version=prev.version, candidate_version=current.version)

    # -- operator controls (PRM-4) --------------------------------------------------------
    def _control(self, action: str, **extra: Any) -> None:
        self.registry.record("control_action", {"action": action, **extra},
                             champion_version=self.pointer.current().version)

    def set_frozen(self, frozen: bool) -> None:
        """Freeze or resume updates. While frozen no job starts and no promotion is applied."""
        with self._lock:
            self.frozen = frozen
            self._control("freeze" if frozen else "unfreeze")

    def force_rollback(self) -> None:
        """Revert to the retained champion at once."""
        with self._lock:
            if self._prev is None:
                raise RuntimeError("no retained champion to roll back to")
            self._control("force_rollback")
            if self._pending is not None:
                pending = self._pending
                self._pending = None
                self._end(pending.job, "candidate_discarded",
                          {"reason": "champion_changed", **pending.result.to_dict()})
            self._do_rollback("operator", {})

    @property
    def pending_approval(self) -> dict[str, Any] | None:
        with self._lock:
            p = self._pending
            if p is None:
                return None
            return {"candidate_version": p.job.version, **p.result.to_dict()}

    def approve(self) -> None:
        """Apply the candidate that passed validation and is waiting for approval."""
        with self._lock:
            p = self._pending
            if p is None:
                raise RuntimeError("no promotion is waiting for approval")
            if self.frozen:
                raise RuntimeError("updates are frozen; unfreeze before approving")
            self._pending = None
            self._control("approve", candidate_version=p.job.version)
            champion = self.pointer.current()
            if champion.version != p.job.champion_version:
                self._end(p.job, "candidate_discarded",
                          {"reason": "champion_changed", **p.result.to_dict()})
                return
            self._apply_promotion(p.job, p.result, p.timings, champion, p.validation)

    def reject_pending(self) -> None:
        with self._lock:
            p = self._pending
            if p is None:
                raise RuntimeError("no promotion is waiting for approval")
            self._pending = None
            self._control("reject_pending", candidate_version=p.job.version)
            self.stats["rejections"] += 1
            self._end(p.job, "rejection", {**p.result.to_dict(), **p.timings,
                                           "reason": "operator"})

    def status(self) -> dict[str, Any]:
        with self._lock:
            served = self.pointer.current()
            return {
                "champion_version": served.version,
                "retained_version": self._prev.version if self._prev else None,
                "frozen": self.frozen,
                "job_phase": self._job.phase if self._job else None,
                "monitoring": self._monitor is not None,
                "pending_approval": self.pending_approval,
                "stats": dict(self.stats),
                "window": self.window_index,
            }

    def _end(self, job: Job, event: str, payload: dict[str, Any], success: bool = False) -> None:
        if event == "job_aborted":
            self.stats["aborted"] += 1
        elif event == "candidate_discarded":
            self.stats["discarded"] += 1
        self.registry.record(event, payload, champion_version=job.champion_version,
                             candidate_version=job.version)
        self.ingestion.end_collection()
        self.budget.finish(success, self.window_index)
        self._job = None

    # -- helpers ----------------------------------------------------------------------
    def _is_idle(self) -> bool:
        with self._lock:
            return self._job is None or self._job.phase == "pending_approval"

    def wait_idle(self, timeout: float = 120.0) -> None:
        """Block until no job is running (a job waiting for approval counts as idle)."""
        deadline = time.monotonic() + timeout
        while not self._is_idle():
            self.poll()
            if self._is_idle():
                return
            if time.monotonic() > deadline:
                raise TimeoutError("shadow job did not finish")
            time.sleep(0.01)

    def shutdown(self) -> None:
        self.trainer.shutdown()
