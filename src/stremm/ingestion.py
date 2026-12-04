"""Ingestion: windows, a bounded buffer, delayed-label joins, and label routing (ING-1..3).

Label routing follows the V-refresh policy of the manuscript (Section III-E):

* While no job runs, a late label simply completes an item that stays in the buffer.
* After a trigger the trainer takes a snapshot B of the labelled buffer. From then on the
  first ``n`` labelled items that *arrived after the triggering window* go to the validation
  set V. Later labelled items go to the delta log.
* A late label for an item that arrived before the trigger is training data that missed the
  snapshot, so it goes to the delta log and never to V.

Every item id therefore lives in exactly one of B, V, or the delta log (VAL-1).
"""

from __future__ import annotations

import random
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Item:
    id: Any
    x: Any
    y: Any = None
    ts: float = field(default_factory=time.time)
    seq: int = -1  # arrival order, assigned by Ingestion


class ReplayReservoir:
    """Uniform reservoir of labelled items, used as replay data for fit-only models."""

    def __init__(self, size: int, seed: int = 0) -> None:
        if size < 0:
            raise ValueError("size must be non-negative")
        self.size = size
        self._items: list[Item] = []
        self._seen = 0
        self._rng = random.Random(seed)

    def add(self, item: Item) -> None:
        self._seen += 1
        if self.size == 0:
            return
        if len(self._items) < self.size:
            self._items.append(item)
            return
        j = self._rng.randrange(self._seen)
        if j < self.size:
            self._items[j] = item

    def sample(self, exclude_ids: set[Any] | None = None) -> list[Item]:
        exclude = exclude_ids or set()
        return [i for i in self._items if i.id not in exclude]

    def __len__(self) -> int:
        return len(self._items)


class Ingestion:
    def __init__(self, window_size: int, buffer_cap: int, delta_cap: int, seed: int = 0) -> None:
        if window_size < 1 or buffer_cap < window_size or delta_cap < 1:
            raise ValueError("invalid ingestion sizes")
        self.window_size = window_size
        self.buffer_cap = buffer_cap
        self.delta_cap = delta_cap
        self._buffer: OrderedDict[Any, Item] = OrderedDict()
        self._window: list[Item] = []
        self._seq = 0
        self._rng = random.Random(seed)
        # label routing state
        self._mode = "idle"  # idle | collect_v | delta
        self._trigger_seq = -1
        self._v_target = 0
        self._v: list[Item] = []
        self._delta: list[Item] = []
        self._delta_seen = 0
        # counters
        self.dropped_labels = 0
        self.duplicate_labels = 0

    # -- items ----------------------------------------------------------------------
    def add(self, item: Item) -> list[Item] | None:
        """Add an item; return the completed window when one fills."""
        if item.id in self._buffer:
            raise ValueError(f"duplicate item id in buffer: {item.id!r}")
        item.seq = self._seq
        self._seq += 1
        self._buffer[item.id] = item
        while len(self._buffer) > self.buffer_cap:
            self._buffer.popitem(last=False)
        self._window.append(item)
        if len(self._window) >= self.window_size:
            window, self._window = self._window, []
            return window
        return None

    def get(self, item_id: Any) -> Item | None:
        return self._buffer.get(item_id)

    @property
    def last_seq(self) -> int:
        """Arrival number of the most recent item (-1 before any item)."""
        return self._seq - 1

    def recent(self, n: int) -> list[Item]:
        items = list(self._buffer.values())
        return items[-n:] if n > 0 else []

    # -- labels ---------------------------------------------------------------------
    def attach_label(self, item_id: Any, y: Any) -> str:
        """Join a label to its item and route it. Returns where the item went."""
        item = self._buffer.get(item_id)
        if item is None:
            self.dropped_labels += 1
            return "dropped"
        if item.y is not None:
            self.duplicate_labels += 1
            return "duplicate"
        item.y = y
        if self._mode == "idle":
            return "buffer"
        if self._mode == "collect_v" and item.seq > self._trigger_seq:
            self._v.append(item)
            if len(self._v) >= self._v_target:
                self._mode = "delta"
            return "validation"
        self._add_delta(item)
        return "delta"

    def _add_delta(self, item: Item) -> None:
        self._delta_seen += 1
        if len(self._delta) < self.delta_cap:
            self._delta.append(item)
            return
        j = self._rng.randrange(self._delta_seen)  # reservoir sample on overflow
        if j < self.delta_cap:
            self._delta[j] = item

    # -- job lifecycle --------------------------------------------------------------
    def snapshot_labelled(self, since_seq: int | None = None) -> list[Item]:
        """Training snapshot B: a copy of the labelled items now in the buffer.

        With ``since_seq`` only items that arrived at or after that number are included.
        """
        return [i for i in self._buffer.values()
                if i.y is not None and (since_seq is None or i.seq >= since_seq)]

    def begin_collection(self, v_target: int) -> None:
        if self._mode != "idle":
            raise RuntimeError("a collection is already in progress")
        if v_target < 1:
            raise ValueError("v_target must be at least 1")
        self._mode = "collect_v"
        self._trigger_seq = self._seq - 1
        self._v_target = v_target
        self._v, self._delta, self._delta_seen = [], [], 0

    def end_collection(self) -> None:
        self._mode = "idle"
        self._v, self._delta, self._delta_seen = [], [], 0
        self._trigger_seq = -1

    @property
    def validation_items(self) -> list[Item]:
        return list(self._v)

    @property
    def validation_ready(self) -> bool:
        return self._mode != "idle" and len(self._v) >= self._v_target

    def drain_delta(self) -> list[Item]:
        out, self._delta = self._delta, []
        return out

    @property
    def mode(self) -> str:
        return self._mode
