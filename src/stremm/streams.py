"""Synthetic drift streams (EVL-1, started in M1).

SEA-type generator [Street and Kim, 2001]: three features uniform on [0, 10]; the label is
1 when x0 + x1 <= theta. The third feature is irrelevant. An abrupt drift is a change of
theta; ``noise`` flips the label with that probability. Streams are fully determined by
their seed.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence

SEA_THETAS = (8.0, 9.0, 7.0, 9.5)


def sea_stream(
    n: int,
    thetas: Sequence[tuple[int, float]] = ((0, 8.0),),
    noise: float = 0.1,
    seed: int = 0,
) -> Iterator[tuple[list[float], int]]:
    """Yield ``n`` labelled examples. ``thetas`` lists (start_index, theta) change points."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if not 0.0 <= noise <= 1.0:
        raise ValueError("noise must lie in [0, 1]")
    schedule = sorted(thetas)
    if not schedule or schedule[0][0] != 0:
        raise ValueError("the first concept must start at index 0")
    rng = random.Random(seed)
    current = schedule[0][1]
    nxt = 1
    for i in range(n):
        if nxt < len(schedule) and i >= schedule[nxt][0]:
            current = schedule[nxt][1]
            nxt += 1
        x = [rng.uniform(0.0, 10.0) for _ in range(3)]
        y = int(x[0] + x[1] <= current)
        if rng.random() < noise:
            y = 1 - y
        yield x, y


def sea_stream_gradual(
    n: int,
    theta_from: float = 8.0,
    theta_to: float = 4.0,
    start: int = 3000,
    width: int = 1000,
    noise: float = 0.1,
    seed: int = 0,
) -> Iterator[tuple[list[float], int]]:
    """Gradual drift: between ``start`` and ``start + width`` each item follows the new concept
    with a probability that rises linearly from 0 to 1."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if width < 1:
        raise ValueError("width must be at least 1")
    if not 0.0 <= noise <= 1.0:
        raise ValueError("noise must lie in [0, 1]")
    rng = random.Random(seed)
    mix = random.Random(seed + 7919)
    for i in range(n):
        p_new = 0.0 if i < start else min(1.0, (i - start) / width)
        theta = theta_to if mix.random() < p_new else theta_from
        x = [rng.uniform(0.0, 10.0) for _ in range(3)]
        y = int(x[0] + x[1] <= theta)
        if rng.random() < noise:
            y = 1 - y
        yield x, y
