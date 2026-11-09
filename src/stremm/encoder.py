"""Shared encoder contract (ADP-3).

The same encoder, identified by ``version``, serves the prediction path and the learning
path so that champion and candidate see identical representations.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


class EncoderVersionMismatch(RuntimeError):
    """Raised when champion and candidate would use different encoder versions."""


@runtime_checkable
class Encoder(Protocol):
    version: str

    def encode(self, raw: Any) -> Any: ...


class IdentityEncoder:
    """Pass-through encoder for models that consume feature vectors directly."""

    def __init__(self, version: str = "identity-1") -> None:
        self.version = version

    def encode(self, raw: Any) -> Any:
        return raw


def require_same_encoder(a: Encoder, b: Encoder) -> None:
    if a.version != b.version:
        raise EncoderVersionMismatch(f"encoder version mismatch: {a.version!r} vs {b.version!r}")
