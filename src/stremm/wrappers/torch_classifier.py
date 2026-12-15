"""Incremental CPU classifier for PyTorch modules returning raw class logits."""

import copy
import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class TorchClassifierAdapter:
    """Wrap a float32 CPU module taking batches of flat vectors and integer class IDs."""

    def __init__(self, model: nn.Module, *, lr: float = 0.01) -> None:
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be finite and positive")
        self.model = model
        self.lr = lr

    def clone(self) -> "TorchClassifierAdapter":
        return copy.deepcopy(self)

    def _logits(self, xs: list[Any]) -> torch.Tensor:
        inputs = torch.stack([torch.as_tensor(x, dtype=torch.float32) for x in xs])
        if inputs.ndim != 2 or not torch.isfinite(inputs).all():
            raise ValueError("expected flat, finite feature vectors")
        logits = self.model(inputs)
        if logits.ndim != 2 or logits.size(0) != len(xs) or logits.size(1) < 2:
            raise ValueError("expected one row of at least two logits per example")
        return logits

    @torch.inference_mode()
    def _infer(self, x: Any) -> torch.Tensor:
        training = self.model.training
        try:
            self.model.eval()
            return self._logits([x])
        finally:
            self.model.train(training)

    def predict(self, x: Any) -> int:
        return int(self._infer(x).argmax(dim=1).item())

    @staticmethod
    def _loss(logits: torch.Tensor, labels: list[int]) -> torch.Tensor:
        targets = torch.tensor(labels)
        if targets.dtype != torch.long or targets.ndim != 1:
            raise ValueError("expected integer class indices")
        if (targets < 0).any() or (targets >= logits.size(1)).any():
            raise ValueError("class index outside the model output range")
        return F.cross_entropy(logits, targets)

    def loss(self, x: Any, y: int) -> float:
        return self._loss(self._infer(x), [y]).item()

    def update(self, batch: Sequence[tuple[Any, int]]) -> None:
        """Take one SGD step on the mean cross-entropy of the batch."""
        if not batch:
            return
        training = self.model.training
        try:
            self.model.train()
            optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr)
            optimizer.zero_grad()
            logits = self._logits([x for x, _ in batch])
            loss = self._loss(logits, [y for _, y in batch])
            loss.backward()
            optimizer.step()
        finally:
            self.model.train(training)
