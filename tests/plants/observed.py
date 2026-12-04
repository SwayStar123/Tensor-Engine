"""Planted faults of the observer's unseen uses (`tensor_engine.observed`)."""
from __future__ import annotations

from unittest import mock

import torch
from torch.testing._internal.two_tensor import TwoTensor

from tensor_engine import observed
from tests.plants import Plant


def _unseen(wrapped: bool = False, reduced: bool = False) -> str | None:
    """Why a forward of one matmul (on a wrapper subclass; at a reduced precision) leaves some use unseen."""
    x = torch.randn(2, 2)
    with mock.patch.object(observed, "_reduced", lambda device: reduced), observed._Uses() as uses:
        (TwoTensor(x, x) if wrapped else x) @ x
    return uses.unseen()


PLANTS = {
    "tensor_engine.observed:_Uses.unseen": (
        Plant(lambda: _unseen(wrapped=True), _unseen), Plant(lambda: _unseen(reduced=True), _unseen)),
}
