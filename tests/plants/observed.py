"""Planted faults of the observer's unseen uses (`tensor_engine.observed`)."""
from __future__ import annotations

from unittest import mock

import torch
from torch.testing._internal.two_tensor import TwoTensor

from tensor_engine import observed
from tests.plants import Plant
from tests.test_observed import _Axes, _found


def _unseen(wrapped: bool = False, reduced: bool = False) -> str | None:
    """Why a forward of one matmul (on a wrapper subclass; at a reduced precision) leaves some use unseen."""
    x = torch.randn(2, 2)
    with mock.patch.object(observed, "_reduced", lambda device: reduced), observed._Uses() as uses:
        (TwoTensor(x, x) if wrapped else x) @ x
    return uses.unseen()


def _opened(nested: bool) -> observed.Forward:
    """One observed forward, with (``nested``) another opened inside it."""
    x = torch.randn(4, 4, 4)
    found = _found(_Axes(), x, {"norm"})
    with observed.observed(found) as forward:
        if nested:
            with observed.observed(found):
                pass
    return forward


PLANTS = {
    "tensor_engine.observed:observed": Plant(lambda: _opened(True), lambda: _opened(False), raises=RuntimeError),
    "tensor_engine.observed:_Uses.unseen": (
        Plant(lambda: _unseen(wrapped=True), _unseen), Plant(lambda: _unseen(reduced=True), _unseen)),
}
