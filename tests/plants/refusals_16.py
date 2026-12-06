"""Planted faults of kappa's stencil and width guards."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from tensor_engine.errors import LimitRefusal
from tensor_engine.tp import kappa, nulltest
from tensor_engine.tp.series import Saturated
from tensor_engine.tp.width import Limit
from tests.plants import Plant, guards


# ---- kappa's stencil --------------------------------------------------------------------------------------------
def _running(saturates: bool) -> float:
    """`_Line.running` on a forward that saturates a bounded map, or one recording nothing: a stand-in line, so only
    its saturation guard is exercised, not the running-error estimate."""
    def forward(tokens, step, inputs):
        if saturates:
            raise Saturated("input grows like r^1")
    loss = SimpleNamespace(name="y")
    limit = SimpleNamespace(tape=SimpleNamespace(entries=[], clear=lambda: None), forward=forward, params={},
                            graph=SimpleNamespace(loss_inputs=(loss,)), _final_layer=lambda t: 0,
                            values={("y", 0): torch.zeros(4, 2)}, dtype=torch.float64,
                            backward=lambda targets, loss_grads: None)
    line = SimpleNamespace(limit=limit, _at=lambda c: None, joint=(None, None, None), held=2)
    return kappa._Line.running(line, 1e-3)


def _stencil(stuck: bool) -> float:
    """`_within` on a line whose rho is linear in c, or stays put."""
    limit = SimpleNamespace(smooth_reach={})
    line = SimpleNamespace(limit=limit, forward=lambda c: limit.smooth_reach.update(n=1.0 if stuck else abs(c)))
    return kappa._within(line, 1.0)


def _noise(quantised: bool) -> tuple[float, float]:
    """ECnoise on logits constant over the window (one rounding cell), or linear in c."""
    base = torch.arange(1.0, 5.0, dtype=torch.float64)
    line = SimpleNamespace(forward=lambda c: base if quantised else c * base)
    return kappa._noise(line, 1e-3, base, None)


ONES = torch.ones(4, dtype=torch.float64)
BOX = kappa._Box(1.0, 2.0)
KAPPA = {
    "tensor_engine.tp.kappa:_Box.__truediv__": guards(kappa._Box.__truediv__, (BOX, BOX),
                                                      [(BOX, kappa._Box(-1.0, 1.0))], raises=LimitRefusal),
    "tensor_engine.tp.kappa:_Line.running": Plant(lambda: _running(True), lambda: _running(False),
                                                  raises=LimitRefusal),
    "tensor_engine.tp.kappa:_checked": guards(kappa._checked, (1e-300,), [(0.0,)], raises=LimitRefusal),
    "tensor_engine.tp.kappa:_noise.<locals>.level": Plant(lambda: _noise(True), lambda: _noise(False),
                                                          raises=LimitRefusal),
    "tensor_engine.tp.kappa:_resolved": guards(kappa._resolved, (ONES, kappa.RESOLUTION * ONES, 1e-3, "logits"),
                                               [(ONES, 2 * kappa.RESOLUTION * ONES, 1e-3, "logits")],
                                               raises=LimitRefusal),
    "tensor_engine.tp.kappa:_within": Plant(lambda: _stencil(True), lambda: _stencil(False), raises=LimitRefusal),
    "tensor_engine.tp.nulltest:threshold": guards(nulltest.threshold, (10, 0.05), [(1, 3.0)]),
    "tensor_engine.tp.width:Limit.__post_init__": guards(Limit, (0.0, 1.0, "derived"), [(1.0, 0.0, "derived")]),
}

PLANTS = KAPPA
