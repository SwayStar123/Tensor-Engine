"""Planted faults of the target forward's check against the traced graph (`forward_check`, `Traced.check_forward`)."""
from __future__ import annotations

import ctypes
import functools
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import replace

import torch
from torch import nn
from torch.nn.utils import parametrize

from tensor_engine import trace
from tensor_engine.errors import FrontendError
from tensor_engine.forward_check import entries, links
from tensor_engine.frontend import _symbolic_trace, node_block
from tensor_engine.read_log import Reads
from tests.plants import Plant
from tests.plants.refusals_0 import _builder
from tests.test_forward_check import Policy, RoundedScale, SharedInput, Twin, TwoRounded, _activated

NOT_CHECKS = {
    "tensor_engine.frontend:Traced.check_forward.<locals>.refuse": "unplantable clean case: it raises on every call; "
                                                                   "the plants of `forward_check.check` reach it",
}
SCALE = {"width": 128}


@functools.cache
def _policy(change: str):
    """`Policy` traced at widths 8 and 16, its forward changed past width 64 by ``change``."""
    return trace(lambda width: Policy(width, change), lambda _: (torch.randn(2, 3, 8, 8),), (8, 16), {"x": "BCHW"})


def _checked(change: str = "none", target=None, forward: bool = True):
    """``change``'s trace checked afresh (no verdict reused: `Traced.passed`) against ``target`` (its own model at width
    128 by default); ``forward``: whether the trace keeps its recorded forward."""
    traced = _policy(change)
    traced = replace(traced, forward=traced.forward if forward else None)
    return traced.check_forward(Policy(128, change) if target is None else target, SCALE)


def _restated(check):
    """``check()``, a refusal raised as the folds raised it (`Traced.check_forward` restates it)."""
    try:
        return check()
    except FrontendError as refusal:
        raise refusal.__context__ from None


def _folded(change: str = "none"):
    return _restated(lambda: _checked(change))


@functools.cache
def _hidden(build):
    """``build`` (a hidden extent int(8 width / 3)) traced at widths 32 and 64."""
    return trace(build, lambda _: (torch.randn(4, 32),), (32, 64), {"x": "BF"})


def _extent(build, target):
    """`_hidden` of ``build`` checked against ``target`` at width 40."""
    return _restated(lambda: _hidden(build).check_forward(target, {"width": 40}))


@functools.cache
def _tied():
    return trace(Twin, lambda _: (torch.randn(4, 8),), (16, 32), {"x": "BF"})


def _twin(tied: bool = True):
    """`Twin`'s trace (``b`` tied to ``a``) checked against a target tying them as ``tied`` says."""
    return _restated(lambda: _tied().check_forward(Twin(64, tied=tied), {"width": 64}))


def _law(builds: int):
    """`_Builder.law` of a plain block's builder on a constant read in ``builds`` builds."""
    builder = _builder("block")
    return builder.law((1.0,) * builds)


@contextmanager
def _global_hook():
    handle = nn.modules.module.register_module_forward_hook(lambda module, args, output: None)
    try:
        yield
    finally:
        handle.remove()


def _hooked(where: str = ""):
    """`Policy` checked with a hook ``where``: on a module, on a parameter's tensor, or on every module."""
    target = Policy(128, "none")
    if where == "module":
        target.head.register_forward_hook(lambda module, args, output: None)
    elif where == "tensor":
        target.head.weight.register_hook(lambda grad: grad)
    with _global_hook() if where == "global" else nullcontext():
        return _checked(target=target)


class _Buffered(ctypes.Structure):
    """A value in a C buffer no attribute or slot reads."""
    _fields_ = [("k", ctypes.c_double)]


def _held(what: str = ""):
    """`Policy` checked holding ``what``: a lock (no copy of it can be traced), a torch parametrization or a C buffer
    (its state unreadable to the forward-state digest)."""
    target = Policy(128, "none")
    if what == "lock":
        target.lock = threading.Lock()
    elif what == "buffered":
        target.buffered = _Buffered(1.0)
    elif what == "parametrization":
        parametrize.register_parametrization(target.head, "weight", nn.Identity())
    return _checked(target=target)


def _links(wiring: str):
    """`forward_check.links` of `SharedInput` at depth 3, as `trace` reads a deeper build (``wiring``: its third
    block's)."""
    gm = _symbolic_trace(SharedInput(8, 3, wiring), (torch.randn(2, 3, 8, 8),), use_export=False)
    return links(entries(gm, lambda node: node_block(node, {"blocks": frozenset()})))


def _captured(nested: bool = False):
    with Reads().capturing([]):
        if nested:
            with Reads().capturing([]):
                pass


PLANTS = {
    "tensor_engine.forward_check:check": Plant(lambda: _checked("operation"), _checked, raises=FrontendError),
    "tensor_engine.forward_check:links": Plant(lambda: _links("parallel"), lambda: _links("serial"),
                                               raises=FrontendError),
    "tensor_engine.frontend:Traced.check_forward": (
        Plant(lambda: _checked(forward=False), _checked, raises=FrontendError),
        Plant(lambda: _checked(target=Policy(128, "none").to("meta")), _checked, raises=FrontendError)),
    "tensor_engine.frontend:Traced._check_folds": Plant(lambda: _folded("buffer"), _folded, raises=FrontendError),
    "tensor_engine.frontend:Traced._checked_blocks": Plant(lambda: _checked("buffer"), _checked, raises=FrontendError),
    "tensor_engine.frontend:_Builder.law": (
        Plant(lambda: _folded("buffer"), _folded, raises=FrontendError),
        Plant(lambda: _law(1), lambda: _law(len(_builder("block").models)), raises=RuntimeError)),
    "tensor_engine.frontend:_Builder.observed_extent": Plant(
        lambda: _extent(TwoRounded, TwoRounded(40)), lambda: _extent(RoundedScale, RoundedScale(40)),
        raises=FrontendError),
    "tensor_engine.frontend:_Builder.compare": Plant(
        lambda: _activated("probes"), lambda: _activated("approximate"), raises=FrontendError),
    "tensor_engine.frontend:_Builder.check_reads": Plant(lambda: _twin(tied=False), _twin, raises=FrontendError),
    "tensor_engine.frontend:_refuse_hooks": tuple(
        Plant(lambda where=where: _hooked(where), _hooked, raises=FrontendError)
        for where in ("module", "tensor", "global")),
    "tensor_engine.frontend:_isolated": tuple(
        Plant(lambda what=what: _held(what), _held, raises=FrontendError) for what in ("lock", "parametrization")),
    "tensor_engine.frontend:_encoded": Plant(lambda: _held("buffered"), _held, raises=FrontendError),
    "tensor_engine.read_log:Reads.capturing": Plant(lambda: _captured(nested=True), _captured, raises=RuntimeError),
}
