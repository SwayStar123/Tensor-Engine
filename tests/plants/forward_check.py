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
from tensor_engine.forward_check import check, entries, links
from tensor_engine.frontend import _encoded, _isolated, _symbolic_trace, carried_chains, node_block
from tensor_engine.read_log import Reads
from tensor_engine.setup_runtime import Scale
from tests.plants import Plant
from tests.plants.refusals_0 import _builder
from tests.test_forward_check import Carried, Policy, RoundedScale, SharedInput, Twin, TwoRounded, _activated

NOT_CHECKS = {
    "tensor_engine.frontend:Traced.check_forward.<locals>.refuse": "unplantable clean case: it raises on every call; "
                                                                   "the plants of `forward_check.check` reach it",
}
SCALE = {"width": 128}
REFUSE = "tensor_engine.frontend:Traced.check_forward.<locals>.refuse"     # the refusal `check` is handed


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


class _Block(nn.Module):
    def __init__(self, width, twice):
        super().__init__()
        self.conv, self.twice = nn.Conv2d(width, width, 3, padding=1), twice

    def forward(self, h):
        r = torch.relu(self.conv(h))
        return h + (torch.relu(r) if self.twice else r)


class _Stack(nn.Module):
    """A residual stack that, past one block, may differ from its first block's repeat: its forward skips its last
    block ("idle"), its later blocks run one more operation ("longer"), or one runs after the stack ("extra")."""

    def __init__(self, width, depth, change="none"):
        super().__init__()
        self.change = change if depth > 1 else "none"
        self.stem, self.head = nn.Conv2d(3, width, 3, padding=1), nn.Conv2d(width, 3, 3, padding=1)
        self.blocks = nn.ModuleList(_Block(width, self.change == "longer" and k > 0) for k in range(depth))

    def forward(self, x):
        h = self.stem(x)
        for block in self.blocks[:-1] if self.change == "idle" else self.blocks:
            h = block(h)
        return self.head(torch.relu(h) if self.change == "extra" else h)


@functools.cache
def _declared(build):
    """``build`` traced at one block, its stack declared along depth (no deeper build)."""
    return trace(lambda width: build(width, 1), lambda _: (torch.randn(2, 3, 8, 8),), (8, 16), {"x": "BCHW"},
                 stacks={"blocks": "depth"})


def _said(run, said: str):
    """``run()``, its refusal the one that says ``said``."""
    try:
        return run()
    except FrontendError as refusal:
        assert said in str(refusal), refusal
        raise


def _stacked(target=None, build=_Stack):
    """``build``'s one-block trace checked against ``target`` (default: its own four blocks)."""
    return _declared(build).check_forward(_Stack(32, 4) if target is None else target, {"width": 32, "depth": 4})


def _lengths(change: str = "none"):
    """`forward_check.check` of four `_Stack` blocks on its one-block trace, as `Traced._folded` calls it but for
    `stream_inputs`, which refuses blocks of unlike structure before it."""
    traced = _declared(_Stack)

    def block_of(node):
        return node_block(node, traced.stack_outside)

    def refuse(why):
        raise FrontendError(why)
    gm = _symbolic_trace(_Stack(32, 4, change), (torch.randn(2, 3, 8, 8),), use_export=False)
    index = {node: k for k, node in enumerate(gm.graph.nodes)}
    streams = {block: index[chain[0]] for block, chain in carried_chains(gm.graph.nodes, block_of, {}).items()}
    return check(traced.forward.entries, traced.forward.links, entries(gm, block_of, traced._unstacked_name), streams,
                 {"blocks": ("0", "1", "2", "3")}, refuse)


# a target that is not its trace's stack, and what `forward_check.check` refuses it with
STACK_FAULTS = (
    (lambda: _stacked(_Stack(32, 4, "idle")), "registers blocks ['3'] its forward never runs"),
    (lambda: _stacked(_Stack(32, 4, "extra")), "runs 8 operations outside its stacks' later blocks, the trace 7"),
    # the traced block's two outputs are both read after it: which one a later block reads, no build shows
    (lambda: _stacked(Carried(32, 4), Carried), "no deeper build shows which of its traced block's outputs"),
)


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
    """`Twin`'s trace (``b`` tied to ``a``) checked afresh against a target tying them as ``tied`` says."""
    return _restated(lambda: replace(_tied()).check_forward(Twin(64, tied=tied), {"width": 64}))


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


class _Shown(_Buffered):
    """`_Buffered` whose repr shows its value."""
    def __repr__(self):
        return f"_Shown({self.k})"


def _held(what: str = ""):
    """`_isolated` of a `Policy` holding ``what``: a lock (no copy of it can be traced), or a torch parametrization,
    the user's or setup's own multiplier."""
    target = Policy(128, "none")
    if what == "lock":
        target.lock = threading.Lock()
    else:
        parametrize.register_parametrization(target.head, "weight", nn.Identity() if what == "user" else Scale(2.0, 0))
    return _isolated(target)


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
    "tensor_engine.forward_check:check": (
        Plant(lambda: _said(lambda: _checked("operation"), "tanh (torch.tanh of norm) runs where the trace has relu"),
              _checked, raises=FrontendError, via=REFUSE),
        *(Plant(lambda f=fault, s=said: _said(f, s), _stacked, raises=FrontendError, via=REFUSE)
          for fault, said in STACK_FAULTS),
        Plant(lambda: _said(lambda: _lengths("longer"), "runs 4 operations, its first block 3"), _lengths,
              raises=FrontendError)),
    "tensor_engine.forward_check:links": Plant(lambda: _links("parallel"), lambda: _links("serial"),
                                               raises=FrontendError),
    "tensor_engine.frontend:Traced.check_forward": (
        Plant(lambda: _checked(forward=False), _checked, raises=FrontendError),
        Plant(lambda: _checked(target=Policy(128, "none").to("meta")), _checked, raises=FrontendError)),
    "tensor_engine.frontend:Traced._check_folds": Plant(lambda: _folded("buffer"), _folded, raises=FrontendError,
                                                        via="tensor_engine.frontend:_Builder.law"),
    "tensor_engine.frontend:_Builder.law": (
        Plant(lambda: _folded("buffer"), _folded, raises=FrontendError),
        Plant(lambda: _law(1), lambda: _law(len(_builder("block").models)), raises=RuntimeError)),
    "tensor_engine.frontend:_Builder.observed_extent": Plant(
        lambda: _extent(TwoRounded, TwoRounded(40)), lambda: _extent(RoundedScale, RoundedScale(40)),
        raises=FrontendError),
    "tensor_engine.frontend:_Builder.compare": Plant(
        lambda: _activated("probes"), lambda: _activated("approximate"), raises=FrontendError),
    "tensor_engine.frontend:_Builder.check_reads": Plant(lambda: _twin(tied=False), _twin, raises=FrontendError,
                                                         via="tensor_engine.frontend:_Builder.compare"),
    "tensor_engine.frontend:_refuse_hooks": tuple(
        Plant(lambda where=where: _hooked(where), _hooked, raises=FrontendError)
        for where in ("module", "tensor", "global")),
    "tensor_engine.frontend:_isolated": (Plant(lambda: _held("lock"), _held, raises=FrontendError),
                                         Plant(lambda: _held("user"), _held, raises=FrontendError)),
    "tensor_engine.frontend:_encoded": Plant(lambda: _encoded(_Buffered(1.0)), lambda: _encoded(_Shown(1.0)),
                                             raises=FrontendError),
    "tensor_engine.read_log:Reads.capturing": Plant(lambda: _captured(nested=True), _captured, raises=RuntimeError),
}
