"""Plants of the verified core binding's refusals (`tensor_engine.core`), on stand-ins for the library's replies, so
they run where the core is not built; of the suite's session check that it is built; and of the separability decider
(`separable.separable`)."""
from __future__ import annotations

import inspect
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pytest

from tensor_engine import core, index_maps, separable
from tensor_engine.calculus import Elementwise
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.graph import Dim
from tensor_engine.linear_filter import Filter
from tensor_engine.model_zoo.models import deep_transformer, transformer
from tensor_engine.symbolic_betas import Gaps
from tests.conftest import check_core_built
from tests.plants import Plant


def _step_bound(betas, reply=None):
    """`core._step_bound` of Adam's pair at ``betas``, the library's reply replaced by ``reply`` when given."""
    pair = Elementwise().step_bounds(Gaps.betas())[0]
    core._step_bound.cache_clear()
    if reply is None:
        return core._step_bound(betas, *pair)
    with mock.patch.object(core, "ask", return_value=reply):
        return core._step_bound(betas, *pair)


class _Library:
    """A stand-in for the loaded library whose initialisation answers ``status``."""

    def __init__(self, status: int):
        self.te_core_request, self.te_core_text, self.te_core_release = (mock.Mock() for _ in range(3))
        self.te_core_init = lambda: status


def _loaded(status: int, loads: bool = True):
    def load(path):
        if not loads:
            raise OSError("libgmp.so.10: cannot open shared object file")
        return _Library(status)
    with mock.patch.object(core, "LIBRARY", Path(__file__)), mock.patch("ctypes.PyDLL", load):
        return core._load()


def _replayed(built: bool):
    """A one-line log of `le 1 <= 1` replayed against a stand-in core answering as logged."""
    with tempfile.TemporaryDirectory() as root, mock.patch.object(core, "available", lambda: built), \
            mock.patch.object(core, "request", lambda text: "ok true"):
        log = Path(root) / "core.log"
        log.write_text("le 1 1 0 1 1 0\tok true\n", encoding="utf-8")
        return core.replay(log)


def _asked(reply: str):
    """`ask` on a stand-in reply."""
    with mock.patch.object(core, "request", return_value=reply):
        return core.ask("le 1 0 1 0")


def _sign(reply: str | None):
    """Compare an empty product on a stand-in library, or with none built."""
    core.clear_cache()
    lib = object() if reply else None
    with mock.patch.object(core, "_LIB", lib), mock.patch.object(core, "request", return_value=reply):
        return core.sign_of_product([])


def _time(built: bool):
    with mock.patch.object(core, "_LIB", object() if built else None), mock.patch.object(core, "ask", return_value=""):
        return core._time_reply("time.schedule")


def _filter(reply):
    with mock.patch.object(core, "ask", return_value=reply):
        return inspect.unwrap(core._filter_report)((Mono(), Mono()), None, Filter((1,)))


def _shift(built: bool, x=Mono()):
    lib = object() if built else None
    with mock.patch.object(core, "_LIB", lib), mock.patch.object(core, "ask", return_value="1 1 0"):
        return core.unit_shift(x, Mono.of(experts=-1))


def _rounded(reply: str):
    """`time_round` on a stand-in core replying ``reply`` to a round that reads nothing."""
    with mock.patch.object(core, "_LIB", object()), mock.patch.object(core, "request", return_value=reply):
        return core.time_round({}, 1, {}, (), core.TimeState())


def _profile(extra):
    from tensor_engine.defn.term import Input
    x = Input((), 0)
    reply = core.ask("chart.profile 0 0 1 x") + extra
    with mock.patch.object(core, "ask", return_value=reply):
        return core.chart_profile(x, False, False)


def _zero_floor(shift):
    """sqrt(x + shift) read on the half-line x >= 0."""
    from tensor_engine.defn.term import Const, Input, co
    x = Input((), 0)
    return core.chart_profile(co("sqrt", co("add", x, Const((), shift)) if shift else x), True, False)


def _chart(extra):
    from tensor_engine.defn.term import Input
    reply = core.ask("chart 0 0 1 1 1 x") + extra
    with mock.patch.object(core, "ask", return_value=reply):
        return core.chart(Input((), 0), 1)


def _moments(reply: str):
    """`half_line_moments` of a term nothing cached, on a stand-in reply."""
    with mock.patch.object(core, "ask", return_value=reply):
        return core.half_line_moments.__wrapped__("stand-in")


def _requested(built: bool):
    """`request` with a stand-in library replying ``ok`` or none."""
    lib = mock.Mock()
    lib.te_core_text.return_value = b"ok"
    with mock.patch.object(core, "_LIB", lib if built else None):
        return core.request("proved")


def _session_check(built: bool):
    """The suite's session check with a stand-in library loaded or none."""
    with mock.patch.object(core, "_LIB", object() if built else None):
        return check_core_built()


def _regrouped(*features, cells=4, scaled=False, fixed=False):
    """A map merging dims a and b into d, with ``features`` (kind, out, in, lo, hi) naming dims by their names; a is
    a growing dim of 4 at the base build (``fixed``: a fixed dim of 4)."""
    dims = {name: Dim(name, Mono.of(width=1), 4) for name in "abdk"}
    if fixed:
        dims["a"] = Dim("a", Mono.of(), 4)
    return index_maps.Map(features=tuple((kind, dims[out], dims[inn], lo, hi) for kind, out, inn, lo, hi in features),
                          regroups=(index_maps.Regroup(dims["d"], dims["a"], dims["b"], cells, False, scaled),))


def _flags(short: int = 0):
    """`Batch.flags` of transformer() on a stand-in core deciding every tensor and op separable, ``short`` flags
    missing."""
    graph = transformer()
    flags = (True,) * (len(graph.tensors) + len(graph.ops) - short)
    with mock.patch.object(core, "available", lambda: True), mock.patch.object(separable, "_decided",
                                                                               return_value=flags):
        return separable.Batch(graph).flags


PLANTS = {
    "tests.conftest:check_core_built": Plant(lambda: _session_check(False), lambda: _session_check(True),
                                             raises=pytest.UsageError),
    "tensor_engine.core:_load": (Plant(lambda: _loaded(1), lambda: _loaded(0), raises=core.CoreError),
                                 Plant(lambda: _loaded(0, loads=False), lambda: _loaded(0), raises=core.CoreError)),
    "tensor_engine.core:_name": Plant(lambda: core._name(""), lambda: core._name("width"), raises=core.CoreError),
    "tensor_engine.core:request": Plant(lambda: _requested(False), lambda: _requested(True), raises=core.CoreError),
    "tensor_engine.core:decode_reply": Plant(lambda: _asked("error a malformed scale"), lambda: _asked("ok true"),
                                    raises=core.CoreError),
    "tensor_engine.core:unit_shift": (
        Plant(lambda: _shift(False), lambda: _shift(True), raises=DerivationError),
        Plant(lambda: _shift(True, Mono.of(batch=1).min(Mono.of(tokens=1))), lambda: _shift(True), raises=TypeError)),
    "tensor_engine.core:sign_of_product": (
        Plant(lambda: _sign(None), lambda: _sign("ok 0"), raises=DerivationError),
        Plant(lambda: _sign("error undecided"), lambda: _sign("ok 0"), raises=ValueError)),
    "tensor_engine.core:_time_reply": Plant(lambda: _time(False), lambda: _time(True), raises=DerivationError),
    "tensor_engine.core:filter_reply.<locals>.result": Plant(
        lambda: _filter("invalid"), lambda: _filter("pole"), raises=core.CoreError),
    "tensor_engine.core:_filter_report": Plant(
        lambda: _filter("pole trailing"), lambda: _filter("pole"), raises=core.CoreError),
    "tensor_engine.core:time_round": (
        Plant(lambda: _rounded("error overstep 1 w 0 1 1 1 width 1 1"), lambda: _rounded("ok 0 0 0 0 0 0 0"),
              raises=core.TimeOverstep),
        Plant(lambda: _rounded("error a malformed scale"), lambda: _rounded("ok 0 0 0 0 0 0 0"),
              raises=core.CoreError)),
    "tensor_engine.core:TimeState.__post_init__": Plant(
        lambda: core.TimeState("0 0 0 0 0 0 0 1"), core.TimeState, raises=core.CoreError),
    "tensor_engine.core:chart_profile": (
        Plant(lambda: _profile(" trailing"), lambda: _profile(""), raises=core.CoreError, core=True),
        # A nonnegative floor's half-line includes zero, where sqrt has no derivative and sqrt(x + 1) has one.
        Plant(lambda: _zero_floor(0), lambda: _zero_floor(1),
              fired=lambda reply: reply is None, silent=lambda reply: reply is not None, core=True)),
    "tensor_engine.core:chart": Plant(lambda: _chart(" trailing"), lambda: _chart(""), raises=core.CoreError, core=True),
    "tensor_engine.core:half_line_moments": Plant(
        lambda: _moments("1 3 0 1 0 1 1"), lambda: _moments("1 3 0 1 0 1 1 2"), raises=core.CoreError, core=True),
    "tensor_engine.core:_step_bound": (
        Plant(lambda: _step_bound((0.9, 1.0)), lambda: _step_bound((0.9, 0.99)), raises=ValueError, core=True),
        Plant(lambda: _step_bound((0.9, 0.99), "invalid"), lambda: _step_bound((0.9, 0.99), "pole"),
              raises=core.CoreError),
        Plant(lambda: _step_bound((0.9, 0.99), "pole trailing"), lambda: _step_bound((0.9, 0.99), "pole"),
              raises=core.CoreError)),
    "tensor_engine.core:replay": Plant(lambda: _replayed(False), lambda: _replayed(True), raises=core.CoreError),
    "tensor_engine.core:_exp_mono": Plant(
        lambda: core._exp_mono("width", "rank"), lambda: core._exp_mono("width:1/2", "rank"), raises=core.CoreError),
    "tensor_engine.core:_truth": Plant(lambda: core._truth("maybe"), lambda: core._truth("true"),
                                      raises=core.CoreError),
    # the last block's queries feed its attention, its MLP up projection only per-token ops: a decider ignoring the
    # `own` flags passes the first
    "tensor_engine.separable:separable": (
        Plant(lambda: separable.separable(transformer(), "W_q1"), lambda: separable.separable(transformer(), "W_up1"),
              core=True),
        # a compact stream's block feeds the next layer's attention: fires only through the feedback edges
        Plant(lambda: separable.separable(deep_transformer(), "W_up"),
              lambda: separable.separable(deep_transformer(), "unembed"), core=True)),
    # one flag per tensor and per op
    "tensor_engine.separable:Batch.flags": Plant(
        lambda: _flags(1), _flags, raises=core.CoreError,
        silent=lambda flags: all(found and all(found.values()) for found in flags)),
    "tensor_engine.index_maps:_Encoder.flat": Plant(
        lambda: index_maps._Encoder().flat(replace(index_maps.ALL, missing=frozenset({-1}))),
        lambda: index_maps._Encoder().flat(index_maps.ALL), raises=ValueError),
    "tensor_engine.index_maps:_Encoder.map": (
        Plant(lambda: index_maps._Encoder().map(_regrouped(("place", "d", "k", 0, 1), scaled=True)),
              lambda: index_maps._Encoder().map(_regrouped(scaled=True)), raises=ValueError),
        # a scaled cells that does not divide the base build's extent
        Plant(lambda: index_maps._Encoder().map(_regrouped(cells=3, scaled=True)),
              lambda: index_maps._Encoder().map(_regrouped(cells=2, scaled=True)), raises=ValueError),
        # the fixed pull (not scaled) applied to a growing major
        Plant(lambda: index_maps._Encoder().map(_regrouped()),
              lambda: index_maps._Encoder().map(_regrouped(scaled=True)), raises=ValueError),
        # a map that covers its input through a part key relation
        Plant(lambda: index_maps._Encoder().map(replace(_regrouped(scaled=True), covers=True, keys="part")),
              lambda: index_maps._Encoder().map(replace(_regrouped(scaled=True), covers=True)), raises=ValueError),
        # a fixed major scaled
        Plant(lambda: index_maps._Encoder().map(_regrouped(scaled=True, fixed=True)),
              lambda: index_maps._Encoder().map(_regrouped(fixed=True)), raises=ValueError)),
    "tensor_engine.index_maps:_Encoder.rel": Plant(lambda: index_maps._Encoder().rel(("unknown", 0)),
                                                  lambda: index_maps._Encoder().rel(("pick", 0)), raises=ValueError),
}
