"""Plants of the verified core binding's refusals (`tensor_engine.core`), on stand-ins for the library's replies, so
they run where the core is not built; of the suite's session check that it is built; and of the separability decider
(`separable.separable`)."""
from __future__ import annotations

import inspect
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest import mock

from tensor_engine import core, index_maps, separable
from tensor_engine.calculus import Elementwise
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.graph import Dim
from tensor_engine.linear_filter import Filter
from tensor_engine.model_zoo.models import deep_transformer, transformer
from tensor_engine.symbolic_betas import Gaps
from tests.plants import Refusal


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


def _chart(extra):
    from tensor_engine.defn.term import Input
    reply = core.ask("chart 1 1 1 x") + extra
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


def _regrouped(*features, cells=4, scaled=False, fixed=False):
    """A map merging dims a and b into d, with ``features`` (kind, out, in, lo, hi) naming dims by their names; a is
    a growing dim of 4 at the base build (``fixed``: a fixed dim of 4)."""
    dims = {name: Dim(name, Mono.of(width=1), 4) for name in "abdk"}
    if fixed:
        dims["a"] = Dim("a", Mono.of(), 4)
    return index_maps.Map(features=tuple((kind, dims[out], dims[inn], lo, hi) for kind, out, inn, lo, hi in features),
                          regroups=(index_maps.Regroup(dims["d"], dims["a"], dims["b"], cells, False, scaled),))


CASES = {
    "tensor_engine.core:_load": (Refusal(lambda: _loaded(1), raises=core.CoreError),
                                 Refusal(lambda: _loaded(0, loads=False), raises=core.CoreError)),
    "tensor_engine.core:_name": Refusal(lambda: core._name(""), raises=core.CoreError),
    "tensor_engine.core:request": Refusal(lambda: _requested(False), raises=core.CoreError),
    "tensor_engine.core:decode_reply": Refusal(lambda: _asked("error a malformed scale"), raises=core.CoreError),
    "tensor_engine.core:unit_shift": (
        Refusal(lambda: _shift(False), raises=DerivationError),
        Refusal(lambda: _shift(True, Mono.of(batch=1).min(Mono.of(tokens=1))), raises=TypeError)),
    "tensor_engine.core:sign_of_product": (
        Refusal(lambda: _sign(None), raises=DerivationError),
        Refusal(lambda: _sign("error undecided"), raises=ValueError)),
    "tensor_engine.core:_time_reply": Refusal(lambda: _time(False), raises=DerivationError),
    "tensor_engine.core:filter_reply.<locals>.result": Refusal(lambda: _filter("invalid"), raises=core.CoreError),
    "tensor_engine.core:_filter_report": Refusal(lambda: _filter("pole trailing"), raises=core.CoreError),
    "tensor_engine.core:time_round": (
        Refusal(lambda: _rounded("error overstep 1 w 0 1 1 1 width 1 1"), raises=core.TimeOverstep),
        Refusal(lambda: _rounded("error a malformed scale"), raises=core.CoreError)),
    "tensor_engine.core:TimeState.__post_init__": Refusal(
        lambda: core.TimeState("0 0 0 0 0 0 0 1"), raises=core.CoreError),
    "tensor_engine.core:chart_profile": Refusal(lambda: _profile(" trailing"), raises=core.CoreError, core=True),
    "tensor_engine.core:chart": Refusal(lambda: _chart(" trailing"), raises=core.CoreError, core=True),
    "tensor_engine.core:half_line_moments": Refusal(
        lambda: _moments("1 3 0 1 0 1 1"), raises=core.CoreError, core=True),
    "tensor_engine.core:_step_bound": (
        Refusal(lambda: _step_bound((0.9, 1.0)), raises=ValueError, core=True),
        Refusal(lambda: _step_bound((0.9, 0.99), "invalid"), raises=core.CoreError),
        Refusal(lambda: _step_bound((0.9, 0.99), "pole trailing"), raises=core.CoreError)),
    "tensor_engine.core:replay": Refusal(lambda: _replayed(False), raises=core.CoreError),
    "tensor_engine.core:_exp_mono": Refusal(lambda: core._exp_mono("width", "rank"), raises=core.CoreError),
    "tensor_engine.core:_truth": Refusal(lambda: core._truth("maybe"), raises=core.CoreError),
    # the last block's queries feed its attention, its MLP up projection only per-token ops: a decider ignoring the
    # `own` flags passes the first
    "tensor_engine.separable:separable": (
        Refusal(lambda: separable.separable(transformer(), "W_q1"), core=True),
        # a compact stream's block feeds the next layer's attention: fires only through the feedback edges
        Refusal(lambda: separable.separable(deep_transformer(), "W_up"), core=True)),
    "tensor_engine.index_maps:_Encoder.flat": Refusal(
        lambda: index_maps._Encoder().flat(replace(index_maps.ALL, missing=frozenset({-1}))), raises=ValueError),
    "tensor_engine.index_maps:_Encoder.map": (
        Refusal(lambda: index_maps._Encoder().map(_regrouped(("place", "d", "k", 0, 1), scaled=True)),
                raises=ValueError),
        # a scaled cells that does not divide the base build's extent
        Refusal(lambda: index_maps._Encoder().map(_regrouped(cells=3, scaled=True)), raises=ValueError),
        # the fixed pull (not scaled) applied to a growing major
        Refusal(lambda: index_maps._Encoder().map(_regrouped()), raises=ValueError),
        # a map that covers its input through a part key relation
        Refusal(lambda: index_maps._Encoder().map(replace(_regrouped(scaled=True), covers=True, keys="part")),
                raises=ValueError),
        # a fixed major scaled
        Refusal(lambda: index_maps._Encoder().map(_regrouped(scaled=True, fixed=True)), raises=ValueError)),
    "tensor_engine.index_maps:_Encoder.rel": Refusal(lambda: index_maps._Encoder().rel(("unknown", 0)),
                                                     raises=ValueError),
}
