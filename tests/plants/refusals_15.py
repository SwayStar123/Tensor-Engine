"""Planted faults of the concrete soundness oracle: each probe refutes a wrong declaration at a corpus site and holds
at that site (or, where the kind declares nothing there, at one that does) without it."""
from __future__ import annotations

import contextlib
import functools
import itertools
from dataclasses import replace
from typing import Callable, NamedTuple
from unittest import mock

import torch

from tensor_engine import liveness, parameterize, soundness
from tensor_engine.calculus import ADAM
from tensor_engine.frontend import trace
from tensor_engine.index_maps import IndexMap, Map
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.primitives.base import KEPT, NONPOSITIVE, POSITIVE, rescaled
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tensor_engine.validate import _inputs, at_measurement, derive_for
from tests.plants import Plant
from tests.test_read_levels import sites_of
from tests.test_soundness import _corpus, _plant, keyed_mix_site, plain_softmax_site


def _zero_times_inf_table(self, op, step):
    """A table's constants that miss an infinite input reaching an empty row (0 * inf)."""
    from tensor_engine.primitives.dependence import FINITE, Known, zero_unless
    from tensor_engine.primitives.position_reduce import _tabled
    if op.attrs["operation"] != "table":
        return None
    return Known(zero_unless(_tabled(op, step.constants[0] != 0) > 0, step.out_shape),
                 torch.full(step.out_shape, FINITE))


# fact -> a wrong declaration of it (kind, `Primitive` attribute, planted value)
FAULTS = {
    "elementwise": ("softmax", "elementwise", _plant(True)),
    "extents": ("pool", "index_map", _plant(lambda op: IndexMap((Map(), Map()), None))),         # a changed count
    "local_along": ("norm", "local_along", _plant(True)),
    "copy_axes": ("linear", "copy_axes", _plant((0,))),
    "copy_flow": ("softmax", "copy_flow", _plant(lambda op: frozenset(range(len(op.output.dims))))),
    "linear_inputs": ("act", "linear_inputs", _plant((0,))),
    "applies_matrix": ("gain", "applies_matrix", _plant(True)),
    "bilinear_score": ("residual", "bilinear_score", _plant(True)),
    "odd_slots": ("act", "odd_slots", _plant((0,))),
    "affine": ("norm", "affine", _plant(True)),
    "rescaling": ("act", "rescaling", _plant(lambda op: rescaled(op, {0: 2}))),
    "multiplicative_inputs": ("add", "multiplicative_inputs", _plant(((0, 1),))),
    "parameter_multiplied_inputs": ("norm", "parameter_multiplied_inputs", _plant(())),         # its gain scales it
    "exchangeable_inputs": ("lerp", "exchangeable_inputs", _plant((0, 1))),                     # a weighted mix
    "scalar_function": ("norm", "scalar_function", _plant(())),
    "dead_entries": ("act", "dead_entries", _plant(False)),                             # relu's off piece
    "projects_backward": ("norm", "projects_backward", _plant(False)),      # the norm's y <y, g> / n
    "kinked": ("act", "scalar_function", _plant(())),                                      # relu's kink undeclared
    "noncancelling": ("linear", "noncancelling", _plant(True)),
    "entry_floor": ("linear", "entry_floor", _plant(POSITIVE)),
    "entry_ceiling": ("linear", "entry_ceiling", _plant(NONPOSITIVE)),
    "unit_l2_over": ("act", "unit_l2_over", _plant(lambda op: (op.output.dims, ()))),
    "fact_producers": ("delta_rule", "fact_producers", _plant(())),                    # the decay's gap read
    "fixed_sums": ("act", "fixed_sums", _plant(frozenset({0}))),
    "order_preserving": ("linear", "order_preserving", _plant(True)),
    "value_preserving_inputs": ("linear", "value_preserving_inputs", _plant((0,))),
    "forward_zero": ("act", "forward_zero", _plant(True)),
    "backward_zero": ("linear", "backward_zero",
                      _plant(lambda op: ([True] * len(op.inputs), None if op.param is None else True))),
    "flat_at": ("act", "flat_at", _plant(lambda op: ([False] * len(op.inputs), False))),  # relu at -1 is flat
    "normalises": ("softmax", "normalisation", _plant(None)),
    "contracts_pairs": ("contract", "contracts_pairs", _plant(False)),
    "noise_channel": ("dropout", "noise_channel", _plant(None)),                           # hide a real draw
    "eps_moment": ("norm", "eps_moment", _plant(None)),                                      # a fixed eps undeclared
    "added_table": ("offset", "added_table", _plant(None)),                              # hide a real fixed table
    "index_map": ("stop_gradient", "index_map", _plant(lambda op: IndexMap((Map(),)))),       # its gradient reads none
    "constants": ("position_reduce", "constants", _zero_times_inf_table),
    "hidden_after": ("act", "hidden_after", _plant(KEPT)),                                   # act(-inf) is finite
    "visible_keys": ("dropout", "hidden_after", _plant(KEPT)),                    # a dropped one-key row shows none
    "changes": ("norm", "divisor_nonzero", _plant(True)),                   # a vanishing divisor taken as nonzero
}
# corpus graphs searched first: the only one executing the planted kind, or the one declaring the fact
FIRST = {"noise_channel": ("conformance dropout",),
         "entry_ceiling": ("nonpositive entries",)}


def _refutes(found) -> bool:
    return isinstance(found, list) and bool(found)


def _holds(found) -> bool:
    return found == []


def _unrefuted(found) -> bool:
    return found is None or _holds(found)        # None: nothing declared, dropped by `soundness.check`


_REDUCE = type(PRIMITIVES["position_reduce"]).index_map


def _kept(op):
    """A position reduction's map claiming each input read at the output's own positions."""
    return replace(_REDUCE(PRIMITIVES["position_reduce"], op), inputs=(Map(),) * len(op.inputs))


def _any(site) -> bool:
    return True


def _says(text: str):
    """Fires where the check refutes, or declines (`soundness.Skipped`), saying ``text``."""
    def fired(found) -> bool:
        return text in (found.why if isinstance(found, soundness.Skipped) else
                        " ".join(found) if isinstance(found, list) else "")
    return fired


class _Channels(torch.nn.Module):
    """Two 1x1 convolutions on a channels-first map: a parameter's output with its features before its positions."""

    def __init__(self, width):
        super().__init__()
        self.conv, self.out = torch.nn.Conv2d(3, int(width), 1), torch.nn.Conv2d(int(width), 3, 1)

    def forward(self, x):
        return self.out(torch.relu(self.conv(x)))


@functools.cache
def _channels() -> list:
    traced = trace(_Channels, lambda m: (torch.randn(2, 3, 4, 4),), (8, 16), {"x": "BCHW"})
    model, xs = liveness.executed(traced.graph, traced.base_sizes, seq=4, buffers=traced.buffers,
                                  layouts=traced.executed_layouts)
    model.tape = []
    model(None, inputs=xs)
    return soundness.sites(model, model.tape)


def _corpus_sites() -> list:
    return [site for name in _entries() for site in _built(name)]


def _one_row(site):
    return replace(site, w=site.w[:1])          # a single-output-row head


def _ids(site):
    return replace(site, xs=tuple(x.long() for x in site.xs))


class Exit(NamedTuple):
    """Another exit of a fact's check: its fault at the first searched site of ``kind`` (edited) whose check, under the
    plantings, ``fired`` reads; its clean case the first corpus site of ``clean``'s kind its predicate holds of that the
    check does not refute, else the fact's."""
    kind: str
    planted: tuple = ()                 # (attribute, planted value) pairs of the kind's primitive
    fired: Callable = _refutes
    sites: Callable = lambda: _corpus_sites()
    edit: Callable | None = None
    clean: tuple | None = None          # (kind, site predicate)


EXITS = {
    "extents": (Exit("reshape", fired=_says("feature axis precedes")),
                Exit("reshape", fired=_says("without a batch axis"), sites=lambda: sites_of("cat batch, first part")),
                Exit("position_reduce", (("index_map", _plant(_kept)),), _says("keeps: input"))),
    "copy_axes": (Exit("zero", fired=lambda found: found is None),),        # a constant output: not probed
    "local_along": (Exit("bias", fired=_says("several axes")),),
    "applies_matrix": (Exit("linear", (("param_roles", _plant(("out",))),), _says("stored roles")),
                       Exit("grouped", fired=_says("one output row per member")),
                       Exit("linear", fired=_says("feature axis precedes"), sites=lambda: _channels()),
                       Exit("linear", (("param_roles", _plant(("in", "out"))),), _says("one output entry per position"),
                            edit=_one_row)),
    "bilinear_score": (Exit("act", (("bilinear_score", _plant(True)),), _says("inputs, floating")),),
    "exchangeable_inputs": (Exit("attend", (("exchangeable_inputs", _plant((0, 1))),), _says("does not execute")),),
    "scalar_function": (Exit("linear", (("scalar_function", _plant(())),), _says("does not broadcast")),),
    "kinked": (Exit("act", fired=_says("id input"), edit=_ids),
               Exit("concat", (("scalar_function", _plant(())),), _says("does not broadcast"))),
    "multiplicative_inputs": (Exit("add", (("multiplicative_inputs", _plant(((0, 1),))),       # a symmetric score's
                                           ("bilinear_score", _plant(True))), clean=("contract", _any)),),  # pairs
    "unit_l2_over": (Exit("norm", (("unit_l2_over", _plant(None)),), _says("undeclared")),
                     Exit("act", (("unit_l2_over", _plant((("x",), ()))),), _says("not output dims")),
                     Exit("linear", (("unit_l2_over", _plant(lambda op: (op.output.dims, ()))),),
                          _says("repeated dim"))),
    "contracts_pairs": (Exit("linear", (("contracts_pairs", _plant(True)),), _says("gains no pair axis")),),
    "index_map": (Exit("linear", fired=lambda found: found is None, sites=lambda: _channels()),  # no grid: declined
                  Exit("stream_map", fired=_says("through other ops"))),
}
# fact -> its clean case's (kind, site predicate) where `_pair`'s never reaches the fault's decision
CLEAN = {"extents": ("linear", _any), "unit_l2_over": ("norm", lambda site: of(site.op).unit_l2_over(site.op))}


@functools.cache
def _entries() -> dict:
    """Corpus name -> (graph builder, base sizes, base depths, positions), in `_corpus`'s order."""
    return {name: rest for name, *rest in _corpus()}


@functools.cache
def _built(name: str) -> list:
    """The executed sites of corpus graph ``name`` (float64, batch 2), as `tests.test_soundness.sites`."""
    make, base, depth, seq = _entries()[name]
    d = derive_for(at_measurement(make(), base, depth, batch=2, seq=seq), ADAM)
    torch.manual_seed(0)
    model = GraphModel(d.graph, d, parameterize(d, ADAM), Shape(base, AxisRatios(), depth)).double()
    model.tape = []
    drawn = _inputs(d.graph, model.shape, 2, seq)
    model(None, inputs={k: v.double() if v.is_floating_point() else v for k, v in drawn.items()})
    return soundness.sites(model, model.tape)


@functools.cache
def _kinds(name: str) -> frozenset[str]:
    """The op kinds corpus graph ``name`` builds (nothing derived)."""
    return frozenset(op.kind for op in _entries()[name][0]().ops)


def _call(check, site):
    with torch.no_grad():
        return check(site)


@functools.cache
def _pair(fact: str) -> tuple:
    """``fact``'s (fault site, clean site): the first corpus site of the planted kind its check refutes under the plant
    and holds of without it, as both; where the unplanted kind declares nothing at any refuted site (the check returns
    None before its statistic), the first refuted site and the first site the check holds of, one of that kind
    first."""
    kind, attribute, value = FAULTS[fact]
    check, fault = soundness.CHECKS[fact], None
    names = dict.fromkeys((*FIRST.get(fact, ()), *(name for name in _entries() if kind in _kinds(name))))
    for name in names:
        sites = [site for site in _built(name) if site.op.kind == kind]       # derived before the plant
        with mock.patch.object(type(PRIMITIVES[kind]), attribute, value):
            refuted = [site for site in sites if _refutes(_call(check, site))]
        for site in refuted:
            if _holds(_call(check, site)):
                return site, site
        fault = fault or next(iter(refuted), None)
    assert fault is not None, f"{fact} on {kind}: no corpus site refutes the plant"
    assert (unplanted := _call(check, fault)) is None, f"{fact} on {kind}: no twin, yet probed: {unplanted}"

    def held(same: bool):
        return (site for name in dict.fromkeys((*names, *_entries())) for site in _built(name)
                if (site.op.kind == kind) is same and _holds(_call(check, site)))
    clean = next(itertools.chain(held(True), held(False)), None)
    assert clean is not None, f"{fact}: the check holds of no corpus site"
    return fault, clean


def _planted(fact: str, check):
    kind, attribute, value = FAULTS[fact]
    site = _pair(fact)[0]
    with mock.patch.object(type(PRIMITIVES[kind]), attribute, value):
        return _call(check, site)


def _run(check, site, kind: str, planted=()):
    with contextlib.ExitStack() as stack:
        for attribute, value in planted:
            stack.enter_context(mock.patch.object(type(PRIMITIVES[kind]), attribute, value))
        return _call(check, site)


@functools.cache
def _held(fact: str, kind: str, where) -> object:
    """The first corpus site of ``kind`` that ``where`` holds of and ``fact``'s check does not refute."""
    check = soundness.CHECKS[fact]
    return next(site for site in _corpus_sites() if site.op.kind == kind and where(site) and
                _unrefuted(_call(check, site)))


def _clean(fact: str):
    return _held(fact, *CLEAN[fact]) if fact in CLEAN else _pair(fact)[1]


@functools.cache
def _exit(fact: str, index: int) -> tuple:
    """``fact``'s ``index``-th other exit's (fault site, clean site)."""
    case, check = EXITS[fact][index], soundness.CHECKS[fact]
    for site in case.sites():
        site = case.edit(site) if case.edit and site.op.kind == case.kind else site
        if site.op.kind == case.kind and case.fired(_run(check, site, case.kind, case.planted)):
            return site, _held(fact, *case.clean) if case.clean else _clean(fact)
    raise AssertionError(f"{fact}: no {case.kind} site takes exit {index}")


def _exits(fact: str, check) -> tuple:
    """``fact``'s probe, then one plant per other exit."""
    def plant(index):
        case = EXITS[fact][index]
        return Plant(lambda: _run(check, _exit(fact, index)[0], case.kind, case.planted),
                     lambda: _call(check, _exit(fact, index)[1]), fired=case.fired, silent=_unrefuted)
    main = Plant(lambda: _planted(fact, check), lambda: _call(check, _clean(fact)), fired=_refutes, silent=_unrefuted)
    return (main, *map(plant, range(len(EXITS.get(fact, ())))))


def _whole() -> Plant:
    """`soundness.check` of one fact refutes the planted elementwise softmax; of every fact at that site unplanted it
    returns the probed ones, none refuted."""
    def unrefuted(found: dict) -> bool:
        return any(isinstance(facts, list) for facts in found.values()) and not any(map(_refutes, found.values()))
    return Plant(lambda: _planted("elementwise", lambda site: soundness.check(site, ("elementwise",))),
                 lambda: soundness.check(_pair("elementwise")[0]),
                 fired=lambda found: _refutes(found.get("elementwise")), silent=unrefuted)


@functools.cache
def _unread(why: str | None) -> tuple:
    """The first (site, tensor, value) of a corpus (then grid program) site whose derived extent
    `soundness.unchecked_extent` cannot compare with execution for reason ``why`` (None: one it can compare)."""
    grid = [*sites_of("cat batch, first part"), *sites_of("image average pool, first part")]
    for site in [*_corpus_sites(), *grid]:
        for t, x in [(site.op.output, site.run()), *zip(site.op.inputs, site.xs)]:
            if soundness.unchecked_extent(site, t, x) == why:
                return site, t, x
    raise AssertionError(f"no tensor whose extent unchecked_extent reads as {why!r}")


def _unchecked(why: str | None):
    return soundness.unchecked_extent(*_unread(why))


def _keyed_mix(plant: bool):
    site = keyed_mix_site()
    if not plant:
        return soundness.check_index_map(site)
    with mock.patch.object(type(PRIMITIVES["mix"]), "index_map",
                           lambda self, op: IndexMap((Map(), Map(keys="all", passes=True)), None)):
        return soundness.check_index_map(site)


def _premised_key_support(plant: bool):
    site = plain_softmax_site(4, window=2)
    if not plant:
        return soundness.check_index_map(site)
    owner = type(PRIMITIVES["softmax"])
    run = owner.run

    def drop_supported_row(self, op, xs, w, ctx):
        # Row 0 has one visible key; it must not excuse a dropped read at row 1.
        y = run(self, op, xs, w, ctx)
        return torch.cat([y[:, :1], y[:, 1:2].detach(), y[:, 2:]], dim=1)

    with mock.patch.object(owner, "run", drop_supported_row):
        return soundness.check_index_map(site)


PLANTS = {f"tensor_engine.soundness:{check.__name__}": _exits(fact, check) for fact, check in soundness.CHECKS.items()}
PLANTS["tensor_engine.soundness:unchecked_extent"] = tuple(
    Plant(lambda why=why: _unchecked(why), lambda: _unchecked(None), fired=lambda found: found is not None,
          silent=lambda found: found is None)
    for why in ("not derived", "a feature axis or no batch axis leads", "no executed value at this shape"))
PLANTS["tensor_engine.soundness:check"] = _whole()
PLANTS["tensor_engine.soundness:check_index_map"] += (
    Plant(lambda: _keyed_mix(True), lambda: _keyed_mix(False), fired=_refutes, silent=_unrefuted),
    Plant(lambda: _premised_key_support(True), lambda: _premised_key_support(False), fired=_refutes,
          silent=_unrefuted),
)
