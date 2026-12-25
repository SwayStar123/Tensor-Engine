"""Planted faults of the concrete soundness oracle: each probe refutes a wrong declaration at a corpus site and holds
at that site (or, where the kind declares nothing there, at one that does) without it."""
from __future__ import annotations

import functools
import itertools
from unittest import mock

import torch

from tensor_engine import parameterize, soundness
from tensor_engine.calculus import ADAM
from tensor_engine.index_maps import IndexMap, Map
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.base import KEPT, NONPOSITIVE, POSITIVE, rescaled
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tensor_engine.validate import _inputs, at_measurement, derive_for
from tests.plants import Plant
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


def _refutes(found) -> bool:
    return isinstance(found, list) and bool(found)


def _holds(found) -> bool:
    return found == []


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


def _probe(fact: str, check) -> Plant:
    return Plant(lambda: _planted(fact, check), lambda: _call(check, _pair(fact)[1]), fired=_refutes, silent=_holds)


def _whole() -> Plant:
    """`soundness.check` of one fact refutes the planted elementwise softmax; of every fact at that site unplanted it
    returns the probed ones, none refuted."""
    def unrefuted(found: dict) -> bool:
        return any(isinstance(facts, list) for facts in found.values()) and not any(map(_refutes, found.values()))
    return Plant(lambda: _planted("elementwise", lambda site: soundness.check(site, ("elementwise",))),
                 lambda: soundness.check(_pair("elementwise")[0]),
                 fired=lambda found: _refutes(found.get("elementwise")), silent=unrefuted)


def _unchecked(comparable: bool):
    """`soundness.unchecked_extent` of the first corpus output whose derived extent it can (or cannot) compare with
    execution: None, or why not (an underived extent's)."""
    for name in _entries():
        for site in _built(name):
            found = soundness.unchecked_extent(site, site.op.output, site.run())
            if (found is None) == comparable:
                return found
    raise AssertionError(f"no corpus output {'with' if comparable else 'without'} a comparable extent")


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


PLANTS = {f"tensor_engine.soundness:{check.__name__}": _probe(fact, check) for fact, check in soundness.CHECKS.items()}
PLANTS["tensor_engine.soundness:unchecked_extent"] = Plant(lambda: _unchecked(False), lambda: _unchecked(True),
                                                           fired=lambda why: why is not None,
                                                           silent=lambda why: why is None)
PLANTS["tensor_engine.soundness:check"] = _whole()
PLANTS["tensor_engine.soundness:check_index_map"] = (
    PLANTS["tensor_engine.soundness:check_index_map"],
    Plant(lambda: _keyed_mix(True), lambda: _keyed_mix(False), fired=_refutes,
          silent=lambda found: found == []),
    Plant(lambda: _premised_key_support(True), lambda: _premised_key_support(False), fired=_refutes,
          silent=lambda found: found == []),
)
