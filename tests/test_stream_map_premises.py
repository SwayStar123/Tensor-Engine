"""What a stream's map is read as (`roles.maps_stream`) and what its rules then state: change transport on the
parameters behind it, the forward range of a rectifier whoever trains, and the non-lazy budget of the map's ops."""
from dataclasses import replace

import numpy as np
import pytest

from tensor_engine import ADAM, Mono, derive_for
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.primitives.stream_map import RANGE, TRANSPORT
from tensor_engine.roles import IDENTITY, NORMALISER, RECTIFIER, maps_stream, stream_maps
from tests.test_stream_map import ADMITTED, REFUSED, TRAINED, stack

KINDS = {
    "a norm at a uniform gain, then a bias": NORMALISER,
    "a norm at a fixed gain of 2": NORMALISER,
    "the identity after a norm": NORMALISER,
    "a rectifier": RECTIFIER,
    "the stream itself": IDENTITY,
    "a bias at zero": IDENTITY,
}
MAPS = {**ADMITTED, "a bias at zero": lambda g, h, d: g.bias(h, "b")}


def test_every_admitted_map_has_a_kind():
    assert KINDS.keys() == MAPS.keys()


@pytest.mark.parametrize("why", sorted(REFUSED))
def test_a_refused_map_is_no_kind(why):
    g, h, other = stack(REFUSED[why])
    assert maps_stream(g, other, h) is None


def derived(what, freeze):
    g, h, mapped = stack(MAPS[what])
    assert maps_stream(g, mapped, h) == KINDS[what]
    g.loss(g.linear(g.stream_map(h, mapped, "map"), g.dim("out"), "W_out"))
    if freeze:      # (a frozen zero bias is refused: it stays)
        g.freeze(*(name for name, p in g.params.items() if name != "W_out" and not p.zero_init))
    return g, derive_for(g, ADAM)


@pytest.mark.parametrize("what", sorted(KINDS))
@pytest.mark.parametrize("freeze", [False, True])
def test_a_maps_premises_are_stated_where_they_apply(what, freeze):
    """Change transport on every trainable parameter whose change passes through the map and on no other: the stream
    itself is no map, a bias at zero is one (its trained values cost transport like any map's). The forward range of a
    rectifier whoever trains."""
    g, d = derived(what, freeze)
    behind = {name for name, p in g.params.items() if p.trainable} - {"W_out"}
    carrying = {name for name, stated in d.param_stated.items() if TRANSPORT in stated}
    assert carrying == (set() if what == "the stream itself" else behind)
    assert (TRANSPORT in d.stated) == bool(carrying)
    assert (RANGE in d.stated) == (KINDS[what] == RECTIFIER)


def test_a_rectifiers_range_is_stated_with_nothing_trainable_behind_it():
    g, d = derived("a rectifier", freeze=True)
    assert RANGE in d.stated and TRANSPORT not in d.stated


@pytest.mark.parametrize("fn", sorted(ACTIVATIONS))
def test_an_activations_declared_retraction_is_its_functions(fn):
    """`Activation.retraction` against the function: idempotent on a grid, with a derivative bound of at most 1."""
    activation = ACTIVATIONS[fn]
    x = np.linspace(-6.0, 6.0, 4001)
    with np.errstate(invalid="ignore"):
        y = activation.numpy(x)
        idempotent = bool(np.array_equal(activation.numpy(y), y, equal_nan=True)) and not np.isnan(y).any()
    assert activation.retraction == (idempotent and activation.lipschitz is not None and activation.lipschitz <= 1)


def test_a_maps_own_change_is_non_lazy_within_its_streams_depth():
    """`solve._own_budget`: one block's own change of a map's op may sit a depth factor below it, no further and on
    no other axis."""
    graph = TRAINED()
    d = derive_for(graph, ADAM)
    maps = {op.output.name: depth for op in graph.ops if (depth := stream_maps(graph).get(id(op))) is not None}
    assert maps == {name: Mono.of(depth=1) for name in ("ln1", "b1", "ln2", "b2")}
    assert d.lazy() == {}
    for name, depth in maps.items():
        assert d.own[name] + depth == d.forward[name]                   # at the budget
        for less in (Mono.of(depth=-1), Mono.of(width=-1)):
            assert name in replace(d, own={**d.own, name: d.own[name] + less}).lazy()
    (non_lazy,) = [s for s in d.stated if s.name == "non-lazy tensors"]
    assert all(name in non_lazy.statement for name in ("W_a1", "ln1", "ln2"))
