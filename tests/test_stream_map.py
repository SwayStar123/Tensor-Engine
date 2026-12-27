"""stream_map through the graph API: which maps continue a stream, and its rules executed over depth.

`tests/test_frontend_postnorm.py` traces one; `tests/test_stream_map_premises.py` holds its stated premises and
`tests/test_stream_map_decay.py` its decay.
"""
from fractions import Fraction
from functools import partial

import pytest

from tensor_engine import ADAM, Mono, derive_for
from tensor_engine.bound_types import quantity_types
from tensor_engine.errors import DerivationError
from tensor_engine.graph import DENSE, Count, Graph, Reduction
from tensor_engine.linting import lint
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.primitives.stream_map import conformance_graph
from tensor_engine.roles import IDENTITY, NORMALISER
from tensor_engine.validate import SMALL_SIZES, at_measurement, conformance, expected_quantities, fired, measured, off
from tests.test_conformance import _shifted

DEPTH = dict(PRIMITIVES["stream_map"].conformance_case().kwargs)
TRAINED = partial(conformance_graph, weights=True)


def stack(value):
    """A one-branch residual stack with the stream after its add and ``value(g, stream, dim)``."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W_e"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.act(h, "relu", name="a"), d, "W"), "res", scale=Mono())
    return g, h, value(g, h, d)


REFUSED = {
    "not computed from the stream": lambda g, h, d: g.linear(g.input("y", g.dim("in2"), encoding=DENSE), d, "V"),
    "a new coordinate space": lambda g, h, d: g.linear(h, d, "V"),
    "a mask drawn in every block": lambda g, h, d: g.norm(g.dropout(h, 0.1, "drop"), "ln"),
    # a second input, multiplied or added in at every block: a mask on ones, a conditioning vector
    "a masked second input": lambda g, h, d: g.mul(h, g.dropout(g.offset(g.scale(
        h, Mono(), "zeros", base_factor=0.0), "ones", value=1.0), 0.1, "mask"), "masked"),
    "an added second input": lambda g, h, d: g.add(
        g.norm(h, "ln"), g.linear(g.input("y", g.dim("in2"), encoding=DENSE), d, "V"), "shifted"),
    "a fixed factor (2 h compounds as 2^L)": lambda g, h, d: g.scale(h, Mono(), "doubled", base_factor=2.0),
    "a factor falling with depth": lambda g, h, d: g.scale(h, Mono.of(depth=Fraction(-1, 2)), "shrunk"),
    "an activation": lambda g, h, d: g.act(h, "tanh", name="squashed"),
    "a rectifier (it pins no scale)": lambda g, h, d: g.act(h, "relu", name="rectified"),
    "a bias not at zero": lambda g, h, d: g.bias(h, "shift", zero_init=False),
    "a cut gradient": lambda g, h, d: g.stop_gradient(g.norm(h, "ln"), "cut"),
    "a zero gain": lambda g, h, d: g.norm(h, "ln", gain=False, constant_gain=0.0),
    "a negative gain (it flips the stream in every block)": lambda g, h, d: g.norm(
        h, "ln", gain=False, constant_gain=-1.0),
    # relu after a LayerNorm fixes (1, 1, 0, 0), whose centred RMS is 1/2, and doubles (1, -1, 0, 0) there
    "a rectifier after a normaliser": lambda g, h, d: g.act(g.norm(h, "ln", kind="layer"), "relu", name="rectified"),
    "a normaliser after a rectifier": lambda g, h, d: g.norm(g.act(h, "relu", name="rectified"), "ln", kind="layer"),
    "two normalisers": lambda g, h, d: g.norm(g.norm(h, "ln", kind="layer"), "ln2"),
    "a statistic pooled over the batch": lambda g, h, d: g.norm(
        h, "bn", gain=False, over=Reduction.of(g, (Count(Mono.of(batch=1), "batch"), d), "bn", ((0, 2), 3))),
    "a statistic per feature group": lambda g, h, d: g.norm(h, "gn", gain=False, over=Reduction((d,), groups=2)),
    # no invariant sphere: the stream's radius falls to zero
    "a gain below its eps floor (g^2 <= eps)": lambda g, h, d: g.norm(
        h, "ln", gain=False, constant_gain=0.5, eps=0.25),
    "a clamped norm at its floor (g <= eps)": lambda g, h, d: g.norm(
        h, "ln", gain=False, kind="l2", clamp=True, constant_gain=0.5, eps=0.5),
    "a gain drawn per entry": lambda g, h, d: traced(g, "ln", "normal", g.norm, h, "ln"),
    # above the recorded eps, below a half-precision machine eps it may execute with
    "a gain below a dtype's machine eps (default eps)": lambda g, h, d: g.norm(
        h, "ln", gain=False, default_eps=True, constant_gain=0.05),
    "a traced negative gain": lambda g, h, d: traced(g, "ln", ("const", -1.0), g.norm, h, "ln"),
}


def traced(g, name, law, build, *args, **kwargs):
    """``build`` with the parameter ``name`` initialised as a traced module's (`init_law.base_law`)."""
    kind, value = law if isinstance(law, tuple) else (law, None)
    g.init_laws[name] = kind
    if value is not None:
        g.init_constants[name] = value
    return build(*args, **kwargs)


@pytest.mark.parametrize("why", sorted(REFUSED))
def test_a_map_outside_the_transport_bound_is_refused(why):
    g, h, other = stack(REFUSED[why])
    with pytest.raises(ValueError, match="map: .* is not the stream res mapped in its own coordinates"):
        g.stream_map(h, other, "map")


ADMITTED = {
    "a norm at a uniform gain, then a bias": lambda g, h, d: g.bias(g.norm(h, "ln", kind="layer"), "b"),
    "a norm at a fixed gain of 2": lambda g, h, d: g.norm(h, "ln", gain=False, constant_gain=2.0),
    "the identity after a norm": lambda g, h, d: g.act(g.norm(h, "ln"), "identity", name="same"),
    "a traced constant gain of 1/2": lambda g, h, d: traced(g, "ln", ("const", 0.5), g.norm, h, "ln"),
    "the stream itself": lambda g, h, d: h,
}


@pytest.fixture(scope="module")
def plain_branch():
    plain, _, _ = stack(lambda g, h, d: g.loss(g.linear(h, g.dim("out"), "W_out")))
    branch = derive_for(plain, ADAM).params["W"]
    return branch.sigma, branch.mu


@pytest.mark.parametrize("what", sorted(ADMITTED))
def test_one_normaliser_maps_a_stream(what, plain_branch):
    """Built and derived: the branch's rules are the unmapped stack's."""
    g, h, mapped = stack(ADMITTED[what])
    g.loss(g.linear(g.stream_map(h, mapped, "map"), g.dim("out"), "W_out"))
    d = derive_for(g, ADAM)
    assert d.issues == []
    assert (d.params["W"].sigma, d.params["W"].mu) == plain_branch


def _depth_derivation(graph):
    """`measure` derives at its declared counts. Clean and planted runs differ only after parameterization."""
    measured_graph = at_measurement(graph, DEPTH["base"], DEPTH["base_depth"], batch=DEPTH["batch"], seq=DEPTH["seq"])
    return derive_for(measured_graph, ADAM, init_independent_of=("depth",))


@pytest.fixture(scope="module")
def trained_depth():
    graph = TRAINED()
    return partial(conformance, graph, ADAM, "depth", **DEPTH, derivation=_depth_derivation(graph))


def test_executed_depth_slopes_are_the_derived_ones(trained_depth):
    """`GraphModel` over 2-16 blocks with every parameter stepping: both branches and the stream after each map."""
    graph = TRAINED()
    depth_checks = trained_depth()
    assert measured(depth_checks) == expected_quantities(graph, first_step=True)
    assert {("delta", f"map{k}") for k in (1, 2)} <= {(c.quantity, c.name) for c in depth_checks if c.bound}
    assert off(depth_checks, SMALL_SIZES) == []


def test_a_branch_written_without_its_depth_factor_fires(trained_depth):
    checks = trained_depth(edit_rules=_shifted({("W_b2", "init_std"): Fraction(1)}, "depth"))
    assert [f for f in fired(checks, SMALL_SIZES) if f.startswith("forward W_b2 ")]


@pytest.mark.parametrize("gain", [True, False])
def test_in_stream_parameters_alone_move_the_stream_at_the_derived_rate(gain):
    """Stepping only the in-stream gains (biases), nothing else, the change of everything downstream is flat in depth
    at their derived lr, and leaves it at an lr a depth factor off on each side its row is closed on (an lr too small
    is on an upper bound's open side)."""
    graph = conformance_graph(gain=gain, bias=not gain)
    stepped = [name for name in graph.params if graph.params[name].trainable]
    assert stepped == (["ln1", "ln2"] if gain else ["b1", "b2"])        # nothing upstream of the maps steps
    run = partial(conformance, graph, ADAM, "depth", **DEPTH, derivation=_depth_derivation(graph))
    checks = run()
    assert measured(checks) == expected_quantities(graph, first_step=True)
    assert off(checks, SMALL_SIZES) == []
    # the changes' bounds are the derivation's one-sided types (`bound_types.quantity_types`)
    typed = {name for quantity, name in quantity_types(derive_for(graph, ADAM), ("delta",))}
    changes = [c for c in checks if c.quantity == "delta"]
    assert {c.name for c in changes if c.bound} == typed & {c.name for c in changes}
    (out,) = [c for c in changes if c.name == "W_out"]
    for shift in (Fraction(1), Fraction(-1)):       # a branch-internal parameter's lr; one a depth factor too small
        mutant = run(edit_rules=_shifted({(name, "lr"): shift for name in stepped}, "depth"))
        closed = shift > 0 or out.bound is None or out.floor is not None
        assert bool([f for f in fired(mutant, SMALL_SIZES) if f.startswith("delta   W_out ")]) == closed, shift


def test_the_maps_own_changes_summed_over_depth_are_the_streams_change():
    """`Primitive.depth_share`, which lint reads for every stream update."""
    graph = TRAINED()
    d = derive_for(graph, ADAM)
    maps = [op for op in graph.ops if op.kind == "stream_map"]
    assert [op.output.name for op in maps] == ["map1", "map2"]
    for op in maps:
        share = of(op).depth_share(op, d)
        assert share.init is None
        assert share.change == share.each_change + op.attrs["depth"]        # one block's, summed aligned
        assert share.change.le(d.delta[op.output.name])                     # within the stream's change
    assert not [f for f in lint(graph, ADAM) if f.kind in ("fading", "unchecked")]


def test_a_map_without_parameters_has_no_share_to_lint():
    g, h, mapped = stack(lambda g, h, d: g.norm(h, "mapped", gain=False))
    g.loss(g.linear(g.stream_map(h, mapped, "map"), g.dim("out"), "W_out"))
    assert not [f for f in lint(g, ADAM) if "'map'" in str(f) and f.kind in ("fading", "unchecked")]


def copied_stack(contracted: bool):
    """A stream (e, d) built from an input copied along d (`roles.copied_axes`): a linear map contracting the copies
    and writing a new d, or the copies themselves."""
    g = Graph()
    e, d = g.dim("e", width=1), g.dim("d", width=1)
    copies = g.expand(g.input("u", e, encoding=DENSE), (e, d), "copies", new=(1,))
    h = g.stream(g.linear(copies, d, "W_c", over=(d,)) if contracted else copies, "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.act(h, "relu", name="a"), d, "W", over=(d,)), "res", scale=Mono())
    return g, h, g.norm(h, "ln", over=(e, d))


def test_a_copy_contracted_upstream_is_no_copy_of_the_stream():
    g, h, mapped = copied_stack(contracted=True)
    g.stream_map(h, mapped, "map")


def test_a_stream_of_copies_is_refused():
    g, h, mapped = copied_stack(contracted=False)
    with pytest.raises(ValueError, match="is not the stream res mapped"):
        g.stream_map(h, mapped, "map")


def mapped_twice(second, cyclic: bool = False):
    """Two maps of one stream: ``second(g, h)`` right after a normaliser's map, or (``cyclic``) a normaliser's map
    first in the block and ``second`` last, which the next block's first meets."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W_e"), "stream", depth=Mono.of(depth=1))
    write = lambda h: g.residual(h, g.linear(g.act(h, "relu", name="a"), d, "W"), "res", scale=Mono())
    if not cyclic:
        h = write(h)
    h = g.stream_map(h, g.norm(h, "ln0", kind="layer"), "map0")
    if cyclic:
        h = write(h)
    h = g.stream_map(h, second(g, h), "map1")
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    return g


@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("frozen", [False, True])
def test_two_normalisers_meeting_across_calls_are_refused(cyclic, frozen):
    """Whether or not a trainable parameter sits behind them (`roles.map_refusal`)."""
    graph = mapped_twice(lambda g, h: g.norm(h, "ln1"), cyclic)
    if frozen:
        graph.freeze(*(name for name in graph.params if name != "W_out"))
    with pytest.raises(DerivationError, match="map0: it meets the map map1 with no residual update between"):
        derive_for(graph, ADAM)


def test_a_rectifier_split_from_its_normaliser_is_refused():
    """Review 3's split composition: a LayerNorm map, then a relu map of what it left."""
    with pytest.raises(ValueError, match="map1: .* is not the stream map0 mapped"):
        mapped_twice(lambda g, h: g.act(h, "relu", name="rectified"))


def test_a_bias_split_from_its_normaliser_is_refused():
    """One map between residual updates: the bias belongs in the normaliser's map."""
    graph = mapped_twice(lambda g, h: g.bias(h, "b"))
    assert [op.attrs["map"] for op in graph.ops if op.kind == "stream_map"] == [NORMALISER, IDENTITY]
    with pytest.raises(DerivationError, match="map0: it meets the map map1"):
        derive_for(graph, ADAM)


def test_a_block_of_one_map_and_no_residual_is_refused():
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W_e"), "stream", depth=Mono.of(depth=1))
    g.loss(g.linear(g.stream_map(h, g.norm(h, "ln", kind="layer"), "map"), g.dim("out"), "W_out"))
    with pytest.raises(DerivationError, match="map: its stream's block has no residual update"):
        derive_for(g, ADAM)


def test_a_norm_over_one_of_two_equal_axes_is_refused():
    """A (d, d) stream normalised over its last axis only: each row has its own radius."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding=DENSE), (d, d), "W_e"), "stream", depth=Mono.of(depth=1))
    with pytest.raises(ValueError, match="is not the stream stream mapped"):
        g.stream_map(h, g.norm(h, "ln", over=(d,)), "map")


def test_a_gain_map_differing_across_entries_is_refused():
    """A retained map w + offset whose entries differ at init (`roles.init_gain` checks every entry exactly)."""
    import torch
    from tensor_engine.frontend import ParameterMap
    g, h, mapped = stack(lambda g, h, d: g.norm(h, "ln", kind="layer"))
    offset = torch.tensor([0.0, 0.0, 1e-9, 1e-9], dtype=torch.float64)
    mapped.producer.attrs["parameter_map"] = ParameterMap(1.0, 1.0, lambda w: w + offset, (4,))
    with pytest.raises(ValueError, match="is not the stream res mapped"):
        g.stream_map(h, mapped, "map")


def test_a_normalisers_gain_zeroed_by_the_derivations_init_is_refused():
    g, h, mapped = stack(lambda g, h, d: g.norm(h, "ln", kind="layer"))
    g.loss(g.linear(g.stream_map(h, mapped, "map"), g.dim("out"), "W_out"))
    with pytest.raises(DerivationError, match="map: the derivation's init sets its normaliser's gain ln to zero"):
        derive_for(g, ADAM, init={"ln": "zero"})
