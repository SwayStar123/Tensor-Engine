"""What a stream's map is read as (`roles.maps_stream`) and what its rules then state: change transport on the
parameters whose writes reach it, and the non-lazy budget of the map's ops."""
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from tensor_engine import ADAM, Mono, derive_for
from tensor_engine.graph import DENSE, Graph
from tensor_engine.primitives.stream_map import TRANSPORT
from tensor_engine.roles import IDENTITY, NORMALISER, maps_stream, stream_maps
from tests.test_stream_map import ADMITTED, REFUSED, TRAINED, stack

KINDS = {
    "a norm at a uniform gain, then a bias": NORMALISER,
    "a norm at a fixed gain of 2": NORMALISER,
    "the identity after a norm": NORMALISER,
    "a traced constant gain of 1/2": NORMALISER,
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
    """Change transport on every parameter whose change would pass through the map and on no other: the stream
    itself is no map, a bias at zero is one (its trained values cost transport like any map's)."""
    g, d = derived(what, freeze)
    carrying = {name for name, stated in d.param_stated.items() if TRANSPORT in stated}
    assert carrying == (set() if what == "the stream itself" else set(g.params) - {"W_out"})
    assert (TRANSPORT in d.stated) == bool(carrying)


def test_a_write_after_the_last_map_carries_transport():
    """It reaches the map through the next block (`StreamMap.premise_reach`)."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W_e"), "stream", depth=Mono.of(depth=1))
    h = g.stream_map(h, g.norm(h, "ln", kind="layer"), "map")
    h = g.residual(h, g.linear(g.act(h, "relu", name="a"), d, "W"), "res", scale=Mono())
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    stated = derive_for(g, ADAM).param_stated
    assert {name for name in g.params if TRANSPORT in stated.get(name, ())} == {"W_e", "ln", "W"}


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


def layer(y, g, eps):
    return g * F.layer_norm(y, y.shape, eps=eps)


def rms(y, g, eps):
    return g * F.rms_norm(y, y.shape, eps=eps)


def clamped(y, g, eps):
    return g * F.normalize(y, dim=0, eps=eps)


def radius_ratio(norm, y, g, eps):
    """`TRANSPORT`'s |N(y)| / |P y| (P: a LayerNorm's centring)."""
    centred = y - y.mean() if norm is layer else y
    return float(norm(y, g, eps).norm() / centred.norm())


def spectral(f, y):
    return float(torch.linalg.matrix_norm(torch.autograd.functional.jacobian(f, y), 2))


@pytest.mark.parametrize("norm, eps, scale", [(layer, 0.1, 0.3), (rms, 0.1, 0.3), (clamped, 0.5, 1.0),
                                              (clamped, 4.0, 0.2)])     # last: inside the clamp
def test_a_normalisers_jacobian_norm_is_its_radius_ratio(norm, eps, scale):
    torch.manual_seed(0)
    for _ in range(5):
        y = scale * torch.randn(16, dtype=torch.float64)
        assert spectral(lambda v: norm(v, 1.7, eps), y) == pytest.approx(radius_ratio(norm, y, 1.7, eps), rel=1e-9)


def test_off_the_invariant_sphere_one_block_expands():
    """g = 1, eps = 1/16, centred mean square 1/4: 4 / sqrt 5, so no pointwise 1 + O(c) bound."""
    y = torch.tensor([0.5, -0.5, 0.5, -0.5], dtype=torch.float64)
    assert spectral(lambda v: layer(v, 1.0, 1 / 16), y) == pytest.approx(4 / 5 ** 0.5, rel=1e-12)


def test_with_no_writes_the_product_over_the_blocks_telescopes():
    """LayerNorms and RMS norms alternating, from a start far inside the sphere: the product's norm is the last radius
    over the first, at every depth, not (4 / sqrt 5)^L."""
    g, eps = 1.3, 0.05
    torch.manual_seed(1)
    x0 = torch.randn(16, dtype=torch.float64)
    x0 = (x0 - x0.mean()) * (eps / (x0 - x0.mean()).pow(2).mean()).sqrt()     # centred mean square eps

    def blocks(x, depth):
        for k in range(depth):
            x = (layer if k % 2 else rms)(x, g, eps)
        return x
    for depth in (4, 16, 64):
        ratio = float(blocks(x0, depth).norm() / x0.norm())
        assert spectral(lambda v: blocks(v, depth), x0) == pytest.approx(ratio, rel=1e-9)
        assert ratio < g / eps ** 0.5
