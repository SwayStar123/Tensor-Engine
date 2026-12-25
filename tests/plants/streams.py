"""Plants of stream maps (`stream_map`, `roles`), loss objectives and the population gradient."""
from __future__ import annotations

from tensor_engine import ADAM, Mono
from tensor_engine.assumptions import DataLaw
from tensor_engine.errors import FirstStepRefused
from tensor_engine.graph import DENSE, Graph
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.primitives.stream_map import StreamMap
from tensor_engine.roles import map_refusal, maps_stream, unmapped_composition
from tests.plants import Plant, guards
from tests.step_constants_cases import _head, predict
from tests.test_stream_map import REFUSED, copied_stack, mapped_twice, stack


def _one_norm(g, h, d):
    return g.norm(h, "ln", kind="layer")


def _two_norms(g, h, d):
    return g.norm(g.norm(h, "ln", kind="layer"), "ln2")


def _maps(value):
    g, h, mapped = stack(value)
    return maps_stream(g, mapped, h)


def _copies(contracted: bool):
    g, h, mapped = copied_stack(contracted)
    return maps_stream(g, mapped, h)


def _stream_map(value):
    g, h, mapped = stack(value)
    return StreamMap.stream_map(g, h, mapped, "map")


def _mapped_once():
    """One residual update, then a LayerNorm's map: the map meets residual updates both ways round the block."""
    g, h, mapped = stack(_one_norm)
    g.loss(g.linear(g.stream_map(h, mapped, "map"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _map_alone():
    """A stream whose block is one map and no residual update."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W_e"), "stream", depth=Mono.of(depth=1))
    g.loss(g.linear(g.stream_map(h, g.norm(h, "ln", kind="layer"), "map"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _op(graph, name="map"):
    return graph.tensors[name].producer


def _refusal(graph, name="map", zero=frozenset()):
    return map_refusal(graph, _op(graph, name), zero)


def _composition(graph, name="map"):
    return unmapped_composition(graph, _op(graph, name))


def _lossed(fault=None):
    """A linear readout declared a cross-entropy loss; ``fault``: an objective given as a name, a boundary declared
    twice, a dimless boundary under a feature mean."""
    g = Graph()
    x = g.input("x", g.dim("in"), encoding=DENSE)
    if fault == "dimless":
        return g.loss(g.input("s", (), encoding=DENSE), MSE)
    y = g.linear(x, g.dim("out"), "W_out")
    if fault == "named":
        return g.loss(y, "cross_entropy")
    if fault == "twice":
        g.loss(y, CROSS_ENTROPY)
    return g.loss(y, CROSS_ENTROPY)


def _lerp_step(objective=CROSS_ENTROPY, heads=1):
    """First-step constants of a lerp between a normalised embedding and its map, read out under ``objective`` by
    ``heads`` loss inputs."""
    g = Graph()
    vocab, d, h = _head(g)
    lerped = g.lerp(h, g.linear(h, d, "W_b"), "lp", "w_lerp", dims=(d,))
    for k in range(heads):
        g.loss(g.linear(lerped, vocab, f"out{k}"), objective)
    return predict(g, ADAM, {"vocab": 64, "d": 64}, {"width": 1.0}, 2, 4,
                   data=DataLaw(gaussian_target_rms=1.0) if objective is MSE else None)


PLANTS = {
    "tensor_engine.roles:maps_stream": (
        *(Plant(lambda f=fault: _maps(f), lambda: _maps(_one_norm), fired=lambda v: v is None,
                silent=lambda v: v == "normaliser")
          for fault in (_two_norms, lambda g, h, d: g.act(h, "relu", name="rectified"),
                        REFUSED["an added second input"])),
        Plant(lambda: _copies(False), lambda: _copies(True), fired=lambda v: v is None,
              silent=lambda v: v == "normaliser")),
    "tensor_engine.primitives.stream_map:StreamMap.stream_map": guards(_stream_map, (_one_norm,), [(_two_norms,)]),
    "tensor_engine.roles:map_refusal": Plant(
        lambda: _refusal(_mapped_once(), zero=frozenset({"ln"})), lambda: _refusal(_mapped_once()),
        fired=lambda why: why == "the derivation's init sets its normaliser's gain ln to zero",
        silent=lambda why: why is None),
    "tensor_engine.roles:unmapped_composition": (
        Plant(lambda: _composition(_map_alone()), lambda: _composition(_mapped_once())),
        Plant(lambda: _composition(mapped_twice(lambda g, h: g.norm(h, "ln1"), cyclic=True), "map0"),
              lambda: _composition(_mapped_once()))),
    "tensor_engine.graph:Graph.loss": guards(_lossed, (), [("named",), ("twice",), ("dimless",)]),
    "tensor_engine.step_constants:population_gradient": guards(_lerp_step, (), [(MSE,), (CROSS_ENTROPY, 2)],
                                                               FirstStepRefused),
}
