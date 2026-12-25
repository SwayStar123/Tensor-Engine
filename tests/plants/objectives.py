"""Plants of the declared objectives (`tensor_engine.objectives`) and their readers: the law, reductions and targets a
coefficient reads, refused where undeclared."""
from __future__ import annotations

from tensor_engine import ADAM, derive_for
from tensor_engine.assumptions import DataLaw
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY, MSE, Objective, _count, at_shape, batch_scale, law, seed_attained
from tensor_engine.sde import sums_batch
from tensor_engine.solve import _at_other_scale, reading_attained, unattained_readings
from tests.plants import Plant, guards
from tests.test_compression import T, _selector_boundary_graph


def _head(objective: Objective, second: Objective | None = None) -> Graph:
    """x -> W_in -> W_out to fixed classes, the loss under ``objective`` (and a second head under ``second``)."""
    g = Graph()
    d, classes = g.dim("d", width=1), g.dim("classes")
    h = g.linear(g.input("x", d, encoding="dense"), d, "W_in")
    g.loss(g.linear(h, classes, "W_out"), objective)
    if second is not None:
        g.loss(g.linear(h, classes, "W_aux"), second)
    return g


def _gated(objective: Objective):
    """x -> readout R -> a gate alpha over fixed outputs, the loss under ``objective``: under a regression at target 0
    the seed vanishes with the init output (P452 T5 Ex Z), under cross-entropy it is attained."""
    g = Graph()
    d, out = g.dim("d", width=1), g.dim("out")
    g.loss(g.gain(g.linear(g.input("x", d, "dense"), out, "R"), "alpha", (out,)), objective)
    return derive_for(g, ADAM)


def _attained(d, name):
    return reading_attained(name, unattained_readings(d, _at_other_scale(d)))


def _classes(count: int | None):
    """`seed_attained` of a cross-entropy over ``count`` classes (None: a boundary without dims)."""
    g = Graph()
    out = g.dim("out", base_size=1)
    y = g.linear(g.input("x", g.dim("in")), out, "W")
    t = g.feature_reduce(y, out, (), "s", "sum", (-1,), False) if count is None \
        else g.linear(y, g.dim("c", base_size=count), "U")
    g.loss(t, CROSS_ENTROPY)
    return seed_attained(g, t)


def _keys(window: int | None):
    """`seed_attained` of a pairwise cross-entropy over the keys a ``window`` shows (None: all, growing with the
    sequence)."""
    g, _ = _selector_boundary_graph(seq=T, window=window)
    (t,) = [t for t in g.loss_inputs if t not in g.return_inputs]
    return seed_attained(g, t)


def _read(reader, objective: Objective, *args):
    g = _head(objective)
    return reader(g, g.loss_inputs[0], *args)


def _shifted(both: bool):
    """Pairwise scores under a key bias their cross-entropy ignores (dropped from the derived graph); ``both``: the
    scores a loss boundary too, which the dropped bias would make two."""
    g = Graph()
    copies, features, channel = g.dim("copies", width=1), g.dim("features"), g.dim("channel")
    vectors = g.input("vectors", (copies, features, channel), encoding="dense")
    scores = g.contract(vectors, vectors, over=channel, name="scores")
    g.loss(g.bias(scores, "score_shift", dims=(features,), param_name="shift"), CROSS_ENTROPY)
    if both:
        g.loss(scores, CROSS_ENTROPY)
    return derive_for(g, ADAM)


UNDECLARED = Objective()
VALUE = Objective("value", "mean", "mean", "mean")
WIDE = Mono.of(width=1)

PLANTS = {
    "tensor_engine.objectives:seed_attained": (
        # mse's seed vanishes as the output nears its target; a traced value's is one
        Plant(lambda: _read(seed_attained, MSE), lambda: _read(seed_attained, VALUE)),
        # p - onehot over one class is identically zero; a boundary without dims is one class
        *(Plant(lambda count=count: _classes(count), lambda: _classes(2)) for count in (1, None)),
        # a key-reading cross-entropy's classes are its visible keys: one key, or a count growing with the sequence
        *(Plant(lambda window=window: _keys(window), lambda: _keys(2)) for window in (1, None))),
    "tensor_engine.solve:reading_attained": Plant(lambda: _attained(_gated(MSE), "alpha"),
                                                  lambda: _attained(_gated(CROSS_ENTROPY), "alpha")),
    "tensor_engine.objectives:Objective.__post_init__": guards(
        Objective, ("mse", "mean", "mean", "mean"), [("planted",), (None, "planted")]),
    "tensor_engine.objectives:law": guards(lambda o: _read(law, o), (CROSS_ENTROPY,), [(UNDECLARED,)]),
    "tensor_engine.objectives:_count": tuple(
        plant for clean, fault in ((("mean", None), ("sum", None)), (("sum", WIDE), (None, WIDE)))
        for plant in guards(lambda reduction, count: _count(reduction, count, _head(UNDECLARED).loss_inputs[0],
                                                            "feature entries"), clean, [fault])),
    "tensor_engine.objectives:at_shape": guards(lambda o: _read(at_shape, o, 4, 8, 2), (CROSS_ENTROPY,),
                                                [(Objective("cross_entropy", "sum", "mean"),)]),
    "tensor_engine.objectives:batch_scale": guards(lambda o: _read(batch_scale, o, 4), (CROSS_ENTROPY,),
                                                   [(Objective("cross_entropy", "sum", "mean"),)]),
    "tensor_engine.sde:sums_batch": guards(
        lambda *objectives: sums_batch(_head(*objectives)), (CROSS_ENTROPY, CROSS_ENTROPY),
        [(UNDECLARED,), (CROSS_ENTROPY, Objective("cross_entropy", "sum", "mean", "sum"))], DerivationError),
    "tensor_engine.assumptions:DataLaw.mse_targets": Plant(lambda: DataLaw().mse_targets(),
                                                          lambda: DataLaw(gaussian_target_rms=1.0).mse_targets(),
                                                          raises=ValueError),
    "tensor_engine.solve:_bypass": guards(_shifted, (False,), [(True,)], DerivationError),
}
