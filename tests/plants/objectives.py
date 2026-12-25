"""Plants of the declared objectives (`tensor_engine.objectives`) and their readers: the law, reductions and targets a
coefficient reads, refused where undeclared."""
from __future__ import annotations

from tensor_engine import ADAM, derive_for
from tensor_engine.assumptions import DataLaw
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.objectives import (CROSS_ENTROPY, MSE, CotangentNorms, Objective, _count, at_shape, batch_scale,
                                      cotangent, law, seed_attained)
from tensor_engine.sde import sums_batch
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.solve import _at_other_scale, reading_attained, unattained_readings
from tests.plants import Plant, guards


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


def _normed(entries: int):
    """x -> embed -> a LayerNorm over a fixed ``entries`` -> a readout to two classes, cross-entropy: two entries have
    no tangent, so embed's gradient is an upper bound by structure (P452 T5 B2)."""
    g = Graph()
    d = g.dim("d", base_size=entries)
    h = g.linear(g.input("x", g.dim("din", base_size=8), encoding="dense"), d, "embed")
    g.loss(g.linear(g.norm(h, "ln", kind="layer"), g.dim("classes", base_size=2), "head"), CROSS_ENTROPY)
    return derive_for(g, ADAM)


def _attained(d, name):
    return reading_attained(name, unattained_readings(d, _at_other_scale(d)))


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


def _classes(*axes: str):
    """Cross-entropy over one feature dim per axis, each growing along it: one softmax over one class dim, or not."""
    g = Graph()
    dims = tuple(g.dim(f"classes_{axis}", **{axis: 1}) for axis in axes)
    logits = g.input("logits", dims, encoding="dense")
    return cotangent(CROSS_ENTROPY, logits)


UNDECLARED = Objective()
WIDE = Mono.of(width=1)

PLANTS = {
    "tensor_engine.objectives:seed_attained": Plant(lambda: _read(seed_attained, MSE),
                                                     lambda: _read(seed_attained, CROSS_ENTROPY)),
    "tensor_engine.solve:reading_attained": (
        Plant(lambda: _attained(_gated(MSE), "alpha"), lambda: _attained(_gated(CROSS_ENTROPY), "alpha")),
        Plant(lambda: _attained(_normed(2), "embed"), lambda: _attained(_normed(3), "embed")),
        # by order alone: the qk-norm gains' attained path is below an unattained one's order, the stream's is not
        Plant(lambda: _attained(derive_for(deep_transformer(), ADAM), "q_norm"),
              lambda: _attained(derive_for(deep_transformer(), ADAM), "ln_attn"))),
    "tensor_engine.objectives:Objective.__post_init__": guards(
        Objective, ("mse", "mean", "mean", "mean"), [("planted",), (None, "planted"),
                                                     ("mse", "mean", "mean", "mean", CotangentNorms(0, 0)),
                                                     (lambda y, t: y, "sum", None, "mean", (0, 0))]),
    "tensor_engine.objectives:cotangent": guards(_classes, ("vocab",), [("vocab", "heads")]),
    "tensor_engine.objectives:CotangentNorms.__post_init__": guards(CotangentNorms, (0, 0), [("x", 0), (0, 1)]),
    "tensor_engine.objectives:law": guards(lambda o: _read(law, o), (CROSS_ENTROPY,), [(UNDECLARED,)]),
    "tensor_engine.objectives:_count": guards(
        lambda reduction, count: _count(reduction, count, _head(UNDECLARED).loss_inputs[0], "feature entries"),
        ("sum", WIDE), [("sum", None), (None, WIDE)]),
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
