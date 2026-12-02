"""Init moments along fixed axes (todo O20): `Primitive.predict` carries `along.Along`, so a read of copied or mixed
streams (mHC) has its second moments along the stream axis and unit scaling's op constants derive on those stacks
(the AttnRes stack, which has no such read, is checked the same way).
Every expectation is the engine's prediction against the executed `GraphModel`, within the sampling band of the inits
(`tests.bands.mean_rel`, Bonferroni over the tensors compared)."""
import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, UnitInit, derive_for, parameterize
from tensor_engine.along import Along
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo.models import multi_stream
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.depth_read import ATTNRES_BASE, attnres_graph
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.mix import STREAM_MOMENTS
from tensor_engine.primitives.sinkhorn import SINKHORN_QUADRATURE
from tensor_engine.torch_model import GraphModel, Shape
from tests import bands
from tests.cached import cache

BASE = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}
INITS, BATCH, SEQ = 192, 8, 8
RESOLUTION = 0.1        # the widest sampling band a comparison may have, relative on the mean square (5 % of the RMS)
ZERO = 1e-24            # a predicted zero's executed mean square: rounding squared, of unit-scale terms that cancel
FIXED = 1e-11           # a normalised tensor is one number at every init: its eps (1e-12) times E[1 / m], and rounding


def _read(weights: str, dropped: bool = False) -> Graph:
    """A weighted sum over n exact copies of the embedding: ``weights`` "sigmoid" gates (a nonzero mean), "linear" (a
    fresh map's outputs: independent, zero mean) or "centred" (those through a LayerNorm over the n: they sum to 0);
    ``dropped``: the copies pass through a dropout, which derives no along."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    e = g.linear(g.input("tokens", vocab), d, "embed")
    copies = g.expand(e, (n, d), "copies", new=(0,))
    w = g.linear(g.norm(e, "ln", gain=False), (n,), "W_gate")
    if weights == "sigmoid":
        w = g.act(w, "sigmoid", name="gate")
    if weights == "centred":
        w = g.norm(w, "gate", gain=False, kind="layer", over=(n,))
    read = g.mix(w, g.dropout(copies, 0.25, "dropped") if dropped else copies, n, "read")
    g.loss(g.linear(read, vocab, "head"), CROSS_ENTROPY)
    return g


# name: (graph, base sizes, ratios, blocks per stream)
CASES = {
    "multi_stream": (lambda: multi_stream(blocks=2), BASE, {"width": 1.0}, {}),
    "hyper_residual": (lambda: conformance_graph(streams=4), BASE, {"width": 1.0, "depth": 1.0}, {"stream": 2}),
    "attnres": (attnres_graph, dict(ATTNRES_BASE), {"width": 1.0, "depth": 1.0}, {"stack": 2}),
    "gated_read": (lambda: _read("sigmoid"), BASE, {"width": 1.0}, {}),
    "linear_read": (lambda: _read("linear"), BASE, {"width": 1.0}, {}),
    "centred_read": (lambda: _read("centred"), BASE, {"width": 1.0}, {}),
    "dropped_linear_read": (lambda: _read("linear", dropped=True), BASE, {"width": 1.0}, {}),
}
STREAMS = ("multi_stream", "hyper_residual")
STACKS = (*STREAMS, "attnres")


@cache
def _derived(case: str):
    graph = CASES[case][0]()
    d = derive_for(graph, ADAM)
    return graph, d, {False: parameterize(d, ADAM), True: parameterize(d, ADAM, UnitInit())}


def _model(case: str, unit: bool) -> GraphModel:
    graph, d, rules = _derived(case)
    _, base, ratios, blocks = CASES[case]
    return GraphModel(graph, d, rules[unit], Shape(base, ratios, blocks), unit=unit, seq_len=SEQ if unit else None)


@cache
def _executed(case: str, unit: bool) -> dict:
    """(tensor, layer) -> each init's mean square over the batch, the positions and the entries."""
    found: dict = {}
    for seed in range(INITS):
        torch.manual_seed(seed)
        model = _model(case, unit).double()
        with torch.no_grad():
            _, recorded = model(torch.randint(0, CASES[case][1]["vocab"], (BATCH, SEQ)), record=True)
        for name, layers in recorded.items():
            for layer, value in enumerate(layers):
                found.setdefault((name, layer), []).append(value.pow(2).mean().item())
    return found


def _misses(case: str, unit: bool) -> dict:
    """The tensors whose predicted init mean square the executed inits' mean misses beyond its band: (tensor, layer) ->
    (predicted, executed mean, band); every comparison resolves `RESOLUTION`."""
    predicted = {(name, layer): rms ** 2 for name, layers in _model(case, unit).predicted_rms(SEQ).items()
                 for layer, rms in enumerate(layers)}
    executed = _executed(case, unit)
    assert predicted.keys() == executed.keys()
    out = {}
    for key, ms in predicted.items():
        draws = np.array(executed[key])
        if ms == 0:
            assert draws.max() <= ZERO, key
            continue
        assert bands.mean_rel(draws, draws.mean(), tests=len(predicted)) < RESOLUTION, key
        band = bands.mean_rel(draws, ms, tests=len(predicted))
        if abs(draws.mean() / ms - 1) > band + FIXED:
            out[key] = (ms, draws.mean(), band)
    return out


@pytest.mark.parametrize("case, unit", [(case, unit) for case in ("gated_read", "linear_read", "centred_read", *STACKS)
                                        for unit in (False, True) if not unit or case in STACKS])
def test_predicted_init_moments_match_the_executed_model(case, unit):
    """Under the mup gauge, and on the mHC and AttnRes stacks under unit scaling's op constants too."""
    assert not _misses(case, unit)


@pytest.mark.parametrize("case", STACKS)
def test_the_unit_gauge_starts_every_unit_constant_op_of_a_stack_at_unit_scale(case):
    """And its pass states the stream moments and the Sinkhorn quadrature exactly where the graph has their ops."""
    model = _model(case, True)
    assert model.op_scale
    predicted = model.predicted_rms(SEQ)
    for (op, layer), _ in model.op_scale.items():
        assert predicted[op.output.name][layer] == pytest.approx(1.0, rel=1e-12), op.output.name
    kinds = {op.kind for op in model.graph.ops}
    assert (STREAM_MOMENTS in model.init_stated) == ("mix" in kinds)
    assert (SINKHORN_QUADRATURE in model.init_stated) == ("sinkhorn" in kinds)


def _reads(case: str) -> set:
    """The executed (tensor, layer) keys of ``case``'s weighted sums."""
    tensors = _derived(case)[0].tensors
    return {key for key in _executed(case, False) if tensors[key[0]].producer.kind == "mix"}


@pytest.mark.parametrize("case", STREAMS + ("gated_read",))
def test_dropping_the_covariance_along_the_streams_misses_the_executed_reads(case, monkeypatch):
    """The planted fault: the streams' entries read as independent along their axis (their means kept). The same
    comparison then fails at the reads of the streams."""
    def independent(self, size):
        return self.mean ** 2 + (1.0 - self.mean ** 2) * np.eye(size)
    monkeypatch.setattr(Along, "second", independent)
    missed = _misses(case, False)
    reads = _reads(case)
    assert reads and missed.keys() & reads, missed


def test_a_read_of_copies_is_refused_where_their_moments_along_the_axis_are_not_derived():
    """Gates of nonzero mean over dropped copies, whose second moments along the axis no rule derives."""
    graph = _read("sigmoid", dropped=True)
    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(BASE, {"width": 1.0}, {}))
    with pytest.raises(DerivationError, match="read: mix reads the entries of dropped along n as uncorrelated"):
        model.predicted_rms(SEQ)


def test_independent_zero_mean_weights_carry_any_values():
    """Fresh linear weights are independent and zero-mean along the summed axis: E y^2 = sum_o E w_o^2 E x_o^2 whatever
    the values' covariance, derived or not."""
    assert _model("dropped_linear_read", False).correlated["read"][0].along == (1, "n")
    assert not _misses("dropped_linear_read", False)
