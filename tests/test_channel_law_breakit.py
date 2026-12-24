"""Break-it checks of the delta-rule gate channel law (`channel_law`, `defn.scan.gate_laws`): graphs whose
gate law is derived (no `pooled gate energy`) but whose executed scan misses `DeltaRule.predict`'s init energy beyond
its sampling band, and an executed negative control just outside the guard. Harness as
tests/test_delta_rule_gate_laws.py: the executed mean square of the scan's output over fresh weights and inputs."""

import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.primitives import of
from tensor_engine.primitives.delta_rule import INDEPENDENT_INPUTS, POOLED_GATE_ENERGY
from tensor_engine.defn import scan
from tensor_engine.defn.scan import gate_laws
from tensor_engine.torch_model import GraphModel, Shape
from tests.test_delta_mixers_gate import BASE as MIXER_BASE, mixer
from tests.test_delta_rule_gate_laws import _mean_band

pytestmark = pytest.mark.torch_threads(1)

BASE = {"heads": 4, "dk": 4, "dv": 4, "hv": 16, "out": 4, "c": 8, "rank": 2, "wide": 16}
T, BATCH, RATIO = 16, 128, 8.0


def _scan(g: Graph, base, scales, seeds, depth=None, layer=0):
    """(derived, pooled, executed mean, band) of the scan output ``o``'s mean square at ``layer``."""
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    shape = Shape(base, {"width": RATIO, **({"depth": 1} if depth else {})}, depth or {})
    model = GraphModel(g, d, rules, shape)
    stated = {k: v ** 2 for k, v in scales.items()}
    derived = model.predicted_rms(T, inputs=stated)["o"][layer] ** 2
    laws = gate_laws
    try:
        scan.gate_laws = lambda op: dict.fromkeys(laws(op))
        pooled = model.predicted_rms(T, inputs=stated)["o"][layer] ** 2
    finally:
        scan.gate_laws = laws
    runs = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        m = GraphModel(g, d, rules, shape)
        inputs = {t.name: torch.randn(BATCH, T, m.ctx.numel(t.dims)).reshape(
            BATCH, T, *(m.ctx.numel((dim,)) for dim in t.dims)) * scales.get(t.name, 1.0)
                  for t in g.tensors.values() if t.producer is None}
        with torch.no_grad():
            _, rec = m(None, record=True, inputs=inputs)
        runs.append(rec["o"][layer].double().pow(2).mean().item())
    return (derived, pooled, *_mean_band(runs, 2))


def _stated(g: Graph) -> set:
    op = g.tensors["o"].producer
    return set(of(op).stated(op))


def _gates(g: Graph, decay) -> Graph:
    """Independent L2 q, k, a sigmoid write strength and v from their own dense inputs; the decay from ``decay(g)``."""
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    q, k = (g.norm(g.input(f"{n}_in", (heads, dk), encoding="dense"), n, gain=False, over=(dk,), kind="l2")
            for n in "qk")
    beta = g.act(g.input("b_in", (heads,), encoding="dense"), "sigmoid", "beta")
    v = g.input("v", (heads, dv), encoding="dense")
    o = g.delta_rule(q, k, v, g.act(decay(g, (heads, dk)), "bounded_decay", "decay"), beta, "o")
    return g, g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out")


def stream_graph() -> Graph:
    """A per-channel decay reading a residual stream whose block writes W_u r, r a fixed-rank (2) dense code."""
    g = Graph()
    wide = g.dim("wide", width=1)
    s = g.stream(g.input("x", wide, encoding="dense"), "stream", depth=Mono.of(depth=1))
    g, read = _gates(g, lambda g, dims: g.linear(s, dims, "W_a"))
    s1 = g.residual(s, g.linear(g.input("r", g.dim("rank"), encoding="dense"), wide, "W_u"), "write", scale=Mono())
    g.loss(g.add(read, g.linear(s1, g.tensors["W_out"].dims, "W_o2")))
    return g


def biased_bottleneck(zero_init: bool = False) -> Graph:
    """KDA's fixed-rank bottleneck f_up(f_down(c)) with a bias on the code: random (a persistent per-channel mean,
    no law derived) or zero (the identity at init)."""
    g = Graph()
    g, read = _gates(g, lambda g, dims: g.linear(g.bias(g.linear(g.input("c", g.dim("c"), encoding="dense"),
                                                                  g.dim("rank"), "f_down"), "b_code",
                                                         zero_init=zero_init), dims, "f_up"))
    g.loss(read)
    return g


def test_a_gate_reading_a_residual_stream_states_its_pooled_energy():
    """A stream start is its input only at its first layer: at layer 1 the executed stream is x + W_u r, a rank-2 write
    whose channels spread as chi^2_2 / 2, so no rule passes the dense x's law through it (`Primitive.channel_law`'s
    default) and `pooled gate energy` is stated. Load-bearing: the executed energy at layer 1 is ~3% (10 bands) below
    the pooled reading; layer 0 (the stream is x) holds it."""
    g = stream_graph()
    op = g.tensors["o"].producer
    assert POOLED_GATE_ENERGY in _stated(g) and gate_laws(op)[op.attrs["slots"].index("decay")] is None
    scales = {"x": 1.0, "r": 4.0}
    _, pooled, mean, band = _scan(g, BASE, scales, 64, depth={"stream": 2}, layer=0)
    assert abs(mean - pooled) < band, ("layer 0 control", mean, pooled, band)
    _, pooled, mean, band = _scan(g, BASE, scales, 64, depth={"stream": 2}, layer=1)
    assert abs(mean - pooled) > band, (mean, pooled, band)


def test_the_pooled_reading_misses_just_outside_the_guard():
    """Negative control: a random bias on KDA's bottleneck code gives each channel a persistent mean, no law is
    derived, so `pooled gate energy` is stated, and the executed scan sits outside the pooled reading's band: the
    statement is load-bearing. A zero-init bias is the identity at init and passes the bottleneck's law."""
    derived, _, mean, band = _scan(biased_bottleneck(zero_init=True), BASE, {"c": 4.0}, 64)
    assert abs(mean - derived) < band, ("zero-init bias", mean, derived, band)
    g = biased_bottleneck()
    assert POOLED_GATE_ENERGY in _stated(g)
    derived, pooled, mean, band = _scan(g, BASE, {"c": 4.0}, 64)
    assert derived == pooled and abs(mean - pooled) > band, (mean, pooled, band)


def test_mixer_keys_from_a_fixed_rank_input_state_their_dependence():
    """`DeltaRule.predict` reads q, k, v independent and key channels isotropic; in `mixer(True)` all read one direction
    of a fixed-size input (in = 2 here), so keys are anisotropic of rank <= in and q, k, v dependent: the graph does not
    decide it and `INDEPENDENT_INPUTS` is stated. Load-bearing: the executed energy is ~3% (~2 bands at 512 runs) over
    the derived one (derived and pooled agree: not the gate law). The miss follows q / k's source (on
    `conformance_graph` at in = 2: own key source +1.6%, own gate source +9.4%, shared +9.0%, bands ~8%)."""
    g = mixer(True)
    assert INDEPENDENT_INPUTS in _stated(g) and POOLED_GATE_ENERGY not in _stated(g)
    derived, _, mean, band = _scan(g, {**MIXER_BASE, "in": 2}, {}, 512)
    assert abs(mean - derived) > band, (mean, derived, band)
