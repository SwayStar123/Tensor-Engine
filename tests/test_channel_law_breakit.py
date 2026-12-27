"""Break-it checks of the delta-rule gate channel law (`channel_law`, `defn.scan.gate_laws`): graphs whose gate law is
not derived, or whose inputs are not independent, state so (the executed misses behind each are in docs/findings)."""

from tensor_engine import Graph, Mono
from tensor_engine.primitives import of
from tensor_engine.primitives.delta_rule import INDEPENDENT_INPUTS, POOLED_GATE_ENERGY
from tensor_engine.defn.scan import gate_laws
from tests.test_delta_mixers_gate import mixer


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
    """A stream start is its input only at its first layer: later channels spread with the block's low-rank write, so no
    rule passes the dense x's law through it and `pooled gate energy` is stated."""
    g = stream_graph()
    assert POOLED_GATE_ENERGY in _stated(g) and gate_laws(g.tensors["o"].producer)["decay"] is None


def test_the_pooled_reading_is_stated_just_outside_the_guard():
    """A random bias on KDA's bottleneck code gives each channel a persistent mean, so no law is derived and `pooled gate
    energy` is stated; a zero-init bias is the identity at init and passes the bottleneck's law."""
    zero = biased_bottleneck(zero_init=True)
    assert POOLED_GATE_ENERGY not in _stated(zero) and gate_laws(zero.tensors["o"].producer)["decay"] is not None
    g = biased_bottleneck()
    assert POOLED_GATE_ENERGY in _stated(g) and gate_laws(g.tensors["o"].producer)["decay"] is None


def test_mixer_keys_from_a_fixed_rank_input_state_their_dependence():
    """In `mixer(True)` q, k and v read one direction of a fixed-size input, so keys are anisotropic and dependent: the
    graph does not decide it and `INDEPENDENT_INPUTS` is stated."""
    g = mixer(True)
    assert INDEPENDENT_INPUTS in _stated(g) and POOLED_GATE_ENERGY not in _stated(g)
