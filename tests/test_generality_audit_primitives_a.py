"""Generality audit 2, primitives (base .. linear): xfail demonstrations of the must-fix findings (ids GA2-P-n).

Each test asserts the general behaviour; strict xfail, so a fix flips it."""
import pytest

from tensor_engine import ADAM, Graph, Mono, derive_for
from tensor_engine.exponents import ONE
from tensor_engine.onset import invariant_params
from tensor_engine.primitives import of
from tensor_engine.primitives.base import SCALE


def _homogeneous_ops() -> dict:
    g = Graph()
    d, d2, one, copies = g.dim("d", width=1), g.dim("d2", width=1), g.dim("one", base_size=1), g.dim("copies")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "linear")
    r = g.act(h, "relu", "relu")
    v = g.gain(r, "vector_gain", dims=(d,))
    m = g.feature_reduce(v, d, one, "mean", "mean", (2,), True)
    e = g.expand(v, (copies, d), "expand")
    g.loss(g.linear(m, d2, "W_m"))
    g.loss(g.linear(g.reshape(e, (g.dim("flat", width=1),), "flat"), d2, "W_e"))
    return {op.output.name: op for op in g.ops}


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-P-1/Q-4: SCALE invariance is not passed through degree-one position-wise ops")
@pytest.mark.parametrize("name", ["linear", "relu", "vector_gain", "mean", "expand"])
def test_degree_one_position_wise_ops_pass_scale(name):
    """f(c_t x_t) = c_t f(x_t) per position t for an op of degree one in input 0 (its `Rescaling`) that keeps positions:
    a per-position rescaling of the output (a norm's invariance) is one of input 0."""
    op = _homogeneous_ops()[name]
    assert of(op).rescaling(op).degrees.get(0) == 1
    assert SCALE in of(op).invariance(op, frozenset({SCALE}), [frozenset()] * len(op.inputs))[0]


def _linear_attention(memory) -> Graph:
    g = Graph(seq=Mono.of(seq=1))
    d, heads, dk, dv, hv = (g.dim("d", width=1), g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1),
                            g.dim("hv", width=1))
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "h")
    q, k = (g.norm(g.linear(h, (heads, dk), n), f"{n}_l2", gain=False, over=(dk,), kind="l2") for n in ("W_q", "W_k"))
    o = g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, None, "o", memory=memory, erase=False)
    g.loss(g.linear(g.reshape(o, (hv,), "merge"), g.dim("out"), "W_out"))
    return g


def test_undecayed_unerased_scan_memory_is_the_sequence():
    """Without a decay or an erasure, S_t sums every s <= t: the memory is the sequence (as the explicit memory=seq
    derivation reads it), not the default fixed one (`EFFECTIVE_MEMORY`'s premise, a decay or an erasure, is absent)."""
    default, explicit = (derive_for(_linear_attention(m), ADAM) for m in (None, Mono.of(seq=1)))
    assert (default.params["W_v"].sigma, default.params["W_v"].mu) == (explicit.params["W_v"].sigma,
                                                                       explicit.params["W_v"].mu)
    assert "effective memory" not in {s.name for s in default.stated}


def test_undecayed_unerased_scan_refuses_a_memory_other_than_the_sequence():
    """Structure fixes the memory of a scan with no decay and no erasure: a contradicting declaration raises."""
    with pytest.raises(ValueError, match="memory is the sequence"):
        _linear_attention(ONE)


def _attention(temperature: bool) -> Graph:
    g = Graph(seq=Mono.of(seq=1))
    d, heads, hd = g.dim("d", width=1), g.dim("heads", width=1), g.dim("hd")
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "h")
    q, k, v = (g.linear(h, (heads, hd), n) for n in ("W_q", "W_k", "W_v"))
    s = g.contract(q, k, over=hd, name="scores")
    if temperature:
        s = g.scale(s, Mono(), "temperature")
    g.loss(g.linear(g.attend(g.softmax(s, "probs", mask="causal"), v, "attn"), g.dim("out"), "W_o"))
    return g


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-P-3a (rank 2): a score scale before the softmax drops `uniform head scores`")
def test_uniform_head_scores_stated_through_a_score_scale():
    """Heads grow at a fixed head dim: the derivation states `uniform head scores` (it does without the scale), and a
    fixed factor 1 between the contraction and the softmax changes no scale."""
    assert "uniform head scores" in [s.name for s in derive_for(_attention(False), ADAM).stated]
    assert "uniform head scores" in [s.name for s in derive_for(_attention(True), ADAM).stated]


def _score_bias(temperature: bool) -> Graph:
    g = Graph()
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    hidden = g.linear(g.input("x", g.dim("features"), encoding="dense"), (heads, head_dim), "hidden")
    s = g.contract(hidden, hidden, over=head_dim, name="scores")
    if temperature:
        s = g.scale(s, Mono(), "temperature")
    g.loss(g.softmax(g.bias(s, "score_shift", dims=(heads,)), "probabilities", mask="causal"))
    return g


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-P-3b (rank 3): a per-head score bias behind a scale is not seen as key-constant")
def test_per_head_score_bias_behind_a_scale_is_invariant():
    """A per-head bias is constant along the keys, which the softmax ignores (claims.KEY_POSITION_NULL), whether or not
    an exact factor sits between the contraction and the bias."""
    assert invariant_params(_score_bias(False)) == {"score_shift"}
    assert invariant_params(_score_bias(True)) == {"score_shift"}


def _routed_bias() -> Graph:
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts, topk = g.dim("experts", base_size=1, experts=1), g.dim("topk", base_size=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, "W_router"), "sigmoid", "scores")
    y = g.grouped(g.act(g.grouped(x, experts, ff, "W_up"), "silu", "a"), experts, d, "W_down")
    routed = g.route(scores, g.bias(y, "b_down", dims=(experts, d)), experts, topk, "routed")
    g.loss(g.linear(g.norm(g.add(h, routed, "res"), "ln_f"), vocab, "unembed"))
    return g


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-P-4: a routed per-expert bias counts all B gradient terms, not the k / N share")
def test_routed_bias_weight_gradient_counts_its_members_share():
    """b_down[e] and W_down[e] read the same output gradient, nonzero at the k / N of the positions routing to e, so
    their weight gradients sum the same number of nonzero terms (`base.weight_gradient`'s ``share``)."""
    graph = _routed_bias()
    d = derive_for(graph, ADAM)
    ops = {op.output.name: op for op in graph.ops}

    def length(name):
        op = ops[name]
        (gradient,) = [a for a in of(op).accumulations(op, d) if a.what == "weight gradient"]
        return gradient.length
    assert length("b_down") == length("W_down")
