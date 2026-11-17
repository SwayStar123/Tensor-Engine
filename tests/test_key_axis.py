"""Key axes (`Tensor.keyed`, `Primitive.key_axis`): the ops that read (query, key) pairs refuse a tensor with none, and an op keeping its
inputs' layout broadcasts one without over the keys, except into a stream: there the rules and the executor would
read different axes."""
import pytest
import torch

from tensor_engine import Graph, Mono, parameterize
from tensor_engine.calculus import ADAM
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import conformance, off

WIDTH_SIZES = 0.15      # d 16-256 at two heads: the softmax rows' subleading terms
BASE = {"vocab": 16, "heads": 2, "d": 16, "merged": 32, "out": 8}
SEEDS = 6       # the power rule asks ~4 for the weights' gradient


def _features(g):
    """A one-hot token map to (heads, d) features: no key axis."""
    heads, d = g.dim("heads"), g.dim("d", width=1)
    return g.linear(g.input("x", g.dim("vocab")), (heads, d), "W1"), d


@pytest.mark.parametrize("build", [
    lambda g, h: g.softmax(h, "probs", mask="none"),
    lambda g, h: g.sink_softmax(h, "probs"),
    lambda g, h: g.attend(h, h, "attn")])
def test_pair_readers_refuse_a_tensor_without_a_key_axis(build):
    """Their rules read the graph's positions as keys, the executor dim 2 (here ``heads``, a feature)."""
    g = Graph()
    h, _ = _features(g)
    with pytest.raises(ValueError, match="no key axis"):
        build(g, h)
    assert set(g.params) == {"W1"}


def _pair_scores(gated: bool):
    """Softmax weights of a contraction's scores (through a head map: they keep its keys), attended and read out;
    ``gated``: times a per-query gate, which has no key axis."""
    g = Graph()
    h, d = _features(g)
    scores = g.linear(g.contract(h, g.linear(h, h.dims, "W_k"), d, "scores"), h.dims[:1], "W_mix")
    probs = g.softmax(scores, "probs", mask="none")
    weights = g.mul(probs, g.linear(h, h.dims[:1], "W_gate"), "gated") if gated else probs
    attn = g.attend(weights, g.linear(h, h.dims, "W_v"), "attn")
    g.loss(g.linear(g.reshape(attn, (g.dim("merged", width=1),), "merge"), g.dim("out"), "W_o"))
    return g


def test_softmax_of_pair_scores_agrees_with_execution():
    """Negative control: the rule and the execution read the same keys (the refused softmax read probs 0 against
    -0.94 executed along width)."""
    checks = conformance(_pair_scores(gated=False), ADAM, "width", ratios=(1, 4, 16), seq=4, batch=2, seeds=SEEDS,
                         base=BASE, gradient_scale="init")
    probs = [c for c in checks if c.name == "probs" and c.quantity in ("forward", "grad")]
    assert len(probs) == 2
    assert off(probs, WIDTH_SIZES) == []


def test_a_gate_without_keys_is_the_same_at_every_key():
    """A layout-keeping op broadcasts its input without a key axis over the keys (it crashed before)."""
    g = _pair_scores(gated=True)
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(BASE, {"width": 1.0}, {}))
    _, rec = model(torch.randint(0, BASE["vocab"], (2, 5)), record=True)
    (probs,), (gate,), (gated,) = (rec[name] for name in ("probs", "W_gate", "gated"))
    assert probs.shape == gated.shape == (2, 5, 5, BASE["heads"]) and gate.shape == (2, 5, BASE["heads"])
    assert torch.equal(gated, probs * gate[:, :, None])


def _stream_block(attended: bool):
    """A depth-tied block contracting the stream over d, the scores mapped back to the stream by a linear (``attended``:
    the keys summed away by a softmax and attend first)."""
    g = Graph()
    c, d = g.dim("c"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("vocab")), (c, d), "W_e"), "stream", depth=Mono.of(depth=1))
    q, k = (g.linear(h, (c, d), f"W_{name}") for name in "qk")
    s = g.contract(q, k, (d,), "scores")
    if attended:
        s = g.reshape(g.attend(g.softmax(s, "probs"), g.linear(h, (c, d), "W_v"), "attn"), (c, d), "merge")
    return g, h, g.linear(s, (c, d), "W_b")


def test_residual_refuses_a_branch_with_a_key_axis():
    """The executor added (batch, queries, keys, c, d) scores to the (batch, positions, c, d) stream and crashed."""
    g, h, branch = _stream_block(attended=False)
    with pytest.raises(ValueError, match=r"residual of \['W_b'\]: they have a key axis"):
        g.residual(h, branch, "res")


def test_residual_of_an_attended_branch_executes():
    """Negative control: with the keys summed away the branch has the stream's layout."""
    g, h, branch = _stream_block(attended=True)
    g.loss(g.linear(g.residual(h, branch, "res"), g.dims["vocab"], "W_o"))
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM),
                       Shape({"vocab": 8, "c": 3, "d": 8}, {"width": 1.0, "depth": 1.0}, {"stream": 2}))
    (logits,), _ = model(torch.randint(0, 8, (2, 5)))
    assert logits.shape == (2, 5, 8)


@pytest.mark.parametrize("selected", [False, True])
def test_keymask_refuses_scores_or_a_selector_without_a_key_axis(selected):
    """Its counts defaulted to the graph's positions, while the executor masks dims 1 and 2."""
    g = Graph()
    h, d = _features(g)
    scores = g.contract(h, g.linear(h, h.dims, "W_k"), d, "scores")
    with pytest.raises(ValueError, match=f"keymask m: {'W1' if selected else 'W_q'} has no key axis"):
        if selected:
            g.keymask(scores, "m", "topk", selector=h, count=2)
        else:
            g.keymask(g.linear(h, h.dims[:1], "W_q"), "m", "window", count=2)


def test_keymask_of_pair_scores_executes():
    """Negative control: a window over a contraction's keys, softmaxed and attended."""
    g = Graph()
    h, d = _features(g)
    masked = g.keymask(g.contract(h, g.linear(h, h.dims, "W_k"), d, "scores"), "m", "window", count=2)
    attn = g.attend(g.softmax(masked, "probs", mask="none"), g.linear(h, h.dims, "W_v"), "attn")
    g.loss(g.linear(g.reshape(attn, (g.dim("merged", width=1),), "merge"), g.dim("out"), "W_o"))
    derivation = derive_for(g, ADAM)
    model = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape(BASE, {"width": 1.0}, {}))
    _, rec = model(torch.randint(0, BASE["vocab"], (2, 5)), record=True)
    (probs,) = rec["probs"]
    assert probs.shape == (2, 5, 5, BASE["heads"])
    assert torch.equal(probs[:, 4, :3], torch.zeros(2, 3, BASE["heads"], dtype=probs.dtype))   # outside the window


def _scores(g):
    """Keyed (heads,) scores of a contraction, and the keyless (heads, d) features they come from."""
    h, d = _features(g)
    return g.contract(h, g.linear(h, h.dims, "W_k"), d, "scores"), h


@pytest.mark.parametrize("build", [
    lambda g, s, h: g.stream(s, "stream", depth=Mono.of(depth=1)),
    lambda g, s, h: g.rope(s, "rope", s.dims[0]),
    lambda g, s, h: g.shortconv(s, g.dim("kernel", base_size=2), "conv"),
    lambda g, s, h: g.contract(s, s, s.dims, "again"),
    lambda g, s, h: g.concat([s, g.linear(h, s.dims, "W_s")], s.dims, "joined", along="positions"),
    lambda g, s, h: g.mix(s, g.linear(h, s.dims + h.dims[1:], "W_v"), s.dims, "mixed")],
    ids=["stream", "rope", "shortconv", "contract", "concat", "mix"])
def test_ops_reading_positions_refuse_a_key_axis(build):
    """Their executors read axis 2 of a keyed input as a feature (or the positions of only some inputs)."""
    g = Graph()
    s, h = _scores(g)
    with pytest.raises(ValueError, match="key axis"):
        build(g, s, h)


@pytest.mark.parametrize("keepdim", [False, True])
def test_a_reduction_over_the_keys_is_read_keyless_unless_kept(keepdim):
    """`position_reduce` of a keyed tensor drops the axis it sums from the executed rank unless it keeps it at extent
    1; attend sums the keys away."""
    g = Graph()
    s, h = _scores(g)
    s.layout = ("batch", g.seq, g.seq, *s.dims)
    reduced = g.position_reduce(s, "summed", axes=(2,), keepdim=keepdim, operation="sum")
    assert reduced.keyed is keepdim
    weights = g.softmax(s, "probs", mask="none")
    assert not g.attend(weights, g.linear(h, h.dims, "W_v"), "attn").keyed
