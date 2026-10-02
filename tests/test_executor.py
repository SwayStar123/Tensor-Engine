"""GraphModel's execution of a graph (the primitives' execution halves, `roles`): structure read from the graph,
not from names or fixed axes."""
import pytest
import torch

from tensor_engine import Graph, Mono, derive_for, parameterize
from tensor_engine.primitives import of
from tensor_engine.calculus import ADAM
from tensor_engine.torch_model import GraphModel, Shape


def _stack(depth: Mono) -> Graph:
    """Embedding, one stream of pre-norm MLP blocks with ``depth``, head."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "s", depth=depth)
    u = g.act(g.linear(g.norm(h, "ln"), d, "W_up"), "relu", name="act")
    h = g.residual(h, g.linear(u, d, "W_down"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"))
    return g


def _model(graph: Graph, shape: Shape) -> GraphModel:
    d = derive_for(graph, ADAM, init_independent_of=tuple(a for a in shape.ratios if a.startswith("depth")))
    return GraphModel(graph, d, parameterize(d, ADAM), shape)


def test_blocks_follow_the_streams_own_depth_axis():
    graph = _stack(Mono.of(depth_outer=1))
    shape = Shape({"vocab": 8, "d": 8}, {"width": 1.0, "depth": 1.0, "depth_outer": 2.0}, {"s": 2})
    assert shape.blocks(graph, "s") == 4
    model = _model(graph, shape)
    assert sorted(k for k in model.params if k.startswith("W_up")) == [f"W_up__{i}" for i in range(4)]
    (logits,), rec = model(torch.randint(0, 8, (2, 5)), record=True)
    assert len(rec["act"]) == 4 and logits.shape == (2, 5, 8)


def test_normalized_residual_normalises_every_stream_dim():
    g = Graph()
    vocab, a, b = g.dim("vocab"), g.dim("a", width=1), g.dim("b")
    h = g.stream(g.norm(g.linear(g.input("tokens", vocab), (a, b), "embed"), "embed_norm", gain=False), "s",
                 depth=Mono.of(depth=1))
    y = g.norm(g.linear(h, (a, b), "W"), "out_norm", gain=False)
    h = g.residual(h, y, "res", normalized="step")
    g.loss(g.linear(h, vocab, "head"))
    torch.manual_seed(0)
    model = _model(g, Shape({"vocab": 8, "a": 4, "b": 3}, {"width": 1.0, "depth": 1.0}, {"s": 2}))
    _, rec = model(torch.randint(0, 8, (2, 5)), record=True)
    out = rec["res"][-1]                                    # (batch, positions, a, b)
    assert torch.allclose(out.pow(2).mean((-2, -1)), torch.ones(2, 5), atol=1e-5)
    assert not torch.allclose(out.pow(2).mean(-1), torch.ones(2, 5, 4), atol=1e-2)


def test_inputs_follow_their_encoding():
    g = Graph()
    feats, ctx, vocab, d = g.dim("feats"), g.dim("ctx"), g.dim("vocab"), g.dim("d", width=1)
    dense = g.linear(g.input("f", feats, encoding="dense"), d, "W_f")
    pos = g.linear(g.input("pos", ctx, encoding="position_index"), d, "W_p")
    g.loss(g.linear(g.norm(g.add(dense, pos, "sum"), "ln"), vocab, "head"))
    with pytest.raises(ValueError):
        g.input("bad", feats, encoding="positions")
    torch.manual_seed(0)
    model = _model(g, Shape({"feats": 16, "ctx": 5, "vocab": 8, "d": 8}, {"width": 1.0}, {}))
    ops = {op.output.name: op for op in g.ops}
    assert of(ops["W_f"]).base_gain(ops["W_f"], model.ctx) == 0.25   # CLT
    assert of(ops["W_p"]).base_gain(ops["W_p"], model.ctx) == 1.0    # one column
    tokens = torch.zeros(2, 5, dtype=torch.long)
    with pytest.raises(ValueError, match="inputs="):
        model(tokens)
    _, rec = model(tokens, record=True, inputs={"f": torch.randn(2, 5, 16)})
    w = model.params["W_p__0"] * model.multiplier("W_p")
    assert torch.allclose(rec["W_p"][0], w.T.expand(2, 5, 8))          # position t reads column t
    rms = model.predicted_rms(5, with_rho=True)
    assert rms["W_p"][0][1] == 0.0                                       # positions never share an index


def _attention(mask: str) -> Graph:
    g = Graph()
    vocab, d, heads, head_dim = g.dim("vocab"), g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    q, k, v = (g.linear(h, (heads, head_dim), f"W_{c}") for c in "qkv")
    probs = g.softmax(g.contract(q, k, over=head_dim, name="scores", scale=None), "probs", mask=mask)
    g.loss(g.linear(g.reshape(g.attend(probs, v, "attn"), (d,), "merge"), vocab, "head"))
    return g


@pytest.mark.parametrize("mask", ["causal", "none"])
def test_softmax_mask_is_executed_and_predicted(mask):
    graph = _attention(mask)
    torch.manual_seed(0)
    model = _model(graph, Shape({"vocab": 256, "d": 64, "heads": 4, "head_dim": 16}, {"width": 1.0}, {}))
    with torch.no_grad():
        _, rec = model(torch.randint(0, 256, (64, 16)), record=True)
    later = rec["probs"][0][:, 0, 1:]                     # what the first query puts on later keys
    assert (later > 0).all() if mask == "none" else (later == 0).all()
    measured = rec["attn"][0].pow(2).mean().sqrt().item()
    predicted = model.predicted_rms(16)["attn"][0]
    assert abs(measured / predicted - 1) < 0.1, (measured, predicted)
    with pytest.raises(ValueError):
        graph.softmax(graph.tensors["scores"], "bad", mask="sliding")


def test_a_bias_declared_random_starts_random_at_its_rule_scale():
    """Graph.bias(zero_init=False): the executor initialises it at the rule's init std (not zeros)."""
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.torch_model import GraphModel, Shape

    from .models import mlp
    for zero in (True, False):
        g = mlp(2, zero_bias=zero)
        d = derive_for(g, ADAM)
        rules = parameterize(d, ADAM)
        torch.manual_seed(0)
        model = GraphModel(g, d, rules, Shape({"in": 16, "hidden": 256, "out": 8}, {"width": 1.0}, {}))
        biases = [(name, p) for name, p in model.params.items() if not g.params[name.rsplit("__", 1)[0]].is_matrix]
        assert biases
        for name, p in biases:
            rule = rules[name.rsplit("__", 1)[0]]
            if zero:
                assert torch.count_nonzero(p) == 0
            else:
                assert p.std().item() == pytest.approx(rule.init_std.value({"width": 1.0}), rel=0.3)


@pytest.mark.parametrize("features", [1, 2, 3])
def test_rope_rotates_the_last_dim_for_any_number_of_feature_dims(features):
    """The executed rope op on (batch, positions, *features) against a direct rotate-half reference."""
    g = Graph()
    dims = tuple(g.dim(f"f{i}") for i in range(features - 1)) + (g.dim("d"),)
    x = g.input("x", dims, encoding="dense")
    out = g.rope(x, "rot", over=dims[-1])
    sizes = (2, 3, 4)[:features - 1] + (8,)
    torch.manual_seed(0)
    v = torch.randn(2, 5, *sizes)
    y = of(out.producer).run(out.producer, [v], None, None)
    T, d = v.shape[1], v.shape[-1]
    inv = 10000.0 ** (-torch.arange(0, d, 2, dtype=v.dtype) / d)
    ang = torch.arange(T, dtype=v.dtype)[:, None] * inv[None]
    cos = ang.cos().view(1, T, *([1] * (features - 1)), d // 2)
    sin = ang.sin().view(1, T, *([1] * (features - 1)), d // 2)
    x1, x2 = v[..., :d // 2], v[..., d // 2:]
    assert torch.allclose(y, torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1))


def test_tied_uses_get_their_own_unit_scale_base_gain():
    """Unit scaling's base multiplier is per use: a tied embedding (one-hot ids select a column: gain 1) and head
    (a CLT sum over the stream: 1/sqrt(fan-in of the transposed use)) sharing one weight both start at unit-scale
    RMS, as predicted. (The head's own-row diagonal, which the prediction leaves out, adds d / vocab to its mean
    square: small at vocab >> d.)"""
    from tensor_engine import UnitInit
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    g.loss(g.linear(g.norm(h, "ln", gain=False), vocab, "head", shared="embed"))
    deriv = derive_for(g, ADAM)
    rules = parameterize(deriv, ADAM, UnitInit())
    torch.manual_seed(0)
    model = GraphModel(g, deriv, rules, Shape({"vocab": 4096, "d": 64}, {"width": 1.0}, {}), unit=True)
    with torch.no_grad():
        _, rec = model(torch.randint(0, 4096, (8, 16)), record=True)
    predicted = model.predicted_rms(16)
    for name in ("embed", "head"):
        measured = rec[name][0].pow(2).mean().sqrt().item()
        assert abs(measured - 1) < 0.1 and abs(predicted[name][0] - 1) < 1e-6, (name, measured, predicted[name])
    ops = {op.output.name: op for op in g.ops}
    assert model.use_multiplier(ops["head"]) == pytest.approx(model.use_multiplier(ops["embed"]) / 8)   # 1/sqrt(d)


def test_a_size_changing_slice_is_not_executed():
    """`Graph.slice` may change the feature count (a feature slice, or positions folded into features); which
    features it keeps is not recorded, so it is refused with a clear error rather than a failed reshape."""
    from tensor_engine.primitives import of
    g = Graph()
    a, b = g.dim("a"), g.dim("b")
    part = g.slice(g.input("x", a, encoding="dense"), (b,), "part")
    sizes = {"a": 6, "b": 2}
    ctx = type("Ctx", (), {"size": staticmethod(lambda d: sizes[d.name])})()
    with pytest.raises(NotImplementedError, match="changes the number of features"):
        of(part.producer).run(part.producer, [torch.randn(2, 3, 6)], None, ctx)
    sizes["b"] = 6
    assert of(part.producer).run(part.producer, [torch.randn(2, 3, 6)], None, ctx).shape == (2, 3, 6)


def test_a_convolution_is_not_executed():
    """A conv is a linear map over (features x a fixed kernel window) at each spatial position; the executor has no
    spatial layout, so it refuses instead of contracting the kernel window with the positions axis."""
    from tensor_engine.primitives import of
    g = Graph()
    out = g.conv(g.input("x", g.dim("c"), encoding="dense"), g.dim("d", width=1), g.dim("k"), "conv")
    with pytest.raises(NotImplementedError, match="convolution"):
        of(out.producer).run(out.producer, [torch.randn(2, 3, 4)], torch.randn(5, 4, 3), None)
