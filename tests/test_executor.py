"""GraphModel's execution of a graph (the primitives' execution halves, `roles`): structure read from the graph,
not from names or fixed axes."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import Graph, Mono, derive_for, parameterize, roles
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

    from tensor_engine.model_zoo.models import mlp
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


def _biased_features(zero_init: bool):
    g = Graph()
    feats, d, out = g.dim("feats"), g.dim("d", width=1), g.dim("out")
    h = g.linear(g.input("f", feats, encoding="dense"), d, "W")
    g.loss(g.linear(g.bias(h, "b", zero_init=zero_init), out, "head"))
    shape = Shape({"feats": 64, "d": 4096, "out": 8}, {"width": 1.0}, {})
    torch.manual_seed(0)
    model = _model(g, shape)
    tokens, features = torch.zeros(64, 8, dtype=torch.long), torch.randn(64, 8, 64)
    with torch.no_grad():
        _, rec = model(tokens, record=True, inputs={"f": features})
    return model, rec["b"][0]


def test_a_random_bias_adds_its_power_and_a_shared_part_to_the_prediction():
    """x + b, b random at its rule's init std and the same at every position: the power adds and the correlation
    across positions becomes (rho x^2 + s^2) / (x^2 + s^2)."""
    model, y = _biased_features(zero_init=False)
    rms, rho = model.predicted_rms(8, with_rho=True)["b"][0]
    assert rms == pytest.approx(2 ** 0.5)
    assert rho == pytest.approx(0.5)
    assert y.pow(2).mean().sqrt().item() == pytest.approx(rms, rel=0.03)
    assert (y[:, 0] * y[:, 1]).mean().item() / y.pow(2).mean().item() == pytest.approx(rho, abs=0.03)


def test_a_zero_initialised_bias_leaves_the_prediction_of_its_input():
    model, y = _biased_features(zero_init=True)
    predicted = model.predicted_rms(8, with_rho=True)
    assert predicted["b"] == predicted["W"]
    assert y.pow(2).mean().sqrt().item() == pytest.approx(predicted["b"][0][0], rel=0.03)


def test_sliced_bias_rejects_incomplete_or_symbolically_inconsistent_storage():
    g = Graph()
    feature = g.dim("feature", width=1)
    packed = g.dim("packed", width=1)
    other = g.dim("other", width=2)
    x = g.input("x", feature, encoding="dense")
    with pytest.raises(ValueError, match="bias missing_slice: param_dims and param_slice"):
        g.bias(x, "missing_slice", param_dims=(packed,))
    with pytest.raises(ValueError, match="bias missing_dims: param_dims and param_slice"):
        g.bias(x, "missing_dims", param_slice=(Fraction(0), Fraction(1, 3)))
    with pytest.raises(ValueError, match="bias wrong_growth: invalid parameter slice"):
        g.bias(x, "wrong_growth", param_dims=(other,), param_slice=(Fraction(0), Fraction(1, 3)))


@pytest.mark.parametrize("stored, expected, message", [
    (10, 4, "non-integral endpoints"),
    (12, 5, "has size 4, expected 5"),
])
def test_sliced_bias_rejects_invalid_concrete_shape_before_execution(stored, expected, message):
    g = Graph()
    feature = g.dim("feature", width=1)
    packed = g.dim("packed", width=1)
    x = g.input("x", feature, encoding="dense")
    y = g.bias(x, "selected", param_name="packed_bias", param_dims=(packed,),
               param_slice=(Fraction(0), Fraction(1, 3)))
    g.loss(y)
    shape = Shape({"feature": expected, "packed": stored}, {"width": 1.0}, {})
    with pytest.raises(ValueError, match=rf"bias selected: parameter 'packed_bias'.*{message}"):
        _model(g, shape)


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


def test_rope_rejects_an_odd_rotary_dimension():
    from tensor_engine import torch_ops

    with pytest.raises(ValueError, match=r"rope: rotary feature dimension must be even, got 3"):
        torch_ops.rope(torch.randn(2, 4, 3), lead=0)


def test_graph_model_rejects_an_odd_rotary_dimension():
    g = Graph()
    d = g.dim("d", width=1)
    g.rope(g.input("x", d, encoding="dense"), "rot", over=d)

    with pytest.raises(ValueError, match=r"rope 'rot': rotary feature dimension must be even, got 3"):
        GraphModel(g, None, {}, Shape({"d": 2}, {"width": 1.5}, {}))


def test_graph_model_rejects_a_mismatched_feature_concat_extent():
    g = Graph()
    left, right, declared = (g.dim(name) for name in ("left", "right", "declared"))
    x = g.input("x", left, encoding="dense")
    y = g.input("y", right, encoding="dense")
    g.concat([x, y], (declared,), "joined")

    shape = Shape({"left": 2, "right": 3, "declared": 99}, {}, {})
    with pytest.raises(
        ValueError,
        match=r"concat joined: output feature extent 99 does not equal the sum of input extents 5",
    ):
        GraphModel(g, None, {}, shape)


def test_a_tied_head_s_unit_scale_rejects_its_coherent_sum():
    """A tied embedding and head: the head sums over a stream holding its own columns, coherently at init (its
    own-row diagonal adds d / vocab to its mean square, which grows with width at a fixed vocab), while its init moment
    is a CLT sum: unit scaling's op constants reject naming the head."""
    from tensor_engine import UnitInit
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    g.loss(g.linear(g.norm(h, "ln", gain=False), vocab, "head", shared="embed"))
    deriv = derive_for(g, ADAM)
    rules = parameterize(deriv, ADAM, UnitInit())
    with pytest.raises(NotImplementedError) as error:
        GraphModel(g, deriv, rules, Shape({"vocab": 4096, "d": 64}, {"width": 1.0}, {}), unit=True, seq_len=16)
    assert str(error.value) == ("head: linear reads its sum as a CLT sum, but it is coherent at init (input shares "
                                "source embed): its init moment has no rule for correlated operands")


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


def test_a_slice_that_records_what_it_keeps_is_executed():
    """A feature slice with ``select`` (the part of each feature dim it keeps, as fractions of the dim's size) is executed
    as that slice, at any size of the dim; the frontend records it for `x[..., a:b]`, `split` and `chunk`."""
    from fractions import Fraction
    g = Graph()
    a, b = g.dim("a", width=1), g.dim("b", width=1)
    part = g.slice(g.input("x", a, encoding="dense"), (b,), "part", select={0: (Fraction(1, 4), Fraction(3, 4))})
    sizes = {"a": 8, "b": 4}
    ctx = type("Ctx", (), {"size": staticmethod(lambda d: sizes[d.name])})()
    x = torch.randn(2, 3, 8)
    assert torch.equal(of(part.producer).run(part.producer, [x], None, ctx), x[..., 2:6])
    sizes.update(a=16, b=8)                                  # the same fraction at twice the width
    y = torch.randn(2, 3, 16)
    assert torch.equal(of(part.producer).run(part.producer, [y], None, ctx), y[..., 4:12])


def test_the_frontend_records_the_part_a_slice_keeps():
    import torch.nn as nn
    from tensor_engine.frontend import trace

    class Net(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.e, self.fused, self.mix, self.out = (nn.Embedding(32, w), nn.Linear(w, 3 * w, bias=False),
                                                       nn.Linear(w, 24, bias=False), nn.Linear(w, 32, bias=False))
            self.small = nn.Linear(4, 32, bias=False)

        def forward(self, idx):
            h = self.e(idx)
            q, k, v = self.fused(h).chunk(3, dim=-1)
            return self.out(q * k + v) + self.small(self.mix(h)[..., 8:12])

    t = trace(lambda w: Net(w), lambda m: (torch.randint(0, 32, (2, 8)),), (16, 32), {"idx": "BT"})
    from fractions import Fraction as F
    kept = [op.attrs["select"] for op in t.graph.ops if op.kind == "reshape"]
    assert kept == [{0: (F(0), F(1, 3))}, {0: (F(1, 3), F(2, 3))}, {0: (F(2, 3), F(1))}, {0: (F(1, 3), F(1, 2))}]


def test_a_convolution_is_not_executed():
    """A conv is a linear map over (features x a fixed kernel window) at each spatial position; the executor has no
    spatial layout, so it refuses instead of contracting the kernel window with the positions axis."""
    from tensor_engine.primitives import of
    g = Graph()
    out = g.conv(g.input("x", g.dim("c"), encoding="dense"), g.dim("d", width=1), g.dim("k"), "conv")
    with pytest.raises(NotImplementedError, match="convolution"):
        of(out.producer).run(out.producer, [torch.randn(2, 3, 4)], torch.randn(5, 4, 3), None)


def test_a_gain_over_a_leading_feature_dim_is_not_taken_for_a_suffix():
    """A per-head gain on a (heads, features) tensor varies along the dim before the last: it is laid out by dim, not
    broadcast from the right (which silently multiplied the wrong axis, or failed when the sizes differ)."""
    g = Graph()
    vocab, heads, feat = g.dim("vocab"), g.dim("heads", width=1), g.dim("feat")
    x = g.linear(g.input("tokens", vocab), (heads, feat), "embed")
    y = g.gain(x, "temp", (heads,))
    g.loss(g.linear(g.norm(y, "ln", gain=False, over=(heads, feat)), vocab, "head"))
    shape = Shape({"vocab": 8, "heads": 4, "feat": 3}, {"width": 1.0}, {})
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), shape)
    with torch.no_grad():
        next(v for k, v in model.params.items() if k.startswith("temp")).copy_(torch.arange(1.0, 5.0))
    (_,), rec = model(torch.randint(0, 8, (2, 5)), record=True)
    before, after = rec[x.name][0], rec[y.name][0]
    ratio = (after / before).mean(dim=(0, 1, 3))
    assert torch.allclose(ratio / ratio[0], torch.arange(1.0, 5.0), atol=1e-5)
    assert torch.allclose(after / before, ratio.view(1, 1, 4, 1).expand_as(after), atol=1e-5)


def test_gain_matches_one_repeated_dimension_occurrence_from_the_right():
    g = Graph()
    width = g.dim("width", width=1)
    gain = g.gain(g.input("x", (width, width)), "gain", (width,)).producer
    assert gain.attrs["uses"] == Mono.of(width=1)


def test_gain_rejects_a_dimension_absent_from_the_input_with_parameter_context():
    g = Graph()
    x = g.input("x", g.dim("width", width=1))
    with pytest.raises(ValueError, match="gain.*parameter dims"):
        g.gain(x, "gain", (g.dim("other"),))


def test_a_frontend_traced_graph_runs_in_graph_model_and_the_finite_trace():
    """Parameters named by module path ('h.0.c_attn.weight') contain dots, which torch forbids in a module's names:
    `GraphModel` keeps them under a stand-in character and reads them back as given, so a traced model runs on the
    engine's own executor (and in `tp.finite`, the finite side of the limit checks)."""
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.frontend import trace
    from tensor_engine.tp.finite import finite_trace
    from tensor_engine.model_zoo.torch_models import GPT
    t = trace(GPT, lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64), {"idx": "BT"})
    d = derive_for(t.graph, ADAM)
    rules = parameterize(d, ADAM)
    base = {name: size for name, size in t.base_sizes.items() if name in t.graph.dims}
    blocks = {s: 1 for s in roles.blocks(t.graph)}
    model = GraphModel(t.graph, d, rules, Shape(base, {"width": 1.0}, blocks))
    assert "h.0.c_attn.weight__0" in model.params and "h.0.c_attn.weight__0" in model.params.keys()
    (logits,), _ = model(torch.randint(0, 64, (2, 6)), record=True)
    assert logits.shape[:2] == (2, 6)
    tokens = torch.randint(0, 64, (2, 6))
    trace_ = finite_trace(t.graph, d, rules, ADAM, base, {"width": 1.0}, tokens, tokens, 1, base_depth=blocks, seed=0)
    assert trace_["grads"][0] and all(torch.isfinite(g).all() for g in trace_["grads"][0].values())
