"""The run's gradient positions, including rows not present in the input."""
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, DerivationError, Graph, Mono, core, derive_for, parameterize
from tensor_engine.decay_reading import DecayRun
from tensor_engine.objectives import MSE
from tensor_engine.param_geometry import PAIRED_FEATURES, step_positions
from tensor_engine.primitives.route import Run
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_model import GraphModel, Shape

RUN = DecayRun(1e-2, 0.1, 40)
TRAINER = Run(Fraction(40), math.floor)


def _render(g, h):
    """Put the chosen decay on a block downstream so it needs the run-wide count."""
    d, = h.dims
    s = g.stream(h, "stream", depth=Mono.of(depth=1))
    h = g.residual(s, g.linear(s, d, "block", positions=Mono()), "res", scale=Mono.of(depth="-1/2"))
    g.loss(g.linear(h, g.dim("out"), "V"))
    derivation = derive_for(g, ADAM)
    return derivation, parameterize(derivation, ADAM, run=RUN)


def _decay(rules, steps, **move):
    params = {"block": torch.zeros(4, 4, requires_grad=True)}
    return param_groups(params, rules, dict(depth=1, **(move or {"slots": 2})), RUN.lr, 1e-8, base_betas=(0.9, 0.99),
                        base_weight_decay=RUN.weight_decay, base_steps=steps, stock=True)[0]["weight_decay"]


@pytest.mark.parametrize("matrix", [True, False], ids=["projection", "gain"])
def test_latent_rows_reach_the_decay_of_a_block_after_pooling(matrix):
    """A lookup with one id is a learned table shared by the batch. W acts on every row."""
    g = Graph()
    axis = "slots" if matrix else "tokens"       # a repeat can grow with the duration
    rows, d = g.dim("rows", **{axis: 1}), g.dim("d")
    h = g.linear(g.input("id", g.dim("one", base_size=1)), (rows, d), "table")
    h = g.linear(h, d, "W", over=(d,)) if matrix else g.gain(h, "W", (d,))
    h = g.feature_reduce(h, (rows,), (d,), "pool", "mean", (-2,), False)
    derivation, rules = _render(g, h)
    shape = Shape(dict(rows=3, d=4, one=1, out=2), dict(depth=1, **{axis: 1}), {"stream": 1})
    model = GraphModel(g, derivation, rules, shape)
    logits, record = model(torch.zeros(2, 1, dtype=torch.long), record=True, retain_grad=True)
    logits[0].sum().backward()
    x, dy = record["table"][0], record["W"][0].grad
    terms = torch.einsum("btro,btri->btroi", dy, x) if matrix else dy * x
    assert terms.shape[:3] == (2, 1, 3) and terms.flatten(3).abs().sum(-1).gt(0).all()
    torch.testing.assert_close(model.params["W__0"].grad, terms.sum((0, 1, 2)))

    assert _decay(rules, (40, 20), **{axis: 2}) == RUN.weight_decay
    with pytest.raises(DerivationError, match=rf"tokens per optimizer step may move along \['{axis}'\]"):
        _decay(rules, TRAINER, **{axis: 2})
    assert rules["W"].step_positions is None and rules["block"].step_positions is None


@pytest.mark.parametrize("case", ["append", "registers", "cross", "aux", "identity", "expanded", "packed", "unary", "position"])
def test_token_table_moves_need_both_step_counts(case, monkeypatch):
    g = Graph()
    d = g.dim("d")
    r = g.dim("r", **({} if case == "registers" else {"slots": 1}))
    if case == "position":
        ids = g.input("ids", r, encoding="position_index")
        table = g.linear(ids, d, "table", uses=r.size)
        h = g.add(g.input("x", d, encoding="dense"), table, "sum")
    else:
        n = g.dim("data")
        expanded = case in ("expanded", "packed", "unary")
        x = g.input("x", d if expanded else (n, d), encoding="dense")
        z = g.linear(g.input("id", g.dim("one", base_size=1)), (r, d), "table")
        if case == "unary":
            projected = g.linear(x, d, "project")
            h = g.add(z, g.expand(projected, (r, d), "copies", new=(0,)), "sum")
        elif expanded:
            if case == "packed":
                x = g.expand(x, (g.dim("singleton", base_size=1), d), "unit", new=(0,))
            kv = g.expand(x, (r, d), "shared", new=() if case == "packed" else (0,))
            q = g.linear(z, d, "W", over=(d,))
            scores = g.contract(q, kv, d, "scores")
            h = g.attend(g.softmax(scores, "weights", mask="none"), kv, "attend")
        elif case in ("cross", "aux", "identity"):
            # Q K^T with r queries against n data keys; softmax over n, then sum the data values.
            q = g.reshape(z, (d, r), "q", order=(0, 1, 3, 2))
            k = g.reshape(x, (d, n), "k", order=(0, 1, 3, 2))
            p = g.feature_softmax(g.mix(q, k, d, "scores"), n, "weights")
            values = g.linear(x, d, "values", over=(d,))
            h = g.mix(g.reshape(p, (n, r), "p", order=(0, 1, 3, 2)), values, n, "attend")
            if case == "aux":
                g.loss(g.contract(h, h, d, "aux"), MSE)
            if case == "identity":
                scores = g.contract(h, h, d, "self")
                h = g.attend(g.softmax(scores, "singleton_weights", mask="none"), h, "same")
        else:
            parts = [x, z] if case == "append" else [z, x]
            h = g.concat(parts, (g.dim("joined", **dict(r.size.powers)), d), "join")
            h = g.linear(h, d, "W", over=(d,))
        h = g.linear(h, d, "merge")
    derivation, rules = _render(g, h)
    if case in ("cross", "identity"):
        # No shared projection after attention: the value gradient sums over the queries.
        shape = Shape(dict(one=1, d=4, r=3, data=2, out=2), dict(slots=1, depth=1), {"stream": 1})
        model = GraphModel(g, derivation, rules, shape)
        x = torch.randn(2, 1, 2, 4)
        logits, tape = model(torch.zeros(2, 1, dtype=torch.long), inputs={"x": x}, record=True, retain_grad=True)
        if case == "identity":
            torch.testing.assert_close(tape["same"][0], tape["attend"][0])
        logits[0].sum().backward()
        terms = torch.einsum("btrn,btro,btni->roi", tape["weights"][0], tape["attend"][0].grad, x)
        assert terms.shape[0] == 3 and terms.flatten(1).abs().sum(1).gt(0).all()
        torch.testing.assert_close(model.params["values__0"].grad, terms.sum(0))
    positions = rules["block"].step_positions
    if case == "registers":
        assert positions == {"batch"} and _decay(rules, TRAINER) == RUN.weight_decay
    elif case == "position":
        assert positions == {"batch", "slots"}
        with pytest.raises(DerivationError, match=r"step move along \['slots'\]"):
            _decay(rules, TRAINER)
    else:
        assert positions is None
        with pytest.raises(DerivationError, match=r"step may move along \['slots'\]"):
            _decay(rules, TRAINER)
        monkeypatch.setattr(core, "_LIB", None)
        assert step_positions(g) is None


def test_only_linked_heads_are_features_of_a_shared_projection(monkeypatch):
    """Two equal axes, but only the first indexes heads. An unrelated repeat of it has no such witness."""
    g = Graph(positions=Mono.of(seq=1))
    r, d = g.dim("r", slots=1, base_size=8), g.dim("d")
    x = g.input("x", d, encoding="dense")
    h = g.linear(x, (r, r), "project")
    h = g.linear(h, d, "shared", over=(r,))
    q = g.act(h, "tanh", "q")
    scores = g.gain(g.contract(q, q, d, "scores"), "temperature", ())
    p = g.softmax(scores, "weights", mask="none")
    kv = g.dim("kv", slots=1, base_size=2)
    v = g.expand(g.linear(x, (kv, d), "values"), (r, d), "heads", new=())
    _, rules = _render(g, g.linear(g.attend(p, v, "attend"), d, "merge"))
    assert rules["shared"].step_positions == rules["block"].step_positions == {"batch", "seq"}
    with pytest.raises(DerivationError, match=r"step move along \['seq'\]"):
        _decay(rules, TRAINER, seq=2, slots=1)
    assert _decay(rules, (40, 20), seq=2, slots=1) == RUN.weight_decay
    assert PAIRED_FEATURES in rules["block"].assumes
    assert _decay(rules, TRAINER, seq=1, slots=2) == RUN.weight_decay
    with monkeypatch.context() as off:
        off.setattr(core, "_LIB", None)
        assert step_positions(g) is None
    g.loss(g.linear(q, d, "also_pooled"))
    assert step_positions(g) is None       # the second reader has no head role

@pytest.mark.parametrize("explicit", [False, True])
def test_member_copies_are_counted_whether_explicit_or_implicit(explicit):
    g = Graph()
    r, d = g.dim("r", slots=1), g.dim("d")
    x = g.linear(g.input("id", g.dim("one", base_size=1)), d, "table")
    h = g.grouped(g.expand(x, (r, d), "copies", new=(0,)) if explicit else x, r, d, "group")
    derivation, rules = _render(g, g.linear(h, d, "merge"))
    shape = Shape(dict(one=1, d=4, r=3, out=2), dict(slots=1, depth=1), {"stream": 1})
    model = GraphModel(g, derivation, rules, shape)
    logits, tape = model(torch.zeros(2, 1, dtype=torch.long), record=True, retain_grad=True)
    logits[0].sum().backward()
    terms = torch.einsum("btro,roi->btri", tape["group"][0].grad, model.params["group__0"])
    assert terms.abs().sum((0, 1, 3)).gt(0).all()
    torch.testing.assert_close(tape["table"][0].grad, terms.sum(2))
    assert rules["block"].step_positions is None
    with pytest.raises(DerivationError, match=r"step may move along \['slots'\]"):
        _decay(rules, TRAINER)


@pytest.mark.parametrize("supplied", [False, True])
def test_implicit_queries_reach_the_value_gradient_and_run(supplied):
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding="dense")
    inputs = {"x": torch.randn(2, 2, 4)}
    if supplied:
        p = g.input("p", (), encoding="dense")
        inputs["p"] = torch.randn(2, 3, 2).softmax(-1)
    else:
        q = g.input("q", d, encoding="dense")
        inputs["q"] = torch.randn(2, 3, 4)
        scores = g.contract(q, x, d, "scores", queries=Mono.of(slots=1))
        p = g.softmax(scores, "weights", mask="none")
    h = g.attend(p, g.linear(x, d, "values"), "attend", queries=Mono.of(slots=1) if supplied else None)
    derivation, rules = _render(g, h)
    shape = Shape(dict(d=4, out=2), dict(slots=1, depth=1), {"stream": 1})
    model = GraphModel(g, derivation, rules, shape)
    logits, tape = model(None, inputs=inputs, record=True, retain_grad=True)
    logits[0].sum().backward()
    weights = inputs["p"] if supplied else tape["weights"][0]
    terms = torch.einsum("brn,bro,bni->roi", weights, tape["attend"][0].grad, inputs["x"])
    assert terms.shape[0] == 3 and terms.flatten(1).abs().sum(1).gt(0).all()
    torch.testing.assert_close(model.params["values__0"].grad, terms.sum(0))
    assert rules["block"].step_positions == {"batch", "slots"}
    with pytest.raises(DerivationError, match=r"step move along \['slots'\]"):
        _decay(rules, TRAINER)


def test_projected_positions_are_not_the_batch_factor():
    g = Graph()
    d = g.dim("d")
    g.linear(g.input("x", d, encoding="dense"), d, "body", uses=Mono.of(batch=1, seq=1))
    g = g.along({"batch": Fraction(1), "seq": Fraction(1)}, axis="batch")
    _, rules = _render(g, g.tensors["body"])
    assert rules["block"].step_positions is None
    with pytest.raises(DerivationError, match=r"step may move along \['batch'\]"):
        _decay(rules, TRAINER, batch=2)
    assert _decay(rules, (40, 10), batch=2) == RUN.weight_decay
