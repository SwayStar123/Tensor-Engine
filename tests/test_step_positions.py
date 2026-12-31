"""The run's gradient positions, including rows not present in the input."""
import json
import math
from fractions import Fraction
from functools import cache

import pytest
import torch

from tensor_engine import ADAM, DerivationError, Graph, Mono, core, derive_for, export_rules, load_rules, parameterize
from tensor_engine.decay_reading import DecayRun
from tensor_engine.frontend import trace
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.param_geometry import PAIRED_FEATURES, step_positions
from tensor_engine.primitives.route import Run, eps_selections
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


def _table(g, r, d):
    return g.linear(g.input("id", g.dim("one", base_size=1)), (r, d), "table")


def _unresolved(g, rules, monkeypatch):
    assert rules["block"].step_positions is None
    with pytest.raises(DerivationError, match=r"step may move along \['slots'\]"):
        _decay(rules, TRAINER)
    monkeypatch.setattr(core, "_LIB", None)
    assert step_positions(g) is None


def test_position_table_follows_declared_data_growth():
    g = Graph()
    d, r = g.dim("d"), g.dim("r", slots=1)
    ids = g.input("ids", r, encoding="position_index")
    table = g.linear(ids, d, "table", uses=r.size)
    h = g.add(g.input("x", d, encoding="dense"), table, "sum")
    _, rules = _render(g, h)
    assert rules["block"].step_positions == {"batch", "slots"}
    with pytest.raises(DerivationError, match=r"step move along \['slots'\]"):
        _decay(rules, TRAINER)


@pytest.mark.parametrize("growing", ["table", "data", "neither"])
def test_fixed_registers_and_growing_rows(growing, monkeypatch):
    g = Graph()
    d = g.dim("d")
    r = g.dim("r", slots=int(growing == "table"))
    n = g.dim("data", slots=int(growing == "data"))
    x = g.input("x", (n, d), encoding="dense")
    z = _table(g, r, d)
    parts = [x, z] if growing == "table" else [z, x]
    h = g.concat(parts, (g.dim("joined", slots=int(growing != "neither")), d), "join")
    h = g.linear(h, d, "W", over=(d,))
    _, rules = _render(g, g.linear(h, d, "merge"))
    if growing == "neither":
        assert rules["block"].step_positions == {"batch"} and _decay(rules, TRAINER) == RUN.weight_decay
    else:
        _unresolved(g, rules, monkeypatch)


@pytest.mark.parametrize("case", ["expanded", "packed", "unary"])
def test_activation_copies_need_step_counts(case, monkeypatch):
    g = Graph(paired_features=True)
    d, r = g.dim("d"), g.dim("r", slots=1)
    x = g.input("x", d, encoding="dense")
    z = _table(g, r, d)
    if case == "unary":
        projected = g.linear(x, d, "project")
        h = g.add(z, g.expand(projected, (r, d), "copies", new=(0,)), "sum")
    else:
        if case == "packed":
            x = g.expand(x, (g.dim("singleton", base_size=1), d), "unit", new=(0,))
        kv = g.expand(x, (r, d), "shared", new=() if case == "packed" else (0,))
        q = g.linear(z, d, "W", over=(d,))
        scores = g.contract(q, kv, d, "scores")
        h = g.attend(g.softmax(scores, "weights", mask="none"), kv, "attend")
    _, rules = _render(g, g.linear(h, d, "merge"))
    _unresolved(g, rules, monkeypatch)


@pytest.mark.parametrize("case", ["cross", "aux", "identity"])
def test_cross_attention_needs_the_query_count(case, monkeypatch):
    g = Graph(paired_features=True)
    d, r, n = g.dim("d"), g.dim("r", slots=1), g.dim("data")
    x = g.input("x", (n, d), encoding="dense")
    z = _table(g, r, d)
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
    derivation, rules = _render(g, g.linear(h, d, "merge"))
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
    _unresolved(g, rules, monkeypatch)


def test_only_linked_heads_are_features_of_a_shared_projection(monkeypatch):
    """Two equal axes, but only the first indexes heads. An unrelated repeat of it has no such witness."""
    g = Graph(positions=Mono.of(seq=1), paired_features=True)
    r, d = g.dim("r", slots=1, base_size=8), g.dim("d")
    x = g.input("x", d, encoding="dense")
    h = g.linear(x, (r, r), "project")
    h = g.linear(h, d, "shared", over=(r,))
    q = g.act(h, "tanh", "q")
    scores = g.gain(g.contract(q, q, d, "scores"), "temperature", ())
    p = g.softmax(scores, "weights", mask="none")
    kv = g.dim("kv", slots=1, base_size=2)
    v = g.expand(g.linear(x, (kv, d), "values"), (r, d), "heads", new=())
    merged = g.linear(g.attend(p, v, "attend"), d, "merge")
    derivation, rules = _render(g, _route(g, merged, d))
    tail, = eps_selections(derivation, ADAM)["expert"]
    assert PAIRED_FEATURES in tail.under
    data = export_rules(derivation, rules, optimizer=ADAM, run=RUN, base_sizes=dict(depth=1, seq=1, slots=8))
    restored = load_rules(json.loads(json.dumps(data))).rules["expert"]
    restored_tail, = (p.tail for p in restored.past_crossover if p.tail is not None)
    assert PAIRED_FEATURES in restored_tail.under
    assert rules["shared"].step_positions == rules["block"].step_positions == {"batch", "seq"}
    with pytest.raises(DerivationError, match=r"step move along \['seq'\]"):
        _decay(rules, TRAINER, seq=2, slots=1)
    assert _decay(rules, (40, 20), seq=2, slots=1) == RUN.weight_decay
    assert all(PAIRED_FEATURES in rule.assumes for rule in rules.values() if rule.step_positions is not None)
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


@pytest.mark.parametrize("paired", [False, True])
def test_identity_cannot_supply_a_token_budget(paired):
    g = Graph()
    r, d = g.dim("rows", slots=1), g.dim("d")
    table = _table(g, r, d)
    h = g.linear(table, d, "W", over=(d,))
    if paired:
        p = g.softmax(g.contract(h, h, d, "scores"), "p", mask="none")
        h = g.attend(p, h, "same")
    derivation, rules = _render(g, g.linear(h, d, "merge"))
    for ratio, rows in ((1, 12), (0.25, 3)):
        shape = Shape(dict(rows=12, one=1, d=4, out=2), dict(slots=ratio, depth=1), {"stream": 1})
        model = GraphModel(g, derivation, rules, shape)
        logits, tape = model(torch.zeros(2, 1, dtype=torch.long), record=True, retain_grad=True)
        if paired:
            torch.testing.assert_close(tape["same"][0], tape["W"][0])
        logits[0].sum().backward()
        terms = torch.einsum("btro,btri->roi", tape["W"][0].grad, tape["table"][0])
        assert terms.shape[0] == rows and terms.flatten(1).abs().sum(1).gt(0).all()
        torch.testing.assert_close(model.params["W__0"].grad, terms.sum(0))
    with pytest.raises(DerivationError, match="horizon reading does not hold"):
        _decay(rules, (40, 160), slots=0.25)
    with pytest.raises(DerivationError, match=r"tokens per optimizer step may move along \['slots'\]"):
        _decay(rules, TRAINER, slots=0.25)
    assert rules["W"].step_positions is None


def test_projected_batch_power_is_not_one_trainer_batch():
    g = Graph()
    d = g.dim("d")
    g.linear(g.input("x", d, encoding="dense"), d, "body", uses=Mono.of(batch=1))
    g = g.along({"batch": Fraction(2)}, axis="batch")
    derivation, rules = _render(g, g.tensors["body"])
    shape = Shape(dict(d=4, out=2), dict(batch=0.5, depth=1), {"stream": 1})
    model = GraphModel(g, derivation, rules, shape)
    batch = g.batch.count(shape.ratios, 8)
    logits, tape = model(None, inputs={"x": torch.randn(batch, 1, 4)}, record=True, retain_grad=True)
    logits[0].sum().backward()
    terms = torch.einsum("bto,bti->boi", tape["block"][0].grad, tape["stream"][0])
    assert batch == 2 and terms.flatten(1).abs().sum(1).gt(0).all()
    torch.testing.assert_close(model.params["block__0"].grad, terms.sum(0))
    assert _decay(rules, (40, 80), batch=0.5) == RUN.weight_decay
    with pytest.raises(DerivationError, match="horizon reading does not hold"):
        _decay(rules, (40, 320 // batch), batch=0.5)
    with pytest.raises(DerivationError, match=r"tokens per optimizer step may move along \['batch'\]"):
        _decay(rules, TRAINER, batch=0.5)


def _route(g, x, d, growing=False):
    experts, top = g.dim("experts", base_size=4, experts=int(growing)), g.dim("top", base_size=2)
    scores = g.act(g.linear(x, experts, "router", base_uses=128), "sigmoid", "router_scores")
    values = g.grouped(x, experts, d, "expert", base_uses=128)
    return g.route(scores, values, experts, top, "routed")


@pytest.mark.parametrize("growing", [False, True], ids=["rows-only", "growing-experts"])
def test_pooled_route_uses_run_steps_before_the_equal_local_counts_shortcut(growing):
    g = Graph()
    r, d = g.dim("rows", slots=1), g.dim("d", width=int(growing))
    table = _table(g, r, d)
    h = g.linear(table, d, "W", over=(d,))
    pool = g.feature_reduce(h, (r,), (d,), "pool", "mean", (-2,), False)
    x = g.add(g.input("x", d, encoding="dense"), pool, "sum")
    g.loss(_route(g, x, d, growing), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM)
    rules = parameterize(derivation, ADAM)
    for ratio, rows in ((1, 6), (0.5, 3)):
        shape = Shape(dict(one=1, d=4, rows=6, experts=4, top=2), dict(width=1, experts=1, slots=ratio), {})
        # The reference sums by row, autograd by flattened example/row. Keep both reductions in float64.
        model = GraphModel(g, derivation, rules, shape).double()
        inputs = {"x": torch.randn(128, 1, 4, dtype=torch.float64)}
        logits, tape = model(torch.zeros(128, 1, dtype=torch.long), inputs=inputs, record=True, retain_grad=True)
        logits[0].sum().backward()
        assert tape["expert"][0].shape == (128, 1, 4, 4)
        terms = torch.einsum("btro,btri->roi", tape["W"][0].grad, tape["table"][0])
        assert terms.shape[0] == rows and terms.flatten(1).abs().sum(1).gt(0).all()
        torch.testing.assert_close(model.params["W__0"].grad, terms.sum(0))

    restored = load_rules(export_rules(derivation, rules, optimizer=ADAM,
                                       base_sizes=dict(width=4, slots=6, experts=4))).rules

    def eps(current, steps, ratios):
        return param_groups({"expert": model.params["expert__0"]}, current, ratios, 0.01, 1e-8,
                            base_betas=(0.9, 0.99), base_steps=steps, stock=True)[0]["eps"]

    run = Run(Fraction(4), math.floor)
    for current in (rules, restored):
        past, = (p for p in current["expert"].past_crossover if p.tail is not None)
        assert not past.excludes(shape.ratios, steps=(4, 4))
        assert eps(current, (4, 4), shape.ratios) == 1e-8
        assert past.excludes(shape.ratios, steps=(4, 8))
        with pytest.raises(DerivationError, match="target build lies outside it"):
            eps(current, (4, 8), shape.ratios)
        for ratios in (shape.ratios, {**shape.ratios, "batch": 2}):
            assert past.excludes(ratios, steps=run)
            with pytest.raises(DerivationError, match="tokens per optimizer step may move along .*slots"):
                eps(current, run, ratios)


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return x + self.w(x)


class _RuntimeSequence(torch.nn.Module):
    def __init__(self, depth):
        super().__init__()
        self.embed = torch.nn.Linear(4, 4, bias=False)
        self.blocks = torch.nn.ModuleList(_Block() for _ in range(depth))
        self.head = torch.nn.Linear(4, 2, bias=False)

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


@cache
def _runtime_rules():
    traced = trace(_RuntimeSequence, lambda m: (torch.randn(2, 12, 4),), None, {"x": "BTF"},
                   axes={"depth": (1, 2)}, scale_bases={"seq": 12}, objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM, init={"blocks.0.w.weight": Mono.of(depth="-1/2")})
    return traced, d, parameterize(d, ADAM, run=RUN)


def _runtime_build(seq, restored=False):
    traced, d, rules = _runtime_rules()
    if restored:
        data = export_rules(d, rules, optimizer=ADAM, run=RUN, base_sizes=traced.bases)
        rules = load_rules(json.loads(json.dumps(data))).rules
    model = _RuntimeSequence(1).double()
    scale = {"depth": 1, "seq": seq}
    traced.apply_multipliers(model, rules, scale, factors=d.factors, derivation=d)
    traced.init_(model, rules, scale)

    def decay(steps):
        groups = traced.param_groups(model, rules, scale, RUN.lr, 1e-8, optimizer=ADAM, reference=traced.bases,
                                     base_betas=(0.9, 0.99), base_weight_decay=RUN.weight_decay,
                                     base_steps=steps, stock=True)
        return next(group["weight_decay"] for group in groups if group["name"] == "blocks.0.w.weight")

    return model, decay


def test_runtime_only_sequence_needs_both_clocks():
    traced, _, rules = _runtime_rules()
    assert traced.graph.blind_axes == {"seq"}
    clocks = {}
    for seq in (12, 3):
        model, clocks[seq] = _runtime_build(seq)
        reads = []

        def capture(module, inputs, output):
            output.retain_grad()
            reads.append((inputs[0], output))

        weight = model.blocks[0].w
        with weight.register_forward_hook(capture):
            model(torch.randn(2, seq, 4, dtype=torch.float64)).sum().backward()
        (x, y), = reads
        terms = torch.einsum("bto,bti->toi", y.grad, x)
        assert terms.shape == (seq, 4, 4) and terms.abs().sum((1, 2)).gt(0).all()
        torch.testing.assert_close(weight.weight.grad, terms.sum(0))

    for reference, target in ((clocks[12], clocks[3]), (_runtime_build(12, True)[1], _runtime_build(3, True)[1])):
        assert reference(TRAINER) == reference((40, 40)) == target((40, 40)) == RUN.weight_decay
        with pytest.raises(DerivationError, match="horizon reading does not hold"):
            target((40, 160))
        for inferred in (TRAINER, RUN.steps):
            with pytest.raises(DerivationError, match=r"tokens per optimizer step may move along \['seq'\]"):
                target(inferred)
    assert rules["blocks.0.w.weight"].step_positions is None
