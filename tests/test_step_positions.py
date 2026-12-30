"""The run's gradient positions, including rows not present in the input."""
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, DerivationError, Graph, Mono, core, derive_for, parameterize
from tensor_engine.decay_reading import DecayRun
from tensor_engine.param_geometry import step_positions
from tensor_engine.primitives.route import Run, executed_steps
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_model import GraphModel, Shape


@pytest.mark.parametrize("matrix", [True, False], ids=["projection", "gain"])
def test_latent_rows_reach_the_decay_of_a_block_after_pooling(matrix):
    """A lookup with one id is a learned table shared by the batch. W acts on every row."""
    g = Graph()
    rows, d = g.dim("rows", slots=1), g.dim("d")
    h = g.linear(g.input("id", g.dim("one", base_size=1)), (rows, d), "table")
    h = g.linear(h, d, "W", over=(d,)) if matrix else g.gain(h, "W", (d,))
    h = g.feature_reduce(h, (rows,), (d,), "pool", "mean", (-2,), False)
    s = g.stream(h, "stream", depth=Mono.of(depth=1))
    h = g.residual(s, g.linear(g.norm(s, "norm", gain=False, eps=0), d, "block"), "res", scale=Mono.of(depth="-1/2"))
    g.loss(g.linear(g.norm(h, "final", gain=False, eps=0), g.dim("out"), "V"))
    run = DecayRun(1e-2, 0.1, 40)
    derivation = derive_for(g, ADAM)
    rules = parameterize(derivation, ADAM, run=run)
    shape = Shape(dict(rows=3, d=4, one=1, out=2), dict(slots=1, depth=1), {"stream": 1})
    model = GraphModel(g, derivation, rules, shape)
    logits, record = model(torch.zeros(2, 1, dtype=torch.long), record=True, retain_grad=True)
    logits[0].sum().backward()
    x, dy = record["table"][0], record["W"][0].grad
    terms = torch.einsum("btro,btri->btroi", dy, x) if matrix else dy * x
    assert terms.shape[:3] == (2, 1, 3) and terms.flatten(3).abs().sum(-1).gt(0).all()
    torch.testing.assert_close(model.params["W__0"].grad, terms.sum((0, 1, 2)))

    def decay(steps):
        return param_groups({"block": model.params["block__0"]}, rules, dict(slots=2, depth=1),
                            run.lr, 1e-8, base_betas=(0.9, 0.99), base_weight_decay=run.weight_decay,
                            base_steps=steps, stock=True)[0]["weight_decay"]

    assert decay((40, 20)) == run.weight_decay
    with pytest.raises(DerivationError, match=r"tokens per optimizer step may move along \['slots'\]"):
        decay(Run(Fraction(40), math.floor))
    assert rules["W"].step_positions is None and rules["block"].step_positions is None


@pytest.mark.parametrize("case", ["append", "registers", "cross", "expanded", "position"])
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
        x = g.input("x", d if case == "expanded" else (n, d), encoding="dense")
        z = g.linear(g.input("id", g.dim("one", base_size=1)), (r, d), "table")
        if case == "expanded":
            kv = g.expand(x, (r, d), "shared", new=(0,))
            scores = g.contract(z, kv, d, "scores")
            h = g.attend(g.softmax(scores, "weights", mask="none"), kv, "attend")
        elif case == "cross":
            # Q K^T with r queries against n data keys; softmax over n, then sum the data values.
            q = g.reshape(z, (d, r), "q", order=(0, 1, 3, 2))
            k = g.reshape(x, (d, n), "k", order=(0, 1, 3, 2))
            p = g.feature_softmax(g.mix(q, k, d, "scores"), n, "weights")
            h = g.mix(g.reshape(p, (n, r), "p", order=(0, 1, 3, 2)), x, n, "attend")
        else:
            parts = [x, z] if case == "append" else [z, x]
            h = g.concat(parts, (g.dim("joined", **dict(r.size.powers)), d), "join")
    g.loss(g.linear(h, g.dim("out"), "V", over=(d,)))
    positions = step_positions(g)
    moved = executed_steps({}, {"slots": 2}, Run(Fraction(40), math.floor), positions)
    if case == "registers":
        assert positions == {"batch"} and moved == (40, 40)
    elif case == "position":
        assert positions == {"batch", "slots"} and "step move along ['slots']" in moved
    else:
        assert positions is None and "step may move along ['slots']" in moved
        monkeypatch.setattr(core, "_LIB", None)
        assert step_positions(g) is None


def test_only_linked_heads_are_features_of_a_shared_projection(monkeypatch):
    """Two equal axes, but only the first indexes heads. An unrelated repeat of it has no such witness."""
    g = Graph()
    r, d = g.dim("r", slots=1), g.dim("d")
    x = g.input("x", d, encoding="dense")
    h = g.linear(x, (r, r), "project")
    h = g.linear(h, d, "shared", over=(r,))
    g.loss(g.contract(h, h, d, "scores"))
    positions = step_positions(g)
    assert positions == {"batch"}
    assert executed_steps({}, {"slots": 2}, Run(Fraction(40), math.floor), positions) == (40, 40)
    with monkeypatch.context() as off:
        off.setattr(core, "_LIB", None)
        assert step_positions(g) is None
    other = g.linear(x, (r, d), "other")
    g.loss(g.linear(other, d, "untyped", over=(d,)))
    assert step_positions(g) is None
