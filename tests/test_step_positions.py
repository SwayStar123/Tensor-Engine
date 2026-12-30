"""The run's gradient positions, including rows not present in the input."""
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, DerivationError, Graph, Mono, derive_for, parameterize
from tensor_engine.decay_reading import DecayRun
from tensor_engine.primitives.route import Run
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_model import GraphModel, Shape


def test_latent_rows_reach_the_decay_of_a_block_after_pooling():
    """A lookup with one id is a learned table shared by the batch. W acts on every row."""
    g = Graph()
    rows, d = g.dim("rows", slots=1), g.dim("d")
    h = g.linear(g.input("id", g.dim("one", base_size=1)), (rows, d), "table")
    h = g.linear(h, d, "W", over=(d,))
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
    terms = torch.einsum("btro,btri->btroi", record["W"][0].grad, record["table"][0])
    assert terms.shape[:3] == (2, 1, 3) and terms.abs().sum((-1, -2)).gt(0).all()
    torch.testing.assert_close(model.params["W__0"].grad, terms.sum((0, 1, 2)))

    def decay(steps):
        return param_groups({"block": model.params["block__0"]}, rules, dict(slots=2, depth=1),
                            run.lr, 1e-8, base_betas=(0.9, 0.99), base_weight_decay=run.weight_decay,
                            base_steps=steps, stock=True)[0]["weight_decay"]

    assert decay((40, 20)) == run.weight_decay
    with pytest.raises(DerivationError, match=r"tokens per optimizer step .*move along \['slots'\]"):
        decay(Run(Fraction(40), math.floor))
    assert rules["W"].step_positions == rules["block"].step_positions == {"batch", "slots"}


@pytest.mark.parametrize("case", ["append", "prepend", "registers", "cross", "position", "heads"])
def test_rows_of_a_shared_projection_and_feature_copies(case):
    g = Graph()
    d = g.dim("d")
    rows = g.dim("r", **({} if case == "registers" else {"slots": 1}))
    if case == "position":
        ids = g.input("ids", rows, encoding="position_index")
        table = g.linear(ids, d, "table", uses=rows.size)
        h = g.add(g.input("x", d, encoding="dense"), table, "sum")
    elif case == "heads":
        h = g.linear(g.input("x", d, encoding="dense"), (rows, d), "project")
        h = g.gain(h, "gain", (d,))
        h = g.linear(h, d, "merge")
    else:
        z = g.linear(g.input("id", g.dim("one", base_size=1)), (rows, d), "table")
        if case == "cross":
            x = g.input("x", d, encoding="dense")
            kv = g.expand(x, (rows, d), "kv", new=(0,))
            scores = g.contract(z, kv, d, "scores")
            h = g.attend(g.softmax(scores, "weights", mask="none"), kv, "attend")
        else:
            x = g.input("x", (g.dim("data"), d), encoding="dense")
            parts = [x, z] if case == "append" else [z, x]
            rows = g.dim("joined", **dict(rows.size.powers))
            h = g.concat(parts, (rows, d), "join")
        h = g.linear(h, d, "W", over=(d,))
        h = g.linear(h, d, "reduce")
    g.loss(g.linear(h, g.dim("out"), "V"))
    rules = parameterize(derive_for(g, ADAM), ADAM)
    expected = {"batch"} if case in ("registers", "heads") else {"batch", "slots"}
    assert rules["V"].step_positions == expected
