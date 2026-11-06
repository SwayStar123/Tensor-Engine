"""`tp.compare` reads the engine's exponent as what it claims at that step (`init_bounds`: conventions at an exact
zero or a grown size, "bound" rows downstream; `_first_steps`: onset in the width order); a planted fault stays real."""
from dataclasses import replace
from fractions import Fraction

import pytest

from experiments.tp_engine_check import base_lr
from experiments.tp_reference import zoo
from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, limit_reference, parameterize
from tensor_engine.onset import cancelled, onset
from tensor_engine.tp.compare import DOWNSTREAM, EXACT, GROWN, init_bounds

CHEAP = {"steps": 2, "robust": 0, "virtual": 32, "sample": 128}
MLP_BASE = {"in": 8, "hidden": 16, "out": 8}
W_H1_INIT = {"W_h1": Mono.of(width=Fraction(-1))}


def bias_mlp() -> Graph:
    """x -> W_in -> relu -> W_h1 -> + b_h1 (zero init) -> relu -> W_out."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu", name="h0")
    h = g.act(g.bias(g.linear(h, n, "W_h1"), "b_h1", zero_init=True), "relu", name="h1")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def zeroed_branch() -> Graph:
    """The shrunk fuzz recipe (seed 38): a stream plus an exact zero of itself."""
    g = Graph()
    vocab, d, f, out = g.dim("vocab"), g.dim("d", width=1), g.dim("f", width=1), g.dim("out")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    h = g.add(h, g.zero(h, "zeroed"), "plus")
    g.loss(g.linear(g.linear(h, f, "W"), out, "W_out"))
    return g


def key_bias() -> Graph:
    """q . (k + b_k): softmax ignores the shift q . b_k, so b_k's gradient is exactly zero (`onset.cancelled`)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    q = g.linear(h, (heads, head_dim), "W_q")
    k = g.bias(g.linear(h, (heads, head_dim), "W_k"), "b_k")
    v = g.linear(h, (heads, head_dim), "W_v")
    s = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.reshape(g.attend(g.softmax(s, "probs"), v, "attn"), (d,), "merge")
    g.loss(g.linear(g.add(h, g.linear(o, d, "W_o"), "res"), vocab, "head"))
    return g


def reference(d, base, *, planted: dict | None = None, base_depth=None, lr=None):
    """`limit_reference` of ``d``, its rules' init scales shifted by ``planted``'s width exponents (a fault)."""
    optimizer = d.row_steps[0]
    rules = parameterize(d, optimizer)
    for name, shift in (planted or {}).items():
        rules[name] = replace(rules[name], init_std=rules[name].init_std + Mono.of(width=Fraction(shift)))
    lr = base_lr(d.graph, optimizer) if lr is None else lr
    steps = 1 if planted else CHEAP["steps"]       # a fault's one step, before it grows the logits ("LIMIT DIVERGES")
    return limit_reference(d, base, lr=lr, rules=rules, base_depth=base_depth, **{**CHEAP, "steps": steps})


def kinds(result) -> dict:
    assert result.applicable, result.out_of_reach
    return {(r.quantity, r.name, r.step): r.kind for r in result.rows}


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_forward_downstream_of_a_zero_init_bias_is_checked_from_above(optimizer):
    d = derive_for(bias_mlp(), optimizer, init=W_H1_INIT)
    assert init_bounds(d) == {"b_h1": GROWN, "h1": DOWNSTREAM, "W_out": DOWNSTREAM}
    rows = kinds(reference(d, MLP_BASE))
    # TP reads b_h1 below its grown size (a convention), h1 and W_out below the engine's bound (open)
    assert ("forward", "b_h1", 0) not in rows
    assert rows[("forward", "h1", 0)] == rows[("forward", "W_out", 0)] == "bound"
    # step 1's W_out update reads the forward at init (`onset.orders`), b_h1 still zero: nothing real
    assert [key for key, kind in rows.items() if kind == "real"] == []


@pytest.mark.parametrize("opt", [SGD, ADAM], ids=lambda o: o.name)
def test_step_orders_read_the_forward_at_that_step(opt):
    """At step 1 the zero-init bias is zero: the readout's input is W_h1's alone (n^-1/2 at a 1/n init), so onset's
    step-1 readout update is the limit's, below the steady one, and no step-1..3 order is below the limit."""
    from tensor_engine.onset import orders
    from tensor_engine.tp.compare import scalar_exp

    g = bias_mlp()
    d = derive_for(g, opt, init=W_H1_INIT)
    ref = limit_reference(d, MLP_BASE, lr=base_lr(g, opt), steps=3, robust=2, virtual=32, sample=128)
    ahead = orders(d, opt)

    def step(r):
        return r.step + 1 if r.quantity == "grad" else r.step

    def onset_of(r):
        quantity = r.quantity if r.quantity != "grad" else "grad" if r.name in g.params else "tensor_grad"
        return scalar_exp(ahead.at(quantity, r.name, step(r)))

    readout = next(r for r in ref.rows if (r.quantity, r.name, r.step) == ("update", "W_out", 1))
    assert onset_of(readout) == readout.tp < scalar_exp(d.scales["W_out"].mu)
    rows = [r for r in ref.rows if r.quantity != "forward" and r.tp is not None and 1 <= step(r) <= 3]
    assert rows
    assert [str(r) for r in rows if onset_of(r) is None or onset_of(r) < r.tp] == []


@pytest.mark.parametrize(("planted", "row"), [({"W_in": -1}, ("forward", "h0", 0)),
                                              ({"W_h1": 1}, ("forward", "h1", 0))], ids=["smaller", "above-bound"])
def test_a_wrong_init_beside_a_zero_init_bias_stays_real(planted, row):
    d = derive_for(bias_mlp(), SGD, init=W_H1_INIT)
    assert kinds(reference(d, MLP_BASE, planted=planted))[row] == "real"


def test_a_too_small_init_below_a_bound_is_open_and_shows_in_the_gradients():
    d = derive_for(bias_mlp(), SGD, init=W_H1_INIT)
    rows = kinds(reference(d, MLP_BASE, planted={"W_out": -1}))
    assert rows[("forward", "W_out", 0)] == "bound"
    assert rows[("grad", "h1", 0)] == "real"


def test_a_zero_op_is_exactly_zero_at_init_as_the_engine_predicts():
    d = derive_for(zeroed_branch(), ADAM)
    assert init_bounds(d) == {"zeroed": EXACT, "plus": DOWNSTREAM, "W": DOWNSTREAM, "W_out": DOWNSTREAM}
    base = {"vocab": 8, "d": 16, "f": 16, "out": 8}
    rows = kinds(reference(d, base))
    assert {name for quantity, name, _ in rows if quantity == "forward"} == {"embed", "plus", "W", "W_out"}
    assert [key for key, kind in rows.items() if kind == "real"] == []
    planted = kinds(reference(d, base, planted={"W": Fraction(1, 2)}))
    assert planted[("forward", "W", 0)] == "real"


def test_a_cancelled_key_bias_is_zero_at_every_step_as_the_engine_predicts():
    g = key_bias()
    d = derive_for(g, ADAM)
    assert "b_k" in cancelled(g) and onset(g, [], strict=False).update["b_k"] is None
    base = {"vocab": 8, "d": 128, "heads": 16, "head_dim": 8}
    rows = kinds(reference(d, base, lr=0.02))
    assert rows[("update", "b_k", 1)] == rows[("update", "b_k", 2)] == "onset"
    assert [key for key, kind in rows.items() if kind == "real"] == []
    planted = kinds(reference(d, base, lr=0.02, planted={"W_v": Fraction(1, 2)}))
    assert planted[("forward", "W_v", 0)] == "real"


def test_a_cancelled_key_bias_without_a_stated_cancellation_stays_real():
    """SGD's update is linear in the gradient, so no cancellation is stated (`solve`): the steady r^0 is a claim."""
    d = derive_for(key_bias(), SGD)
    rows = kinds(reference(d, {"vocab": 8, "d": 128, "heads": 16, "head_dim": 8}, lr=0.5))
    assert rows[("update", "b_k", 1)] == "real"


def test_saturation_at_step_zero_is_a_real_row():
    """Queries planted r^1/2 too large saturate the softmax at init: no state, one "LIMIT SATURATES" row."""
    d = derive_for(key_bias(), ADAM)
    rows = reference(d, {"vocab": 8, "d": 128, "heads": 16, "head_dim": 8}, lr=0.02,
                     planted={"W_q": Fraction(1, 2)}).rows
    assert [(r.quantity, r.name, r.step) for r in rows if r.kind == "real"] == [("limit", "saturation", 0)]
    assert rows[-1].verdict.startswith("LIMIT SATURATES")


@pytest.mark.parametrize(("name", "late"), [("readout_into_stack", "mid.up"), ("two_stage_stack", "b.up")])
def test_an_update_before_its_width_onset_is_onset(name, late):
    """The update's first step is exactly zero; from step 2 it has its steady width order (another depth order)."""
    build, base, base_depth = zoo()[name]
    d = derive_for(build(), SGD)
    assert late not in init_bounds(d)       # the zero-init block output is at most the stream: no bound on its start
    rows = kinds(reference(d, base, base_depth=base_depth, lr=0.5))
    assert rows[("update", late, 1)] == "onset"
    assert [key for key, kind in rows.items() if kind == "real"] == []
    planted = kinds(reference(d, base, base_depth=base_depth, lr=0.5, planted={late: Fraction(-1, 2)}))
    assert planted[("forward", late, 0)] == "real"      # a zero-init block output below the stream bounds nothing
