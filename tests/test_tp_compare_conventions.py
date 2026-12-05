"""`tp.compare` reads the engine's exponent as what it claims at that step (step-0 forward rows: `onset.init_forward`,
"bound" rows only where it refuses; `_first_steps`: onset in the width order); a planted fault stays real."""
from tensor_engine.objectives import CROSS_ENTROPY
from dataclasses import replace
from fractions import Fraction

import pytest

from experiments.tp_engine_check import base_lr
from experiments.tp_reference import graph_of
from tensor_engine import ADAM, MUON, SGD, Graph, Mono, derive_for, limit_reference, parameterize
from tensor_engine.assumptions import LOSS_INVARIANT_PARAMETER
from tensor_engine.calculus import Assignment
from tensor_engine.model_zoo.models import readout_into_stack
from tensor_engine.onset import REFUSED_RECURRENCE, init_forward, untrained
from tensor_engine.param_geometry import both_fans_grow
from tensor_engine.tp.compare import Row, _bound_rows, init_bounds
from tests.tp_checks import assert_decided


CHEAP = {"steps": 2, "robust": 0, "virtual": 32, "sample": 128}
MLP_BASE = {"in": 8, "hidden": 16, "out": 8}
W_H1_INIT = {"W_h1": Mono.of(width=Fraction(-1))}


def bias_mlp() -> Graph:
    """x -> W_in -> relu -> W_h1 -> + b_h1 (zero init) -> relu -> W_out."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu", name="h0")
    h = g.act(g.bias(g.linear(h, n, "W_h1"), "b_h1", zero_init=True), "relu", name="h1")
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


def zeroed_branch() -> Graph:
    """The shrunk fuzz recipe (seed 38): a stream plus an exact zero of itself."""
    g = Graph()
    vocab, d, f, out = g.dim("vocab"), g.dim("d", width=1), g.dim("f", width=1), g.dim("out")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    h = g.add(h, g.zero(h, "zeroed"), "plus")
    g.loss(g.linear(g.linear(h, f, "W"), out, "W_out"), CROSS_ENTROPY)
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
    g.loss(g.linear(g.add(h, g.linear(o, d, "W_o"), "res"), vocab, "head"), CROSS_ENTROPY)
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


MUON_HIDDEN_ADAM_EDGES = Assignment([(both_fans_grow, MUON, None), (lambda _param, _geometry: True, ADAM, None)],
                                    "muon_hidden_adam_edges")


def kinds(result) -> dict:
    assert result.applicable, result.out_of_reach
    return {(r.quantity, r.name, r.step): r.kind for r in result.rows}


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_forward_downstream_of_a_zero_init_bias_is_judged_at_init(optimizer):
    """`Derivation.forward` reads b_h1 at its grown size, an upper bound at init downstream; the init-time forward (b_h1
    zero) is the limit's on every forward row."""
    d = derive_for(bias_mlp(), optimizer, init=W_H1_INIT)
    init = init_forward(d)
    assert all(init[name] != d.forward[name] for name in ("b_h1", "h1", "W_out"))
    rows = kinds(reference(d, MLP_BASE))
    assert {kind for (quantity, name, _), kind in rows.items() if quantity == "forward" and name != "x"} == {"agree"}
    # step 1's W_out update reads the forward at init (`onset.orders`), b_h1 still zero: nothing real
    assert [key for key, kind in rows.items() if kind == "real"] == []
    assert_decided(rows)


@pytest.mark.parametrize("opt", [SGD, ADAM], ids=lambda o: o.name)
def test_step_orders_read_the_forward_at_that_step(opt):
    """At step 1 the zero-init bias is zero: the readout's input is W_h1's alone (n^-1/2 at a 1/n init), so its step-1
    gradient is below the steady one. Onset's step-1 readout update is the limit's: below the steady one where the step
    grows with the gradient (SGD), the steady one where it is normalised (Adam: its eps, sized at the smallest gradient
    of the run, damps no step). No step-1..3 order is below the limit."""
    from tensor_engine.onset import orders
    from tensor_engine.tp.compare import STEP_QUANTITIES, scalar_exp

    g = bias_mlp()
    d = derive_for(g, opt, init=W_H1_INIT)
    ref = limit_reference(d, MLP_BASE, lr=base_lr(g, opt), steps=3, robust=2, virtual=32, sample=128)
    ahead = orders(d, opt)

    def step(r):
        return r.step - STEP_QUANTITIES[r.quantity][1]

    def onset_of(r):
        return scalar_exp(ahead.at(STEP_QUANTITIES[r.quantity][0], r.name, step(r)))

    out = d.params["W_out"]
    assert scalar_exp(ahead.at("grad", "W_out", 1).gradient) < scalar_exp(out.grad)
    readout = next(r for r in ref.rows if (r.quantity, r.name, r.step) == ("update", "W_out", 1))
    steady = scalar_exp(d.scales["W_out"].mu)
    assert onset_of(readout) == readout.tp
    assert readout.tp < steady if opt.sized_by_peak(out.param, out.geometry) else readout.tp == steady
    rows = [r for r in ref.rows if r.kind != "convention" and r.quantity in STEP_QUANTITIES and r.tp is not None
            and 1 <= step(r) <= 3]
    assert rows
    assert [str(r) for r in rows if onset_of(r) is None or onset_of(r) < r.tp] == []


@pytest.mark.parametrize(("planted", "row"), [({"W_in": -1}, ("forward", "h0", 0)),
                                              ({"W_h1": 1}, ("forward", "h1", 0))], ids=["smaller", "above-bound"])
def test_a_wrong_init_beside_a_zero_init_bias_stays_real(planted, row):
    d = derive_for(bias_mlp(), SGD, init=W_H1_INIT)
    assert kinds(reference(d, MLP_BASE, planted=planted))[row] == "real"


def test_a_too_small_init_downstream_of_a_zero_init_bias_is_real():
    d = derive_for(bias_mlp(), SGD, init=W_H1_INIT)
    assert kinds(reference(d, MLP_BASE, planted={"W_out": -1}))[("forward", "W_out", 0)] == "real"


def test_where_the_init_forward_is_refused_a_bounded_row_is_open():
    """Without an init forward (`onset.init_forward` refused) a row below `Derivation.forward`'s upper bound is "bound";
    one outside `init_bounds`, or larger, stays real."""
    d = derive_for(bias_mlp(), SGD, init=W_H1_INIT)
    assert init_bounds(d) == {"b_h1", "h1", "W_out"}
    rows = [Row("forward", name, 0, Fraction(0), Fraction(-1), 1.0, verdict, kind="real")
            for name, verdict in (("h1", "TP smaller"), ("h0", "TP smaller"), ("W_out", "TP LARGER"))]
    assert [r.kind for r in _bound_rows(rows, d, "refused")] == ["bound", "real", "real"]


def test_a_zero_op_is_exactly_zero_at_init_as_the_engine_predicts():
    d = derive_for(zeroed_branch(), ADAM)
    assert init_forward(d)["zeroed"] is None
    base = {"vocab": 8, "d": 16, "f": 16, "out": 8}
    rows = kinds(reference(d, base))
    assert ("forward", "zeroed", 0) not in rows     # both exactly zero
    assert [key for key, kind in rows.items() if kind == "real"] == []
    assert_decided(rows)
    planted = kinds(reference(d, base, planted={"W": Fraction(1, 2)}))
    assert planted[("forward", "W", 0)] == "real"


@pytest.mark.parametrize(("optimizer", "lr"), [(ADAM, 0.02), (SGD, 0.5)], ids=["adam", "sgd"])
def test_a_cancelled_key_bias_is_held_at_its_init_and_the_limit_agrees(optimizer, lr):
    """The loss is invariant to b_k (`onset.invariant_params`): it is untrained (`onset.untrained`), so not stepped,
    and zero at init it stays zero, its op dropped (`Derivation.unstepped`): no lr, no update rows, and the limit
    agrees on every row; a planted fault still fires."""
    g = key_bias()
    d = derive_for(g, optimizer)
    assert "b_k" in untrained(g) and "b_k" not in d.params and d.unstepped["b_k"][0] is LOSS_INVARIANT_PARAMETER
    assert parameterize(d, optimizer)["b_k"].lr is None
    base = {"vocab": 8, "d": 128, "heads": 16, "head_dim": 8}
    rows = kinds(reference(d, base, lr=lr))
    assert not any(quantity == "update" and name == "b_k" for quantity, name, _ in rows)
    assert [key for key, kind in rows.items() if kind == "real"] == []
    assert_decided(rows)
    planted = kinds(reference(d, base, lr=lr, planted={"W_v": Fraction(1, 2)}))
    assert planted[("forward", "W_v", 0)] == "real"


@pytest.mark.parametrize("param", ["W_o", "head"])
def test_a_too_small_init_downstream_of_an_untrained_zero_bias_is_real(param):
    """b_k stays zero (untrained): no stand-in growth bounds the rows after it."""
    d = derive_for(key_bias(), ADAM)
    rows = kinds(reference(d, {"vocab": 8, "d": 128, "heads": 16, "head_dim": 8}, lr=0.02, planted={param: -1}))
    assert rows[("forward", param, 0)] == "real"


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
    graph, base, base_depth = graph_of("zoo", name)
    d = derive_for(graph, SGD)
    assert late not in init_bounds(d)       # the zero-init block output is at most the stream: no bound on its start
    rows = kinds(reference(d, base, base_depth=base_depth, lr=0.5))
    assert rows[("update", late, 1)] == "onset"
    assert [key for key, kind in rows.items() if kind == "real"] == []
    assert_decided(rows)
    planted = kinds(reference(d, base, base_depth=base_depth, lr=0.5, planted={late: Fraction(-1, 2)}))
    assert planted[("forward", late, 0)] == "real"      # a zero-init block output below the stream bounds nothing


@pytest.mark.parametrize("optimizer", [ADAM, MUON, MUON_HIDDEN_ADAM_EDGES], ids=lambda o: o.name)
def test_a_stack_read_through_a_final_norm_is_compared_under_normalised_steps(optimizer):
    """No step is sized by the init-scale peak, so onset's recurrence reads none (that reading, the stream at init with
    the writers grown, has no fixed point here); step 1's forward reads the zero-init writer's requirement at its true
    zero, not at its stand-in size. The recurrence is derived (no refused attainment) and every row agrees with the
    limit or is its onset or convention."""
    d = derive_for(readout_into_stack(final_norm=True), optimizer)
    assert not any(s.name == REFUSED_RECURRENCE.name for stated in d.param_stated.values() for s in stated)
    rows = kinds(reference(d, {"a": 32, "b": 32, "f": 64, "in": 8, "out": 8}, base_depth={"mid": 2}))
    assert {step for _, _, step in rows} == {0, 1, 2}
    assert set(rows.values()) == {"agree", "onset", "convention"}


def test_a_refused_alignment_keeps_its_reason_in_the_rows_note():
    """`tp.compare` notes a row resting on the trained alignment with the orders' own statement: a refused one's
    message (`Stated.refused_by`) stays in the note."""
    from types import SimpleNamespace
    from tensor_engine.onset import TRAINED_ALIGNMENT
    from tensor_engine.tp.compare import ALIGNMENT_NOTE, _alignment_note
    refused = TRAINED_ALIGNMENT.refused_by(ValueError("the scale cap"))
    assert _alignment_note(SimpleNamespace(stated=(refused,))) == (
        f"{ALIGNMENT_NOTE} (Read so because an evaluation was refused: ValueError: the scale cap)")
    assert _alignment_note(SimpleNamespace(stated=(TRAINED_ALIGNMENT,))) == ALIGNMENT_NOTE
    with pytest.raises(ValueError, match=f"do not state '{TRAINED_ALIGNMENT.name}'"):      # never a silent plain note
        _alignment_note(SimpleNamespace(stated=()))
