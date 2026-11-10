"""Forward non-cancellation (`noncancellation.forward_innovation`): a plain sum one of whose operands is W z for a fresh
Gaussian W the rest of the sum is independent of drops `correlated operands do not cancel` at that sum, coefficients
unchanged; operands reading W (h + (u - h), u - u), a tied, zero-init or pretrained W stay stated. Executed through
`GraphModel`."""
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, measurable, noncancellation, provenance
from tensor_engine.exponents import ONE, Mono
from tensor_engine.model_zoo import models as M
from tensor_engine.parameterization import parameterize
from tensor_engine.torch_model import GraphModel, Shape

NONCANCELLING = "correlated operands do not cancel"
SIZES = {"in": 6, "d": 64, "out": 3}


def fresh_sum(variant: str = "fresh") -> Graph:
    """s = W_b h + h, h = tanh(W_in x) (both read W_in at the same coordinates). ``variant``: "through", s = W_b h +
    (u - W_b h) with u = W_u h / width; "negated", s = W_b h - W_b h; "tied", W_b also read by a second readout of an
    independent input; "zero" / "pretrained": W_b so initialised."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    h = g.act(g.linear(x, d, "W_in"), "tanh")
    u = g.linear(h, d, "W_b", zero_init=variant == "zero")
    if variant == "through":
        small = g.scale(g.linear(h, d, "W_u"), Mono.of(width=-1), "small")
        s = g.add(u, g.add(small, g.scale(u, ONE, "minus_u", base_factor=-1.0), "diff"), "s")
    elif variant == "negated":
        s = g.add(u, g.scale(u, ONE, "minus_u", base_factor=-1.0), "s")
    else:
        s = g.add(u, h, "s")
    if variant == "tied":
        g.loss(g.linear(g.input("x2", d, encoding="dense"), d, "W_b2", shared="W_b"))
    if variant == "pretrained":
        g.freeze("W_b", pretrained=True)
    g.loss(g.linear(s, g.dim("out"), "head"))
    return g


def named(d) -> str | None:
    """The ops `correlated operands do not cancel` names, or None where it is not stated."""
    found = next((s for s in d.stated if s.name == NONCANCELLING), None)
    return None if found is None else found.statement.split(":", 1)[0]


def certificates(g: Graph) -> dict:
    return {c.op: c.certificate for c in provenance.correlated_operands(g)[0]}


def test_a_fresh_matrix_certifies_the_sum_and_only_its_statement_moves(monkeypatch):
    g = fresh_sum()
    certified = derive_for(g, ADAM)
    with monkeypatch.context() as patch:
        patch.setattr(noncancellation, "forward_innovation", lambda *args: None)
        plain = derive_for(g, ADAM)
    assert named(plain) == "s" and named(certified) is None
    assert certificates(g)["s"].kind == "forward innovation"
    assert {s.name for s in plain.stated} - {s.name for s in certified.stated} == {NONCANCELLING}
    assert certified.params == plain.params
    rules, plain_rules = parameterize(certified, ADAM), parameterize(plain, ADAM)
    assert {k: replace(r, assumes=()) for k, r in rules.items()} == {
        k: replace(r, assumes=()) for k, r in plain_rules.items()}


def test_hourglass_skip_is_certified():
    """The grid's hourglass: split = W_split m added to h, m read through other matrices, h independent of W_split."""
    assert certificates(M.hourglass())["skip"].kind == "forward innovation"
    assert named(derive_for(M.hourglass(), ADAM)) is None


@pytest.mark.parametrize("variant", ["negated", "tied", "pretrained"])
def test_outside_the_guard_stays_stated(variant):
    """u - u (the sibling reads W_b), a tied W_b, a pretrained W_b: no certificate, the statement names s."""
    g = fresh_sum(variant)
    assert certificates(g)["s"] is None
    assert named(derive_for(g, ADAM)) == "s"


def test_a_sibling_reading_the_matrix_is_refused_only_there():
    """h + (u - h): the outer sum's sibling reads W_b (refused, stated); the inner u - W_b h is no plain matrix output
    (both operands scaled), refused too."""
    g = fresh_sum("through")
    found = certificates(g)
    assert found["s"] is None and found["diff"] is None
    assert named(derive_for(g, ADAM)) == "diff, s"


def test_a_zero_init_matrix_is_no_innovation():
    g = fresh_sum("zero")
    op = g.tensors["s"].producer
    assert noncancellation.forward_innovation(op, (0, 1), measurable.analyse(g)) is None


def executed(variant: str, width: int, seeds) -> list[tuple[float, float, float]]:
    """Per seed at init: (|s|^2, |a|^2, |b|^2), a and b the sum s's operands, executed by `GraphModel`."""
    g = fresh_sum(variant)
    d = derive_for(g, ADAM)
    rules, out = parameterize(d, ADAM), []
    a, b = (t.name for t in g.tensors["s"].producer.inputs)
    for seed in seeds:
        torch.manual_seed(seed)
        model = GraphModel(g, d, rules, Shape(SIZES, {"width": width}, {}))
        with torch.no_grad():
            _, recorded = model(None, record=True, inputs={"x": torch.randn(4, 8, 6)})
        out.append(tuple(float(recorded[n][0].square().sum()) for n in ("s", a, b)))
    return out


# Summed over seeds, |s|^2 / (|a|^2 + |b|^2) = 1 + c, c of mean 0 and sd <~ 2.4 (rows x seeds)^-1/2
# (`forward_innovation`). Calibration (held-out seeds 1000-1191, 32 pools of 6): c's sd 0.022 at width 1 (max |c|
# 0.049), 0.010 at 4, 0.006 at 16: the margin is 3 sigma of the narrowest
SEEDS, MARGIN = range(6), 0.07


@pytest.mark.parametrize("width", [1, 4, 16])
def test_the_executed_certified_sum_does_not_cancel(width):
    parts = executed("fresh", width, SEEDS)
    assert abs(sum(s for s, _, _ in parts) / sum(a + b for _, a, b in parts) - 1) <= MARGIN


def test_executed_controls_cancel():
    """Outside the guard the operands do cancel: u - u is 0; h + (u - h) = u falls as width^-2 below the operands
    (held-out seeds 1000-1049: |s|^2 / max at least 0.43 at width 1, at most 0.0042 at 16)."""
    assert all(s == 0 and a > 0 for s, a, _ in executed("negated", 4, SEEDS))
    narrow, wide = ([s / max(a, b) for s, a, b in executed("through", w, SEEDS)] for w in (1, 16))
    assert max(wide) < min(narrow) / 64
