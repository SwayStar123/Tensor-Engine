"""Dominance-aware gradient attainment (`solve.gradient_attainment`): a gradient counts as attained only where its
attained part (`Derivation.grad_parts`) dominates the rest on the whole cone, not wherever some attained path reaches
it (`solve.unattained_gradients`, the solve's structural pre-pass)."""
from __future__ import annotations

import pytest

from tensor_engine import ADAM, Graph, Mono, derive_for
from tensor_engine.assumptions import (Assumptions, GradientScale, attained_part_uncancelled,
                                       one_sided_gradient_coefficients)
from tensor_engine.bounds import UPPER, bounds
from tensor_engine.exponents import ONE
from tensor_engine.solve import gradient_attainment, unattained_gradients
from tests.test_regimes import _cut_input_1_of_mul


def _gated() -> Graph:
    """b = W_b x reaches the loss through prod = a * b, the mul's input 1 (cut: an unattained edge), and through
    gated = b * s, input 0 (attained); W_s's own gradient passes the cut input 1 of gated."""
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.input("x", fixed)
    a, b, s = g.linear(x, width, "W_a"), g.linear(x, width, "W_b"), g.linear(x, width, "W_s")
    g.loss(g.linear(g.add(g.mul(a, b, "prod"), g.mul(b, s, "gated"), "sum"), fixed, "W_out"))
    return g


@pytest.mark.parametrize("small", ["W_s", None, "W_a"])
def test_a_gradient_is_attained_only_where_its_attained_part_dominates(monkeypatch, small):
    """W_b's gradient is the attained path's g * s and the cut path's g * a: its attained part exceeds its rest by the
    gates' forward ratio s / a, read at init (`GradientScale.INIT`, so the gates do not grow). The structural pre-pass
    reads W_b attained in every case (one attained path suffices). With W_s initialised a width below W_a the cut path
    strictly dominates: W_b's gradient is weak (before, it was read attained), so its eps and the update the solve read
    as attained are stated one-sided and nothing rests on non-cancellation. With equal gates the parts tie: the attained
    part is a lower bound if the rest does not cancel it, stated on W_b. With W_a small the rest is strictly below:
    attained, stated nowhere. W_s (behind gated's cut input) is weak throughout, with no attained part."""
    _cut_input_1_of_mul(monkeypatch)
    init = {} if small is None else {small: Mono.of(width=-1)}
    d = derive_for(_gated(), ADAM, Assumptions(gradient_scale=GradientScale.INIT), init=init)
    zero = {name for name, p in d.graph.params.items() if p.zero_init}
    assert unattained_gradients(d.graph, d.assumptions, zero)[0] == {"W_s"}
    gate = d.forward["W_s"] - d.forward["W_a"]     # the gates s and a are the linears' outputs
    attained, rest = d.grad_parts["param", "W_b"]
    assert attained - rest == gate and d.params["W_b"].grad == attained.max(rest)
    assert d.grad_parts["param", "W_s"] == (None, d.params["W_s"].grad)
    weak, tied = gradient_attainment(d)
    kind = "weak" if not ONE.le(gate) else "tied" if gate == ONE else "attained"
    assert kind == {"W_s": "weak", None: "tied", "W_a": "attained"}[small]
    assert (("param", "W_b") in weak, ("param", "W_b") in tied) == (kind == "weak", kind == "tied")
    assert ("param", "W_s") in weak
    readers = {"W_s": ("eps",)} | ({"W_b": ("eps", "update")} if kind == "weak" else {})
    (one_sided,) = [s for s in d.stated if s.name == "one-sided gradient coefficients"]
    assert one_sided == one_sided_gradient_coefficients(readers)
    assert (one_sided in d.param_stated["W_b"]) == (kind == "weak")
    uncancelled = [s for s in d.stated if s.name == "attained part not cancelled"]
    if kind == "tied":
        assert uncancelled == [attained_part_uncancelled(
            ["W_b's gradient (its update and the coefficients read from it)"])]
        assert uncancelled[0] in d.param_stated["W_b"]
    else:
        assert uncancelled == []
    found = bounds(d, d, "width", False)
    assert (found[("param", "W_b")].side == UPPER) if kind == "weak" else ("param", "W_b") not in found
    assert found[("param", "W_s")].side == UPPER
