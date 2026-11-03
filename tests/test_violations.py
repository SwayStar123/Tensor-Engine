"""`Derivation.unsound`: the quantities an evaluation past a violated rule requirement leaves without a bound."""
from fractions import Fraction

import pytest

from tensor_engine import Graph, Mono
from tensor_engine.exponents import ONE
from tensor_engine.rules import ParamScales
from tensor_engine.solve import Violation, evaluate
from tensor_engine.validate import compare

n = Mono.of
OUTGROWN = ("violated: branches of res1 summed over depth stay within the stream's scale at init (scale L^(1/2))")


def outgrown_stream(factor=Mono()):
    """embed -> stream; res1 adds an O(1) branch at ``factor`` over L blocks (1: outgrowing the stream, SP's residual),
    res2 one at factor L^-1; a final norm and head."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=n(depth=1))
    a = g.residual(h, g.linear(g.norm(h, "ln1", gain=False), d, "W1"), "res1", scale=factor)
    b = g.residual(a, g.linear(g.norm(a, "ln2", gain=False), d, "W2"), "res2", scale=n(depth=-1))
    g.loss(g.linear(g.norm(b, "ln_f", gain=False), vocab, "head"))

    def scales(sigma, mu):
        return ParamScales(n(width=sigma), n(width=mu), n(width=mu))
    return g, {"embed": scales(0, 0), "W1": scales("-1/2", -1), "W2": scales("-1/2", -1), "head": scales(-1, -1)}


def test_a_branch_outgrowing_the_stream_leaves_what_rests_on_its_dropped_term_unsound():
    """The violation is res1's forward rule's; the stream's forward (every op on it: the stream at a typical layer) rests
    on it, the norms' do not (invariant to their input's scale), and every change downstream of the stream or on it
    does (the embedding's, upstream, does not)."""
    g, scales = outgrown_stream()
    d = evaluate(g, scales)
    violation = Violation("res1", "forward", OUTGROWN, n(depth="1/2"))
    assert OUTGROWN in d.issues
    assert d.unsound == {
        **{("forward", name): (violation,) for name in ("stream", "res1", "res2")},
        **{("delta", name): (violation,) for name in ("stream", "ln1", "W1", "res1", "ln2", "W2", "res2", "ln_f",
                                                      "head")}}


def test_a_bounded_branch_leaves_nothing_unsound():
    d = evaluate(*outgrown_stream(n(depth=-1)))
    assert not any(issue.startswith("violated: branches") for issue in d.issues) and d.unsound == {}


def test_a_change_rule_violation_leaves_forward_scales_sound():
    """tanh's change rule needs an O(1) input change (W's is n): its change and the head's rest on it, no forward scale
    does, and the model's own "changes by O(1)" checks are desiderata, not rule requirements."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    g.loss(g.linear(g.act(g.linear(x, d, "W"), "tanh", "phi"), vocab, "head"))
    scales = {"embed": ParamScales(ONE, ONE, ONE), "W": ParamScales(n(width="-1/2"), ONE, ONE),
              "head": ParamScales(n(width=-1), n(width=-1), n(width=-1))}
    violation = Violation("phi", "delta", "violated: input change of act phi must be O(1) (scale n)", n(width=1))
    d = evaluate(g, scales)
    assert "violated: W changes by O(1) per step (shared) (scale n)" in d.issues
    assert d.unsound == {("delta", "phi"): (violation,), ("delta", "head"): (violation,)}


def test_a_violation_is_unsound_only_along_the_rays_it_fails_on():
    d = evaluate(*outgrown_stream())
    assert d.unsound_along({"depth": Fraction(1)}) == d.unsound
    assert d.unsound_along({"width": Fraction(1)}) == {}


def test_conformance_refuses_to_compare_an_exponent_unsound_along_its_axis():
    g, scales = outgrown_stream()
    d = evaluate(g, scales)
    data = {ratio: {("delta", "head"): float(ratio)} for ratio in (1, 2, 4)}
    with pytest.raises(ValueError, match="delta head: the derivation's exponent rests on rule requirements violated "
                                         "along depth"):
        compare(g, d, "depth", (1, 2, 4), data)
    (check,) = compare(g, d, "width", (1, 2, 4), data)       # the violation holds along width
    assert (check.quantity, check.name) == ("delta", "head")
