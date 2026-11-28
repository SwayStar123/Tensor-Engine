"""`Derivation.unsound`: the quantities an evaluation past a violated rule requirement leaves without a bound."""
import math
from fractions import Fraction

import numpy as np
import pytest

from dataclasses import replace

from tensor_engine import ADAM, Graph, Mono, parameterize
from tensor_engine.assumptions import GradientScale
from tensor_engine.exponents import ONE
from tensor_engine.rules import ParamScales
from tensor_engine.rules import Assumptions
from tensor_engine.solve import _EvalContext, Violation, derive_for, evaluate
from tensor_engine.validate import Executed, _checks, compare, earliest_on, gradient_reading

n = Mono.of
OUTGROWN = ("violated: branches of res1 summed over depth stay within the stream's scale at init (scale L^(1/2))")


def outgrown_stream(factor=Mono(), later=n(depth=-1), eps=0.0):
    """embed -> stream; res1 adds an O(1) branch at ``factor`` over L blocks (1: outgrowing the stream, SP's residual),
    res2 one at factor ``later`` (L^-1); a final norm and head. The norms at ``eps`` (0: exactly scale-free)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=n(depth=1))
    a = g.residual(h, g.linear(g.norm(h, "ln1", gain=False, eps=eps), d, "W1"), "res1", scale=factor)
    b = g.residual(a, g.linear(g.norm(a, "ln2", gain=False, eps=eps), d, "W2"), "res2", scale=later)
    g.loss(g.linear(g.norm(b, "ln_f", gain=False, eps=eps), vocab, "head"))

    def scales(sigma, mu):
        return ParamScales(n(width=sigma), n(width=mu), n(width=mu))
    return g, {"embed": scales(0, 0), "W1": scales("-1/2", -1), "W2": scales("-1/2", -1), "head": scales(-1, -1)}


STREAM_FORWARD = ("stream", "res1", "res2")
CHANGES = ("stream", "ln1", "W1", "res1", "ln2", "W2", "res2", "ln_f", "head")


def test_a_branch_outgrowing_the_stream_leaves_what_rests_on_its_dropped_term_unsound():
    """The violation is res1's forward rule's; the stream's forward (every op on it: the stream at a typical layer) rests
    on it, the norms' do not (invariant to their input's scale), and every change downstream of the stream or on it
    does (the embedding's, upstream, does not)."""
    g, scales = outgrown_stream()
    d = evaluate(g, scales)
    violation = Violation("res1", "forward", OUTGROWN, n(depth="1/2"))
    assert OUTGROWN in d.issues
    forward_and_change = {key: rests for key, rests in d.unsound.items() if key[0] in ("forward", "delta")}
    assert forward_and_change == {
        **{("forward", name): (violation,) for name in STREAM_FORWARD},
        **{("delta", name): (violation,) for name in CHANGES}}


def test_the_gradients_and_parameter_rows_rest_on_the_scales_their_backward_pass_reads():
    """Trained activations (the default): every gradient on or upstream of the stream rests on it (the embedding's
    input too), and so does every parameter's row, the head's through the final norm's change. At init the activations
    are forward scales only: the final norm's forward is invariant to the stream, so the head, and the gradient the
    head sends back to the final norm, rest on nothing."""
    g, scales = outgrown_stream()
    violation = Violation("res1", "forward", OUTGROWN, n(depth="1/2"))
    trained = evaluate(g, scales)
    assert trained.assumptions.gradient_scale == GradientScale.TRAINING
    init = evaluate(g, scales, replace(trained.assumptions, gradient_scale=GradientScale.INIT))
    for d, grads, params in ((trained, ("tokens", "embed", "stream", "ln1", "W1", "res1", "ln2", "W2", "res2", "ln_f"),
                              ("embed", "W1", "W2", "head")),
                             (init, ("tokens", "embed", "stream", "ln1", "W1", "res1", "ln2", "W2", "res2"),
                              ("embed", "W1", "W2"))):
        rows = {key: rests for key, rests in d.unsound.items() if key[0] in ("grad", "param")}
        assert rows == {**{("grad", name): (violation,) for name in grads},
                        **{("param", name): (violation,) for name in params}}


def test_a_norm_is_invariant_to_its_input_forward_violation_but_its_change_rests_on_it():
    """ln1 reads res1's input, the stream: at eps 0 its forward is untouched by the stream's violation, its change is
    not. A floored norm is scale-free only under a statement, so its forward rests on it too (`solve._scale_free`)."""
    d = evaluate(*outgrown_stream())
    assert ("forward", "ln1") not in d.unsound and ("delta", "ln1") in d.unsound
    assert ("forward", "ln_f") not in d.unsound and ("delta", "ln_f") in d.unsound
    floored = evaluate(*outgrown_stream(eps=1e-6))
    assert {("forward", "ln1"), ("forward", "ln_f")} <= floored.unsound.keys()


def test_a_violation_on_a_later_stream_op_reaches_the_earlier_ones_through_membership():
    """res2's branch outgrows the stream while res1's is bounded: res1 and the stream's start, earlier on the stream,
    rest on it; the embedding's change, upstream of the stream, does not."""
    d = evaluate(*outgrown_stream(n(depth=-1), later=Mono()))
    violation = Violation("res2", "forward", OUTGROWN.replace("res1", "res2"), n(depth="1/2"))
    assert violation.issue in d.issues
    assert {key: rests for key, rests in d.unsound.items() if key[0] in ("forward", "delta")} == {
        **{("forward", name): (violation,) for name in STREAM_FORWARD},
        **{("delta", name): (violation,) for name in CHANGES}}


def test_a_bounded_branch_leaves_nothing_unsound():
    d = evaluate(*outgrown_stream(n(depth=-1)))
    assert d.issues == [] and d.unsound == {}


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
    assert d.unsound == {
        **{("delta", name): (violation,) for name in ("phi", "head")},
        # trained activations: the head reads phi's change, so the gradients behind phi and the head's row rest on it
        **{("grad", name): (violation,) for name in ("tokens", "embed", "W", "phi")},
        **{("param", name): (violation,) for name in ("embed", "W", "head")}}


def test_a_violation_is_unsound_only_along_the_rays_it_fails_on():
    d = evaluate(*outgrown_stream())
    assert d.unsound_along({"depth": Fraction(1)}) == d.unsound
    assert d.unsound_along({"width": Fraction(1)}) == {}


def test_a_stream_members_violation_is_unsound_along_its_streams_depth_too():
    """A width excess on a stream op (every layer's row) also fails where the stream's depth grows; one off the stream
    fails only where its excess grows."""
    on, off = (Violation(name, "forward", f"violated: {name}", n(width="1/2")) for name in ("res2", "W2"))
    d = replace(evaluate(*outgrown_stream(n(depth=-1))), unsound={("forward", "res2"): (on,), ("delta", "W2"): (off,)})
    assert d.unsound_along({"depth": Fraction(1)}) == {("forward", "res2"): (on,)}
    assert d.unsound_along({"width": Fraction(1)}) == d.unsound


@pytest.mark.parametrize("key", [("delta", "head"), ("grad", "embed")])
def test_conformance_reports_an_exponent_unsound_along_its_axis_undetermined(key):
    g, scales = outgrown_stream()
    d = evaluate(g, scales)
    data = {ratio: {key: [float(ratio)]} for ratio in (1, 2, 4)}    # one seed each
    (check,) = compare(g, d, "depth", (1, 2, 4), data)    # one seed
    assert (check.quantity, check.name) == key and math.isnan(check.engine)
    assert check.undetermined.startswith("its derived exponent rests on rule requirements violated along depth, so "
                                         "bounds nothing")
    # the violation holds along depth only
    (check,) = compare(g, d, "width", (1, 2, 4), data)
    assert (check.quantity, check.name) == key and check.undetermined is None


def test_conformance_reports_a_parameter_row_resting_on_a_violation_undetermined():
    g, scales = outgrown_stream()
    d = evaluate(g, scales)
    data = {ratio: {("param", "W1"): [float(ratio)]} for ratio in (1, 2, 4)}
    earliest = earliest_on(gradient_reading(d, d.assumptions.gradient_scale, True)[0], "depth", (1, 2, 4))
    executed = Executed(tuple(np.log([1.0, 2.0, 4.0])), None, True, earliest=earliest)
    (check,) = _checks(g, d, parameterize(derive_for(g, ADAM), ADAM), "depth", (1, 2, 4), data,
                       d.assumptions.gradient_scale, executed, step=1)
    assert check.name == "W1" and check.undetermined.startswith("its derived exponent rests on rule requirements "
                                                                "violated along depth")


def test_attribution_returns_to_the_enclosing_rule():
    g, scales = outgrown_stream()
    ctx = _EvalContext(g, Assumptions(), {})
    outer, inner = g.ops[0], g.ops[1]
    with ctx.rule(outer, "forward"):
        with ctx.rule(inner, "delta"):
            ctx.require_le(n(depth=1), ONE, "inner")
        ctx.require_le(n(depth=1), ONE, "outer")
    ctx.require_le(n(depth=1), ONE, "unattributed")
    assert [(v.tensor, v.quantity) for v in ctx.violations] == [
        (inner.output.name, "delta"), (outer.output.name, "forward")]
    assert len(ctx.issues) == 3 and ctx.reading is None


def test_compare_refuses_a_parameter_row_without_the_rules():
    g, scales = outgrown_stream()
    d = evaluate(g, scales)
    data = {ratio: {("param", "W1"): [float(ratio)]} for ratio in (1, 2, 4)}
    with pytest.raises(ValueError, match="need the rules' multipliers"):
        compare(g, d, "width", (1, 2, 4), data)


def test_checks_handle_dead_parameters_without_crashing():
    """Dead trainable parameters (unreached by the loss, or with a structurally zero gradient behind stop_gradient):
    zero measurements skip via onset on the source graph, and nonzero measurements refuse with ValueError instead of
    crashing with KeyError or TypeError."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.input("tokens", vocab)
    h = g.linear(x, d, "W_live")
    g.linear(h, d, "W_unreached")                          # dropped from d.graph (does not reach loss)
    cut = g.stop_gradient(g.linear(x, d, "W_cut"), "sg")   # kept as trainable=False with grad=None
    g.loss(g.linear(g.add(h, cut, "sum"), vocab, "head"))

    derivation = derive_for(g, ADAM)
    rules = parameterize(derivation, ADAM)
    assert {"W_unreached", "W_cut"} <= set(derivation.unstepped)
    assert "W_unreached" not in derivation.graph.params and derivation.params["W_cut"].grad is None

    ratios = (1, 2, 4)
    earliest = earliest_on(gradient_reading(derivation, derivation.assumptions.gradient_scale, True)[0],
                           "width", ratios)
    executed = Executed(tuple(np.log([1.0, 2.0, 4.0])), ADAM, True, earliest=earliest)
    zeros = {ratio: {("param", "W_unreached"): [0.0, 0.0], ("param", "W_cut"): [0.0, 0.0],
                     ("update", "W_unreached"): [0.0, 0.0], ("update", "W_cut"): [0.0, 0.0]} for ratio in ratios}
    for graph_arg in (derivation.graph, g):
        assert _checks(graph_arg, derivation, rules, "width", ratios, zeros,
                       derivation.assumptions.gradient_scale, executed, step=1) == []

    for key in (("param", "W_cut"), ("param", "W_unreached"), ("init", "W_unreached"), ("own", "W_cut")):
        nonzero = {ratio: {key: [1.0, 1.0]} for ratio in ratios}
        with pytest.raises(ValueError, match="no exponent to compare with"):
            _checks(derivation.graph, derivation, rules, "width", ratios, nonzero,
                    derivation.assumptions.gradient_scale, executed, step=1)
    for name in ("W_cut", "W_unreached"):
        nonzero = {ratio: {("update", name): [1.0, 1.0]} for ratio in ratios}
        with pytest.raises(ValueError, match="no first step to compare with"):
            _checks(derivation.graph, derivation, rules, "width", ratios, nonzero,
                    derivation.assumptions.gradient_scale, executed, step=1)
