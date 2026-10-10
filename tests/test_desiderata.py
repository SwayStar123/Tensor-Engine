"""The desiderata the solver enforces beyond stability (`Assumptions.desiderata`, `solve.Desideratum`): nondegenerate reads
(a complete nonlinear input stays Theta(1) during training) and non-lazy tensors (`Derivation.lazy`
empty). They are lower bounds on a max of terms, so each is a disjunction over the terms; the solver binds them where the
pure upstream-first order violates one, by case split, and keeps a solution only if it satisfies them exactly."""
import copy
from fractions import Fraction
from unittest import mock

import pytest

from tensor_engine import ADAM, SGD, Assumptions, Graph, Mono, derive_for, solve
from tensor_engine.solve import evaluate
from tensor_engine.assumptions import DESIDERATA, STATED_DESIDERATA, Coherence
from tensor_engine.exponents import ONE, Affine, Var
from tensor_engine.rules import ParamScales
from tensor_engine.lp import SearchCertificate, SearchNode, verify as verify_certificate
from tests.models import attention_block, deep_transformer, mlp, prenorm_tanh_stack, transformer

F = Fraction
OFF = Assumptions(desiderata=())


def _same_rules(a, b) -> bool:
    return (a.factors == b.factors and all((r.sigma, r.mu) == (b.params[k].sigma, b.params[k].mu)
                                           for k, r in a.params.items()))


def test_the_assumption_is_validated_and_ordered_by_priority():
    assert Assumptions().desiderata == DESIDERATA == ("non_lazy", "nondegenerate")
    assert Assumptions(desiderata=("nondegenerate", "non_lazy")).desiderata == DESIDERATA
    assert Assumptions(desiderata=()).desiderata == ()
    with pytest.raises(ValueError):
        Assumptions(desiderata=("fast",))


@pytest.mark.parametrize("graph, kwargs", [
    (lambda: mlp(), {}), (lambda: mlp(act="tanh"), {}),
    (lambda: deep_transformer(), {"init_independent_of": ("depth",)}),
    (lambda: deep_transformer(stream="normalized"), {"init_independent_of": ("depth",)}),
    (lambda: transformer(), {}), (lambda: attention_block("scaled"), {})])
def test_a_derivation_the_order_already_satisfies_is_unchanged(graph, kwargs):
    """Where the order makes every desideratum hold exactly (or the desiderata cannot hold), the rules are the pure order's:
    the solver never moves a satisfied axis. (The golden behaviour dump has the same check on every graph of it.)"""
    on, off = derive_for(graph(), ADAM, **kwargs), derive_for(graph(), ADAM, OFF, **kwargs)
    assert _same_rules(on, off) and on.enforced == ()


def test_a_derived_parameterization_is_non_lazy_and_nondegenerate():
    d = derive_for(deep_transformer(), ADAM, init_independent_of=("depth",))
    assert d.unmet() == {} and d.lazy() == {} and d.degenerate() == {}
    assert d.reads == ("scores", "W_up") and {s.name for s in d.stated} >= {"non-lazy tensors", "nondegenerate reads"}
    assert all(STATED_DESIDERATA[f] not in derive_for(deep_transformer(), ADAM, OFF, init_independent_of=("depth",)).stated
               for f in DESIDERATA)


def test_reads_are_found_from_the_rules_not_from_names():
    """A tensor an op's rule requires to be O(1) is read through a saturating function: the pre-activation of a bounded
    activation (not a relu's), the scores of a softmax."""
    assert derive_for(mlp(act="relu"), ADAM).reads == ()
    assert derive_for(mlp(act="tanh"), ADAM).reads == ("b_in", "b_h1")
    assert derive_for(attention_block("scaled"), ADAM).reads == ("scores",)


def test_nondegeneracy_removes_the_gauge_a_bounded_activation_breaks():
    """A relu MLP's hidden scales are a gauge (homogeneous); after a tanh the pre-activation's scale is pinned to Theta(1):
    no pivot, every objective determined. Without the desideratum the LP cannot see the nonlinearity and the gauge is
    there for tanh as for relu."""
    relu = derive_for(mlp(act="relu"), ADAM).uniqueness().solves[0]
    tanh = derive_for(mlp(act="tanh"), ADAM).uniqueness().solves[0]
    assert len(relu.pivots) == 2 and tanh.pivots == [] and len(tanh.determined) == len(tanh.lp.order)
    assert len(derive_for(mlp(act="tanh"), ADAM, OFF).uniqueness().solves[0].pivots) == 2


def test_an_evaluated_parameterization_reports_degenerate_reads():
    """The audit of a hand-written parameterization: pre-activations that vanish with width are reported."""
    g = mlp(depth=2, biases=False, act="tanh")
    scales = {name: ParamScales(sigma=-p.fan_in / 2 - Mono.of(width=1), mu=Mono()) for name, p in g.params.items()}
    d = evaluate(g, scales)
    assert d.degenerate() == {"h1": Mono.of(width=1)}
    assert derive_for(g, ADAM).degenerate() == {}


def test_derive_reports_a_nonlinearity_linearised_by_a_fixed_scale():
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.linear(g.input("x", fixed), width, "W_in")
    small = g.scale(x, Mono.of(width=-1), "small")
    h = g.act(small, "gelu", "gelu")
    g.loss(g.linear(h, fixed, "W_out"))

    d = derive_for(g, ADAM)

    assert d.forward["small"] == Mono.of(width=-1)
    assert d.issues == [
        "degenerate: input small of act gelu vanishes along width (exponent -1); "
        "its rule assumes Theta(1) input"
    ]


def test_nonlinearity_scale_audit_uses_the_primitive_rule():
    def scaled(act):
        g = Graph()
        fixed, width = g.dim("fixed"), g.dim("width", width=1, depth=1)
        x = g.scale(g.input("x", width), Mono.of(width=-1, depth=1), "scaled")
        h = g.act(x, act, "activation")
        g.loss(g.linear(h, fixed, "readout"))
        return g

    bounded_graph = scaled("gelu")
    homogeneous_graph = scaled("relu")
    scale = ParamScales(-bounded_graph.params["readout"].fan_in / 2, ONE)
    bounded = evaluate(bounded_graph, {"readout": scale})
    homogeneous = evaluate(homogeneous_graph, {"readout": scale})

    assert [issue for issue in bounded.issues if issue.startswith("degenerate:")] == [
        "degenerate: input scaled of act activation diverges along depth (exponent 1); "
        "its rule assumes Theta(1) input",
        "degenerate: input scaled of act activation vanishes along width (exponent -1); "
        "its rule assumes Theta(1) input",
    ]
    assert not any(issue.startswith("degenerate:") for issue in homogeneous.issues)


def test_pool_audits_logits_after_adding_its_bias():
    g = Graph()
    width = g.dim("width", width=1)
    block = g.dim("block")
    values = g.input("values", width)
    logits = g.scale(g.input("logits", width), Mono.of(width=-1), "small_logits")
    pooled = g.pool(values, logits, block, "pooled", zero_init=False)
    g.loss(pooled)

    d = evaluate(g, {"pooled_bias": ParamScales(ONE, ONE)})

    assert d.forward["small_logits"] == Mono.of(width=-1)
    assert d.issues == []
    assert d.degenerate() == {}
    assert d.unmet() == {}
    assert not solve._violates(d, d.reads, d.exempt, d.assumptions, {"width": Fraction(1)})


@pytest.mark.parametrize("kind", ["pool", "sink_softmax"])
@pytest.mark.parametrize("grown", [ONE, Mono.of(width=1)])
def test_frozen_pretrained_softmax_logits_include_the_grown_part(kind, grown):
    g = Graph()
    width = g.dim("width", width=1)
    logits = g.scale(g.input("logits", width), Mono.of(width=-1), "small_logits")
    if kind == "pool":
        output = g.pool(g.input("values", width), logits, g.dim("block"), "nonlinear", zero_init=False)
        parameter = "nonlinear_bias"
    else:
        output = g.sink_softmax(logits, "nonlinear", keys=ONE, zero_init=False)
        parameter = "nonlinear_sink"
    g.loss(output)
    g.freeze(parameter, pretrained=True)

    d = evaluate(g, {parameter: ParamScales(Mono.of(width=-1), None, grown)})

    if grown == ONE:
        assert d.issues == []
        assert d.degenerate() == {}
        assert d.unmet() == {}
        assert not solve._violates(d, d.reads, d.exempt, d.assumptions, {"width": Fraction(1)})
    else:
        alternatives = Mono.of(width=1)
        assert d.degenerate() == {"nonlinear": alternatives}
        assert d.unmet() == {"nondegenerate": {"nonlinear": alternatives}}
        assert solve._violates(d, d.reads, d.exempt, d.assumptions, {"width": Fraction(1)})


def test_pool_projects_each_complete_input_term_before_taking_its_maximum():
    g = Graph()
    width = g.dim("width", width=1, depth=1)
    block = g.dim("block")
    values = g.input("values", width)
    logits = g.scale(g.input("logits", width), Mono.of(width=-1), "small_logits")
    pooled = g.pool(values, logits, block, "pooled", zero_init=False)
    g.loss(pooled)
    g.freeze("pooled_bias", pretrained=True)

    d = evaluate(g, {"pooled_bias": ParamScales(Mono.of(depth=-1), None, Mono.of(depth=-1))})

    alternatives = (Mono.of(width=-1), Mono.of(depth=-1))
    assert d.issues == [
        "degenerate: input of pool pooled is not Theta(1) on every coupled scaling ray "
        "(alternatives: n^-1, L^-1); its rule assumes Theta(1) input"
    ]
    assert d.degenerate() == {"pooled": alternatives}
    assert d.unmet() == {"nondegenerate": {"pooled": alternatives}}
    assert solve._violates(d, d.reads, d.exempt, d.assumptions,
                           {"width": Fraction(1), "depth": Fraction(1)})


def test_nonlinear_requirement_identity_does_not_depend_on_shared_monomials():
    def run(copy_bias_scale):
        g = Graph()
        width = g.dim("width", width=1, depth=1)
        values = g.input("values", width)
        logits = g.norm(values, "norm")
        g.freeze("norm", pretrained=True)
        pooled = g.pool(values, logits, g.dim("block"), "pooled", zero_init=False)
        g.loss(pooled)
        g.freeze("pooled_bias", pretrained=True)

        grown = Mono.of(depth=-1)
        bias = Mono.of(depth=-1) if copy_bias_scale else grown
        scales = {
            "norm": ParamScales(Mono.of(width=-1), None, grown),
            "pooled_bias": ParamScales(bias, None, bias),
        }
        return evaluate(g, scales)

    shared, copied = run(False), run(True)
    assert shared.nonlinear_requirements == copied.nonlinear_requirements
    assert shared.requirement_issues == copied.requirement_issues
    assert shared.degenerate() == copied.degenerate() == {
        "pooled": (Mono.of(width=-1), Mono.of(depth=-1))
    }
    rays = ({"width": F(1)}, {"depth": F(1)}, {"width": F(1), "depth": F(1)})
    assert [solve._violates(shared, shared.reads, shared.exempt, shared.assumptions, ray) for ray in rays] == [
        solve._violates(copied, copied.reads, copied.exempt, copied.assumptions, ray) for ray in rays
    ] == [False, False, True]


def test_nonlinearity_projects_contributions_through_an_upstream_sum():
    g = Graph()
    width = g.dim("width", width=1, depth=1)
    x = g.input("x", width)
    summed = g.add(g.scale(x, Mono.of(width=-1), "small_width"),
                   g.scale(x, Mono.of(depth=-1), "small_depth"), "summed")
    activated = g.act(summed, "gelu", "activated")
    g.loss(activated)

    d = evaluate(g, {})

    alternatives = (Mono.of(width=-1), Mono.of(depth=-1))
    assert d.issues == [
        "degenerate: input of act activated is not Theta(1) on every coupled scaling ray "
        "(alternatives: n^-1, L^-1); its rule assumes Theta(1) input"
    ]
    assert d.degenerate() == {"activated": alternatives}
    assert d.unmet() == {"nondegenerate": {"activated": alternatives}}
    assert solve._violates(d, d.reads, d.exempt, d.assumptions,
                           {"width": Fraction(1), "depth": Fraction(1)})


@pytest.mark.parametrize("intermediate", [
    "reshape", "expand", "concat", "stop_gradient", "stream", "depth_stack", "keymask",
    "identity", "relu", "mul", "gain",
])
def test_nonlinearity_keeps_alternatives_through_homogeneous_ops(intermediate):
    g = Graph()
    width = g.dim("width", width=1, depth=1)
    x = g.input("x", width)
    value = g.add(g.scale(x, Mono.of(width=-1), "small_width"),
                  g.scale(x, Mono.of(depth=-1), "small_depth"), "summed")
    scales = {}
    if intermediate == "reshape":
        value = g.reshape(value, (width,), "intermediate")
    elif intermediate == "expand":
        value = g.expand(value, (g.dim("copies"), width), "intermediate")
    elif intermediate == "concat":
        value = g.concat([value, value], (width,), "intermediate", along="positions")
    elif intermediate == "stream":
        value = g.stream(value, "intermediate", depth=ONE)
    elif intermediate in ("stop_gradient", "depth_stack"):
        value = getattr(g, intermediate)(value, "intermediate")
    elif intermediate == "keymask":
        value = g.keymask(value, "intermediate", mode="window", count=1)
    elif intermediate in ("identity", "relu"):
        value = g.act(value, intermediate, "intermediate")
    elif intermediate == "mul":
        value = g.mul(value, g.input("factor", width), "intermediate")
    else:
        value = g.gain(value, "intermediate", ())
        scales["intermediate"] = ParamScales(ONE, ONE)
    activated = g.act(value, "gelu", "activated")
    g.loss(activated)

    d = evaluate(g, scales)

    alternatives = (Mono.of(width=-1), Mono.of(depth=-1))
    assert d.issues == [
        "degenerate: input of act activated is not Theta(1) on every coupled scaling ray "
        "(alternatives: n^-1, L^-1); its rule assumes Theta(1) input"
    ]
    assert d.degenerate() == {"activated": alternatives}
    assert d.unmet() == {"nondegenerate": {"activated": alternatives}}
    assert solve._violates(d, d.reads, d.exempt, d.assumptions,
                           {"width": Fraction(1), "depth": Fraction(1)})


@pytest.mark.parametrize("kind", ["pool", "sink_softmax"])
@pytest.mark.parametrize("case", ["trainable", "frozen", "zero_init"])
def test_softmax_parameter_training_contributions_are_named(kind, case):
    g = Graph()
    width = g.dim("width", width=1)
    logits = g.scale(g.input("logits", width), Mono.of(width=-1), "small_logits")
    if kind == "pool":
        output = g.pool(g.input("values", width), logits, g.dim("block"), "nonlinear",
                        zero_init=case == "zero_init")
        parameter = "nonlinear_bias"
    else:
        output = g.sink_softmax(logits, "nonlinear", keys=ONE, zero_init=case == "zero_init")
        parameter = "nonlinear_sink"
    g.loss(output)
    if case == "frozen":
        g.freeze(parameter)
    scales = ParamScales(None if case == "zero_init" else Mono.of(width=-1),
                         None if case == "frozen" else ONE)

    d = evaluate(g, {parameter: scales})
    requirement = next(r for r in d.nonlinear_requirements if r.output == "nonlinear")

    if case == "frozen":
        assert d.degenerate() == {"nonlinear": Mono.of(width=-1)}
        assert requirement.contributions == (f"{parameter} init",)
    else:
        assert d.degenerate() == {}
        expected = ((f"{parameter} grown", f"{parameter} update") if case == "zero_init" else
                    (f"{parameter} init", f"{parameter} grown", f"{parameter} update"))
        assert requirement.contributions == expected


@pytest.mark.parametrize("primitive", ["linear", "norm"])
def test_frozen_pretrained_parameter_contributions_reach_nonlinearity(primitive):
    g = Graph()
    fixed = g.dim("fixed")
    x = g.input("x", fixed)
    if primitive == "linear":
        value = g.linear(x, fixed, "parameter")
    else:
        value = g.norm(x, "parameter")
    activated = g.act(value, "gelu", "activated")
    g.loss(activated)
    g.freeze("parameter", pretrained=True)

    alternatives = (Mono.of(width=-1), Mono.of(depth=-1))
    d = evaluate(g, {"parameter": ParamScales(alternatives[0], None, alternatives[1])})

    assert d.degenerate() == {"activated": alternatives}
    assert d.unmet() == {"nondegenerate": {"activated": alternatives}}
    assert solve._violates(d, d.reads, d.exempt, d.assumptions,
                           {"width": Fraction(1), "depth": Fraction(1)})


@pytest.mark.parametrize("grown", [ONE, Mono.of(width=1)])
def test_frozen_pretrained_bias_alternatives_include_the_grown_part(grown):
    g = Graph()
    width = g.dim("width", width=1)
    small = g.scale(g.input("x", width), Mono.of(width=-1), "small")
    biased = g.bias(small, "bias", zero_init=False)
    activated = g.act(biased, "gelu", "activated")
    g.loss(activated)
    g.freeze("bias", pretrained=True)

    d = evaluate(g, {"bias": ParamScales(Mono.of(width=-1), None, grown)})

    assert d.forward["bias"] == grown
    if grown == ONE:
        assert d.issues == []
        assert d.degenerate() == {}
        assert d.unmet() == {}
    else:
        alternatives = Mono.of(width=1)
        assert d.degenerate() == {"activated": alternatives}
        assert d.unmet() == {"nondegenerate": {"activated": alternatives}}
        assert solve._violates(d, d.reads, d.exempt, d.assumptions, {"width": Fraction(1)})


def test_divergent_alternative_with_constant_is_rejected_everywhere():
    g = Graph()
    width = g.dim("width", width=1)
    block = g.dim("block")
    values = g.input("values", width)
    logits = g.scale(g.input("logits", width), Mono.of(width=1), "large_logits")
    pooled = g.pool(values, logits, block, "pooled", zero_init=False)
    g.loss(pooled)

    d = evaluate(g, {"pooled_bias": ParamScales(ONE, ONE)})

    alternatives = Mono.of(width=1)
    assert d.requirement_issues == (
        "degenerate: input of pool pooled diverges along width (exponent 1); "
        "its rule assumes Theta(1) input",
    )
    assert d.degenerate() == {"pooled": alternatives}
    assert d.unmet() == {"nondegenerate": {"pooled": alternatives}}
    assert d.nonlinear_violations() == {("pool", "pooled", "input", (alternatives,))}
    assert solve._violates(d, d.reads, d.exempt, d.assumptions, {"width": Fraction(1)})


def test_distinct_complete_inputs_do_not_overwrite_each_other():
    g = Graph()
    width = g.dim("width", width=1)
    block = g.dim("block")
    values = g.input("values", width)
    logits = g.input("logits", width)
    p1 = g.pool(values, g.scale(logits, Mono.of(width=-1), "small1"), block, "p1", bias=False)
    p2 = g.pool(values, g.scale(logits, Mono.of(width=-2), "small2"), block, "p2", bias=False)
    g.loss(g.add(p1, p2, "combined"))

    d = evaluate(g, {})

    expected = {"p1": Mono.of(width=-1), "p2": Mono.of(width=-2)}
    assert d.degenerate() == expected
    assert d.unmet() == {"nondegenerate": expected}


def test_evaluate_reports_a_nonlinearity_input_that_diverges():
    g = mlp(depth=1, biases=False, act="gelu")
    scales = {name: ParamScales(Mono.of(width=1), Mono()) for name in g.params}

    d = evaluate(g, scales)

    assert d.issues == [
        "violated: W_in is O(1) at init (scale n)",
        "violated: input of act h0 must be O(1) (scale n)",
        "degenerate: input W_in of act h0 diverges along width (exponent 1); its rule assumes Theta(1) input",
        "violated: h0 is O(1) at init (scale n)",
        "violated: W_out is O(1) at init (scale n^(5/2))",
        "violated: W_out changes by O(1) per step (shared) (scale n^2)",
        "violated: W_out changes by O(1) per step (local) (scale n^2)",
    ]


def test_a_forced_laziness_is_derived_and_reported():
    """Imposing alpha = 1/2 makes every block lazy (nothing stable avoids it): the solver derives it, as before, and
    `unmet` says which desideratum fails; the derivation is the order's."""
    d = derive_for(deep_transformer(branch_scale=Mono.of(depth="-1/2")), ADAM, init_independent_of=("depth",))
    off = derive_for(deep_transformer(branch_scale=Mono.of(depth="-1/2")), ADAM, OFF, init_independent_of=("depth",))
    assert d.issues == [] and _same_rules(d, off)
    assert "depth=1, width=1" in d.unmet()["coupled"]
    assert set(d.unmet()) == {"non_lazy", "coupled"} and set(d.unmet()["non_lazy"]) >= {"W_q", "W_up", "act", "W_down", "attn"}
    assert d.unmet()["non_lazy"] == d.lazy()


def test_mup_attention_is_nondegenerate_at_training_scale():
    """muP attention logits vanish at init, but their Theta(1) change keeps softmax nonlinear during training."""
    d = derive_for(transformer(), ADAM)
    assert d.lazy() == {}
    assert d.unmet() == {}
    assert d.issues == []
    assert d.delta["scores0"] == d.delta["scores1"] == ONE
    statement = next(item.statement for item in d.stated if item == STATED_DESIDERATA["nondegenerate"])
    assert "including initialization, grown parts and training changes" in statement


def test_enforcement_changes_a_derivation_the_order_made_lazy_where_the_desiderata_can_be_met():
    """A dropout MLP with an SP-style init pinned (every matrix at 1 / sqrt(fan_in)): the pure order leaves every hidden
    layer lazy (their change falls like width^-1/2: the kernel regime); the solver finds a point where nothing is lazy
    (larger learning rates) and keeps it because it satisfies the desiderata exactly. Measured along the width
    (`tests/test_dropout.py::test_sp_init_is_lazy_under_the_pure_order_and_learns_under_the_desiderata`, 3 seeds):
    the features' relative change falls like width^-0.45 (pure) and stays at width^+0.07 (default)."""
    from tests.models import dropout_mlp
    sp = {"W_out": Mono.of(width=F(-1, 2)), "W_h1": Mono.of(width=F(-1, 2))}
    on, off = derive_for(dropout_mlp(p=0.2), ADAM, init=sp), derive_for(dropout_mlp(p=0.2), ADAM, OFF, init=sp)
    assert set(off.lazy()) >= {"W_in", "h0", "W_h1", "h1"} and on.lazy() == {} and on.enforced == ("width",)
    assert on.issues == [] and on.params["W_out"].mu == Mono.of(width=F(-1, 2)) and off.params["W_out"].mu == Mono.of(width=-1)


# ----- the case split ------------------------------------------------------------------------------------

A, B = Var("mu", "a"), Var("mu", "b")


def _row(coefs, bound):
    return Affine(Mono.of(width=-bound), tuple((v, F(c)) for v, c in coefs.items())), "row"


def _alt(coefs, bound=0):
    return _row(coefs, bound)[0]


def test_the_lexicographic_maximum_over_a_union_is_the_largest_of_the_pieces():
    """a <= 1, b <= 1 and (a <= 0 or b <= 0): the order (a, b) gives (1, 0), the order (b, a) gives (0, 1)."""
    rows = [_row({A: 1}, 1), _row({B: 1}, 1), _row({A: -1}, 5), _row({B: -1}, 5)]
    either = solve.Desideratum("non_lazy", (_alt({A: 1}), _alt({B: 1})), "one of them is 0 or less")
    got = lambda order: solve._solve_axis(rows, [A, B], order, "width", {}, (either,))
    assert got([A, B]) == {A: 1, B: 0} and got([B, A]) == {A: 0, B: 1}
    assert solve._solve_axis(rows, [A, B], [A, B], "width", {}) == {A: 1, B: 1}      # without it


def test_certified_split_chooses_verified_branch_points(monkeypatch):
    rows = [_row({A: 1}, 1), _row({B: 1}, 1), _row({A: -1}, 0), _row({B: -1}, 0)]
    either = solve.Desideratum("non_lazy", (_alt({A: 1}), _alt({B: 1})), "a <= 0 or b <= 0")
    original = solve._lexicographic_max

    def corrupted(*args, **kwargs):
        result = original(*args, **kwargs)
        if result[A] <= 1 and result[B] <= 1 and (result[A] <= 0 or result[B] <= 0):
            result[A] += F(1, 4)
        return result

    monkeypatch.setattr(solve, "_lexicographic_max", corrupted)
    certificates = []
    token = solve._solve_certificates.set(certificates)
    request_token = solve._branch_requests.set([])
    try:
        result = solve._solve_axis(rows, [A, B], [A, B], "width", {}, (either,))
        with pytest.raises(solve.CertificateValidationError, match="invalid search certificate"):
            solve._certify_branches(*solve._branch_requests.get()[0])
        assert result == {A: F(5, 4), B: F(0)}
    finally:
        solve._branch_requests.reset(request_token)
        solve._solve_certificates.reset(token)


def test_large_split_certifies_a_falsely_rejected_leaf(monkeypatch):
    rows = [_row({A: 1}, 1), _row({B: 1}, 1), _row({A: -1}, 0), _row({B: -1}, 0)]
    either = solve.Desideratum("non_lazy", (_alt({A: 1}), _alt({B: 1})), "a <= 0 or b <= 0")
    original = solve._lexicographic_max

    def falsely_reject(*args, **kwargs):
        branch_rows = args[0]
        if branch_rows and branch_rows[-1][0] == either.alternatives[1]:
            raise solve.Infeasible("mutated rejection")
        return original(*args, **kwargs)

    monkeypatch.setattr(solve, "_lexicographic_max", falsely_reject)
    certificates = []
    token = solve._solve_certificates.set(certificates)
    request_token = solve._branch_requests.set([])
    try:
        solve._solve_axis(rows, [A, B], [A, B], "width", {}, (either,) * 4)
        with pytest.raises(ValueError, match="infeasibility witness"):
            solve._certify_branches(*solve._branch_requests.get()[0])
    finally:
        solve._branch_requests.reset(request_token)
        solve._solve_certificates.reset(token)


def _two_branch_certificate():
    rows = [_row({A: 1}, 1), _row({B: 1}, 1), _row({A: -1}, 0), _row({B: -1}, 0)]
    either = solve.Desideratum("non_lazy", (_alt({A: 1}), _alt({B: 1})), "a <= 0 or b <= 0")
    certificates = []
    token = solve._solve_certificates.set(certificates)
    request_token = solve._branch_requests.set([])
    try:
        result = solve._solve_axis(rows, [A, B], [A, B], "width", {}, (either,))
        return solve._certify_branches(*solve._branch_requests.get()[0]), result
    finally:
        solve._branch_requests.reset(request_token)
        solve._solve_certificates.reset(token)


def test_search_certificate_rejects_deleted_losing_leaf_and_substituted_winner():
    certificate, _ = _two_branch_certificate()
    assert isinstance(certificate, SearchCertificate) and verify_certificate(certificate) == []
    missing = copy.deepcopy(certificate)
    missing.tree.children.pop()
    assert any("children" in problem for problem in verify_certificate(missing))
    substituted = copy.deepcopy(certificate)
    substituted.result = list(substituted.tree.children[0].leaf.point)
    assert any("certified maximum" in problem for problem in verify_certificate(substituted))


def test_search_certificate_rejects_a_collapsed_tree_that_ignores_a_disjunction():
    certificate, _ = _two_branch_certificate()
    assert verify_certificate(certificate) == []
    collapsed = copy.deepcopy(certificate)
    controls = []
    token = solve._solve_certificates.set(controls)
    try:
        solve._lexicographic_max(
            [_row({[A, B][i]: coefficient for i, coefficient in form.items()}, bound)
             for form, bound in collapsed.rows],
            [A, B], [A, B], "width", {})
    finally:
        solve._solve_certificates.reset(token)
    collapsed.tree = SearchNode(leaf=controls[0])
    assert verify_certificate(collapsed.tree.leaf, rows=collapsed.rows,
                              objectives=collapsed.objectives, pins=collapsed.pin_values) == []
    assert any("remaining disjunction" in problem for problem in verify_certificate(collapsed))


def test_search_certificate_binds_a_pinned_nonobjective_result_coordinate():
    rows = [_row({A: 1}, 1), _row({B: 1}, 1), _row({A: -1}, 0), _row({B: -1}, 0)]
    either = solve.Desideratum("non_lazy", (_alt({A: 1}), _alt({B: 1})), "a <= 0 or b <= 0")
    certificates = []
    token = solve._solve_certificates.set(certificates)
    request_token = solve._branch_requests.set([])
    try:
        result = solve._solve_axis(rows, [A, B], [A, B], "width", {B: F(0)}, (either,))
        certificate = solve._certify_branches(*solve._branch_requests.get()[0])
    finally:
        solve._branch_requests.reset(request_token)
        solve._solve_certificates.reset(token)
    assert result == {A: F(1), B: F(0)} and verify_certificate(certificate) == []
    certificate.result[1] = F(999)
    assert any("requested pin" in problem for problem in verify_certificate(certificate))


@pytest.mark.parametrize("corruption", ["value", "deletion"])
def test_branch_certification_rejects_a_pinned_result_corrupted_by_enforce(monkeypatch, corruption):
    rows = [_row({A: 1}, 1), _row({B: 1}, 7), _row({A: -1}, 0), _row({B: -1}, -7)]
    either = solve.Desideratum("non_lazy", (_alt({A: 1}), _alt({B: 1}, 7)), "a <= 0 or b <= 7")
    original = solve._enforce

    def corrupted(*args, **kwargs):
        result = original(*args, **kwargs)
        if corruption == "deletion":
            del result[B]
        else:
            result[B] = F(999)
        return result

    certificates = []
    token = solve._solve_certificates.set(certificates)
    request_token = solve._branch_requests.set([])
    try:
        assert solve._solve_axis(rows, [A, B], [A], "width", {B: F(7)}, (either,)) == {A: F(1), B: F(7)}
        assert verify_certificate(solve._certify_branches(*solve._branch_requests.get()[0])) == []
        solve._branch_requests.get().clear()
        monkeypatch.setattr(solve, "_enforce", corrupted)
        if corruption == "deletion":
            with pytest.raises(solve.CertificateValidationError, match="missing requested coordinate"):
                solve._solve_axis(rows, [A, B], [A], "width", {B: F(7)}, (either,))
            with pytest.raises(solve.CertificateValidationError, match="missing requested coordinate"):
                solve._certify_branches(*solve._branch_requests.get()[0])
            return
        assert solve._solve_axis(rows, [A, B], [A], "width", {B: F(7)}, (either,)) == {A: F(1), B: F(999)}
        with pytest.raises(solve.CertificateValidationError, match="requested pin"):
            solve._certify_branches(*solve._branch_requests.get()[0])
    finally:
        solve._branch_requests.reset(request_token)
        solve._solve_certificates.reset(token)


def test_search_certificate_rejects_deleted_infeasible_leaf():
    rows = [_row({A: 1}, 1), _row({A: -1}, 0)]
    either = solve.Desideratum("non_lazy", (_alt({A: 1}), _alt({A: -1}, -5)), "a <= 0 or a >= 5")
    certificates = []
    token = solve._solve_certificates.set(certificates)
    request_token = solve._branch_requests.set([])
    try:
        result = solve._solve_axis(rows, [A], [A], "width", {}, (either,))
        certificate = solve._certify_branches(*solve._branch_requests.get()[0])
    finally:
        solve._branch_requests.reset(request_token)
        solve._solve_certificates.reset(token)
    assert result == {A: 0} and certificate.tree.children[1].leaf.infeasible
    certificate.tree.children.pop()
    assert any("children" in problem for problem in verify_certificate(certificate))


def test_derive_rejects_a_false_enforcement_rejection(monkeypatch):
    def falsely_reject(*args, **kwargs):
        raise solve.Infeasible("mutated rejection")

    monkeypatch.setattr(solve, "_enforce", falsely_reject)
    with pytest.raises(solve.CertificateValidationError, match="rejected search contains a feasible leaf"):
        derive_for(prenorm_tanh_stack(F(1, 2)), SGD)


def test_an_alternative_that_cannot_hold_is_skipped_and_none_is_infeasible():
    rows = [_row({A: 1}, 1), _row({A: -1}, 0)]
    unattainable = solve.Desideratum("non_lazy", (_alt({A: -1}, -5), _alt({A: 1}, 0)), "a >= 5 or a <= 0")
    assert solve._solve_axis(rows, [A], [A], "width", {}, (unattainable,)) == {A: 0}
    impossible = solve.Desideratum("non_lazy", (_alt({A: -1}, -5), _alt({A: -1}, -6)), "a >= 5 or a >= 6")
    with pytest.raises(solve.Infeasible):
        solve._solve_axis(rows, [A], [A], "width", {}, (impossible,))


def test_a_single_alternative_is_a_row():
    rows = [_row({A: 1}, 1), _row({A: -1}, 5)]
    solve_with = lambda bound: solve._solve_axis(
        rows, [A], [A], "width", {}, (solve.Desideratum("non_lazy", (_alt({A: 1}, bound),), "a <= bound"),))
    assert solve_with(1) == {A: 1} and solve_with(0) == {A: 0}


@pytest.mark.parametrize("alignment, exponent", [(Coherence.DILUTED, F(-1)), (Coherence.ALIGNED, F(-1)),
                                                 (Coherence.INDEPENDENT, F(-1, 2))])
def test_the_depth_exponent_follows_from_non_laziness_and_the_stated_depth_alignment(alignment, exponent):
    """alpha = 1 is not a free choice and not a separate postulate: a block's own change is bounded by the coherent depth
    sum of the blocks' stable updates (L * own <= 1 when own updates add coherently), and non-laziness asks it to be at
    least the block's init scale, so the multiplier is at most L^-1, hence exactly L^-1. If the blocks' own changes are
    stated to add incoherently the same argument gives L^-1/2 (Complete(d)P's side of the open question): the exponent
    is the desideratum plus the stated `depth_alignment`, with no pivot and no choice left for the order."""
    a = Assumptions(depth_alignment=alignment, local_depth_alignment=alignment)
    d = derive_for(deep_transformer(), ADAM, a, init_independent_of=("depth",))
    assert d.factors["res_attn"] == d.factors["res_mlp"] == Mono.of(depth=exponent)
    assert d.unmet() == {} and d.undetermined() == []


def test_a_relaxation_the_desiderata_bound_is_not_unbounded():
    """a <= b with b free above is unbounded, but (b <= 1 or b <= 2) bounds it: the maximum of the union is 2. Only a
    union all of whose pieces are unbounded is."""
    rows = [_row({A: 1, B: -1}, 0)]
    bounded = solve.Desideratum("non_lazy", (_alt({B: 1}, 1), _alt({B: 1}, 2)), "b <= 1 or b <= 2")
    assert solve._solve_axis(rows, [A, B], [A, B], "width", {}, (bounded,)) == {A: 2, B: 2}
    with pytest.raises(solve.Unbounded):
        solve._solve_axis(rows, [A, B], [A, B], "width", {})
    away = solve.Desideratum("non_lazy", (_alt({B: -1}, 1), _alt({B: -1}, 2)), "b >= -1 or b >= -2")
    with pytest.raises(solve.Unbounded):
        solve._solve_axis(rows, [A, B], [A, B], "width", {}, (away,))


@pytest.mark.parametrize("alpha", [F(1, 2), F(3, 4), F(1)])
def test_an_imposed_alpha_below_one_moves_depth_into_the_blocks_init(alpha):
    """An imposed residual multiplier L^-alpha with alpha < 1 makes the block lazy under the pure order (its own change
    L^-alpha, its init contribution larger than the change a stable update can make). Non-laziness is met by lowering the
    block matrix's init to L^(alpha - 1): the block's output, at init and in its change, is L^-1 whatever alpha is imposed
    (CompleteP's per-block scale); alpha = 1 is untouched."""
    on = derive_for(prenorm_tanh_stack(alpha), SGD)
    off = derive_for(prenorm_tanh_stack(alpha), SGD, OFF)
    assert on.lazy() == {} and on.params["W"].sigma.get("depth") == alpha - 1
    assert (set(off.lazy()) == {"W"} and off.params["W"].sigma.get("depth") == 0) == (alpha < 1)
    assert on.enforced == (("depth",) if alpha < 1 else ())


def test_no_desideratum_is_imposed_through_a_rule_that_reads_an_unattained_claim():
    """The desiderata are lower bounds. `SINKHORN_STEP_DERIVATIVE` is an upper bound that is not attained for streams that
    are copies (`Claim.unattained`, the deviations of hyper_residual's conformance case), so none is imposed through
    the Sinkhorn op: the mixing stays lazy under mHC and its logits are not required to be Theta(1). Enforcing them
    anyway (the claim marked attained here) moves the residual multiplier to L^-3/2, and the measured stream changes
    then do not follow (`tests/test_conformance.py`, the hyper_residual case)."""
    from dataclasses import replace
    from tensor_engine.primitives import sinkhorn
    from tensor_engine.primitives.hyper_residual import conformance_graph
    d, off = derive_for(conformance_graph(), ADAM), derive_for(conformance_graph(), ADAM, OFF)
    assert _same_rules(d, off) and d.factors["res"] == Mono.of(depth=-1)
    assert "B" in d.lazy() and d.unmet() == {} and d.degenerate() == {} and d.exempt == ("B",)
    attained = replace(sinkhorn.SINKHORN_STEP_DERIVATIVE, unattained="")
    with mock.patch.object(sinkhorn, "SINKHORN_STEP_DERIVATIVE", attained):
        forced = derive_for(conformance_graph(), ADAM)
    assert forced.factors["res"] == Mono.of(depth="-3/2") and forced.lazy() == {}


def test_attainment_is_read_from_claims_not_from_primitives():
    """No primitive carries it: only claims (here one) say their bound is not attained, and the solver reads that off the
    claims a rule evaluates."""
    from tensor_engine import claims
    from tensor_engine.primitives import base
    unattained = [name for name, c in vars(claims).items() if isinstance(c, claims.Claim) and c.unattained]
    assert unattained == ["SINKHORN_STEP_DERIVATIVE"] and not hasattr(base.Primitive, "bounds_attained")


@pytest.mark.parametrize("transform", ["direct", "identity", "linear", "product"])
def test_homogeneous_propagation_keeps_every_forward_term(transform):
    g = Graph()
    x = g.scale(g.input("x", g.dim("fixed")), Mono.of(width=-1), "small")
    x = g.dropout(x, ratio=Mono.of(width=1, depth=-1), name="masked")
    scales = {}
    if transform == "identity":
        x = g.act(x, "identity", "passed")
    elif transform == "linear":
        x = g.linear(x, x.dims[0], "mapped")
        scales["mapped"] = ParamScales(ONE, None)
    elif transform == "product":
        x = g.mul(x, x, "product")
    g.loss(g.act(x, "gelu", "activated"))
    d = evaluate(g, scales)
    alternatives = ((Mono.of(width=-2), Mono.of(width=-1, depth=-1), Mono.of(depth=-2))
                    if transform == "product" else (Mono.of(width=-1), Mono.of(depth=-1)))
    assert d.issues == [
        "degenerate: input of act activated is not Theta(1) on every coupled scaling ray "
        f"(alternatives: {', '.join(map(str, alternatives))}); its rule assumes Theta(1) input"
    ]
    assert d.degenerate() == {"activated": alternatives}
    assert d.unmet() == {"nondegenerate": {"activated": alternatives}}
    assert solve._violates(d, d.reads, d.exempt, d.assumptions,
                           {"width": Fraction(1), "depth": Fraction(1)})


def test_alternative_dispatcher_uses_registered_forward_rule(monkeypatch):
    kind = "dropout"
    from types import SimpleNamespace

    from tensor_engine import primitives
    from tensor_engine.assumptions import Assumptions

    monkeypatch.setattr(primitives.PRIMITIVES[kind], "forward", lambda op, xs, p, ctx: [xs[0]])
    alternatives = (Mono.of(width=-1), Mono.of(depth=-1))
    tensor = SimpleNamespace(name="input")
    op = SimpleNamespace(kind=kind, output=SimpleNamespace(name="probe"), inputs=(tensor,), factor=ONE, param=None)
    ctx = solve._EvalContext(Assumptions(), {})

    assert solve._forward_alternatives(op, [alternatives], None, ctx) == alternatives
    monkeypatch.setattr(primitives.PRIMITIVES[kind], "forward", lambda *args: [])
    with pytest.raises(ValueError, match="dropout probe: no forward alternatives to propagate"):
        solve._forward_alternatives(op, [alternatives], None, ctx)


@pytest.mark.parametrize("kind", ["pool", "mix", "lerp", "residual"])
def test_reviewed_primitives_preserve_coupled_ray_alternatives(kind):
    g = Graph()
    fixed = g.dim("fixed")
    x = g.input("x", fixed)
    value = g.add(g.scale(x, Mono.of(width=-1), "small_width"),
                  g.scale(x, Mono.of(depth=-1), "small_depth"), "summed")
    scales = {}
    if kind == "pool":
        value = g.pool(value, g.input("logits", fixed), g.dim("block"), "probe", bias=False)
    elif kind == "mix":
        value = g.mix(g.input("weights", fixed), value, fixed, "probe")
    elif kind == "lerp":
        value = g.lerp(value, value, "probe", "weight")
        scales["weight"] = ParamScales(ONE, ONE)
    else:
        stream = g.stream(value, "stream", depth=ONE)
        value = g.residual(stream, value, "probe", scale=ONE)
    g.loss(g.act(value, "gelu", "activated"))

    d = evaluate(g, scales)
    alternatives = (Mono.of(width=-1), Mono.of(depth=-1))
    assert d.degenerate() == {"activated": alternatives}
    assert d.unmet() == {"nondegenerate": {"activated": alternatives}}
    assert d.issues == [
        "degenerate: input of act activated is not Theta(1) on every coupled scaling ray "
        "(alternatives: n^-1, L^-1); its rule assumes Theta(1) input"
    ]
    assert solve._violates(d, d.reads, d.exempt, d.assumptions,
                           {"width": Fraction(1), "depth": Fraction(1)})


def test_forward_alternative_growth_is_rejected_not_truncated():
    from types import SimpleNamespace

    from tensor_engine.assumptions import Assumptions

    tensor = SimpleNamespace(name="input")
    op = SimpleNamespace(kind="probe", output=SimpleNamespace(name="output"), inputs=(tensor,), factor=ONE)
    ctx = solve._EvalContext(Assumptions(), {})
    alternatives = tuple(Mono.of(extra=i) for i in range(solve.MAX_FORWARD_ALTERNATIVES + 1))

    with pytest.raises(ValueError, match=r"probe output: 4097 forward alternative combinations exceed the limit 4096"):
        solve._forward_alternatives(op, [alternatives], None, ctx)


@pytest.mark.parametrize("along", ["positions", "features"])
def test_concat_keeps_size_adjusted_nonlinear_alternatives(along):
    g = Graph()
    fixed = g.dim("fixed")
    growing = g.dim("growing", width=1)
    dims = (fixed,) if along == "positions" else (growing,)
    left = g.scale(g.input("left", fixed), Mono.of(width=-1), "small_width")
    right = g.scale(g.input("right", *dims), Mono.of(depth=-1), "small_depth")
    value = g.concat([left, right], dims, "joined", along=along)
    g.loss(g.act(value, "gelu", "activated"))
    d = evaluate(g, {})
    alternatives = (Mono.of(width=-1 if along == "positions" else Fraction(-3, 2)), Mono.of(depth=-1))
    assert d.issues == [
        "degenerate: input of act activated is not Theta(1) on every coupled scaling ray "
        f"(alternatives: {alternatives[0]}, {alternatives[1]}); its rule assumes Theta(1) input"
    ]
    assert d.degenerate() == {"activated": alternatives}
    assert d.unmet() == {"nondegenerate": {"activated": alternatives}}
    assert solve._violates(d, d.reads, d.exempt, d.assumptions,
                           {"width": Fraction(1), "depth": Fraction(1)})


@pytest.mark.parametrize("kind", ["residual", "depth_push"])
def test_complete_input_constraints_do_not_compare_unrelated_contributions(kind):
    g = Graph()
    x = g.input("x", g.dim("fixed"))
    value = g.add(g.scale(x, Mono.of(width=-1), "small_width"),
                  g.scale(x, Mono.of(depth=-1), "small_depth"), "value")
    if kind == "residual":
        output = g.residual(g.stream(value, "stream", depth=ONE), value, "probe", scale=ONE)
    else:
        output = g.depth_push(g.depth_stack(value, "stack", depth=ONE), value, "probe")
    g.loss(output)
    assert evaluate(g, {}).issues == []


FORWARD_CASES = [
    "linear", "bias", "act", "norm", "norm_l2", "norm_gain", "add", "gain", "lerp", "offset", "mul",
    "scale", "rope", "stream", "reshape", "expand", "concat", "contract", "softmax", "attend", "residual",
    "residual_normalized", "dropout", "delta_rule", "shortconv", "mix", "sinkhorn", "hyper_residual", "grouped",
    "route", "route_normalized", "pool", "keymask", "sink_softmax", "stop_gradient", "depth_stack", "depth_push",
    "depth_read", "depth_read_random",
]


def _primitive_forward_case(case):
    g = Graph()
    d = g.dim("feature", width=1) if case == "norm_l2" else g.dim("feature")
    r, c = (g.dim(name) for name in ("rows", "cols"))
    x, y = g.input("x", d), g.input("y", d)
    builders = {
        "linear": lambda: g.linear(x, d, "probe"),
        "bias": lambda: g.bias(x, "probe", zero_init=False),
        "act": lambda: g.act(x, "gelu", "probe"),
        "norm": lambda: g.norm(x, "probe", gain=False),
        "norm_l2": lambda: g.norm(x, "probe", gain=False, kind="l2"),
        "norm_gain": lambda: g.norm(x, "probe"),
        "add": lambda: g.add(x, y, "probe"),
        "gain": lambda: g.gain(x, "probe", (d,)),
        "lerp": lambda: g.lerp(x, y, "probe", "weight"),
        "offset": lambda: g.offset(x, "probe"),
        "mul": lambda: g.mul(x, y, "probe"),
        "scale": lambda: g.scale(x, ONE, "probe"),
        "rope": lambda: g.rope(x, "probe", d),
        "stream": lambda: g.stream(x, "probe", ONE),
        "reshape": lambda: g.reshape(x, (d,), "probe"),
        "expand": lambda: g.expand(x, (r, d), "probe"),
        "concat": lambda: g.concat([x, y], (d,), "probe", along="positions"),
        "contract": lambda: g.contract(x, y, d, "probe"),
        "softmax": lambda: g.softmax(x, "probe", keys=ONE),
        "attend": lambda: g.attend(x, y, "probe", keys=ONE),
        "residual": lambda: g.residual(g.stream(x, "start", ONE), y, "probe", scale=ONE),
        "residual_normalized": lambda: g.residual(g.stream(x, "start", ONE), y, "probe", normalized="step"),
        "dropout": lambda: g.dropout(x, name="probe"),
        "delta_rule": lambda: g.delta_rule(x, y, g.input("v", d), None, None, "probe", memory=ONE),
        "shortconv": lambda: g.shortconv(x, r, "probe"),
        "mix": lambda: g.mix(g.input("weights", r), g.input("values", (r, d)), r, "probe"),
        "sinkhorn": lambda: g.sinkhorn(g.input("logits", (r, c)), r, c, "probe"),
        "hyper_residual": lambda: g.hyper_residual(g.stream(g.input("streams", (r, d)), "start", ONE),
                                                   g.sinkhorn(g.input("mixing", (r, c)), r, c, "mixing_norm"), g.input("write", r), y,
                                                   "probe", scale=ONE),
        "grouped": lambda: g.grouped(g.input("groups", (r, d)), r, d, "probe"),
        "route": lambda: g.route(g.input("scores", r), g.input("values", (r, d)), r, ONE, "probe", normalize=False),
        "route_normalized": lambda: g.route(g.input("scores", r), g.input("values", (r, d)), r, ONE, "probe"),
        "pool": lambda: g.pool(g.input("values", (r, d)), g.input("logits", (r, d)), r, "probe", bias=False),
        "keymask": lambda: g.keymask(g.contract(x, y, d, "scores"), "probe", "window", keys=ONE, count=2),
        "sink_softmax": lambda: g.sink_softmax(x, "probe", keys=ONE, zero_init=False),
        "stop_gradient": lambda: g.stop_gradient(x, "probe"),
        "depth_stack": lambda: g.depth_stack(x, "probe"),
        "depth_push": lambda: g.depth_push(g.depth_stack(x, "stack"), y, "probe"),
        "depth_read": lambda: g.depth_read(g.depth_stack(x, "stack"), "probe"),
        "depth_read_random": lambda: g.depth_read(g.depth_stack(x, "stack"), "probe", zero_init=False),
    }
    return builders[case]().producer


@pytest.mark.parametrize("case", FORWARD_CASES)
def test_real_primitive_forward_alternatives_and_diagnostics(case):
    op = _primitive_forward_case(case)
    alternatives = (Mono.of(width=-1), Mono.of(depth=-1))
    inputs = [alternatives] + [(ONE,)] * (len(op.inputs) - 1)
    p = ParamScales(Mono.of(width=-2, depth=-2), None) if op.param else None
    expected = alternatives
    if case in {"norm", "softmax", "sinkhorn", "sink_softmax", "offset", "add", "concat"}:
        expected = (ONE,)
    elif case in {"linear", "grouped", "shortconv", "gain"}:
        expected = tuple(x + p.sigma for x in alternatives)
    elif case == "norm_l2":
        expected = (Mono.of(width=Fraction(-1, 2)),)
    elif case == "norm_gain":
        expected = (p.sigma,)
    elif case in {"residual", "depth_push", "hyper_residual"}:
        inputs[-1] = alternatives
    elif case == "residual_normalized":
        expected = (ONE,)
    elif case == "route_normalized":
        expected = (ONE,)
    elif case == "depth_read":
        p = ParamScales(None, None)
    elif case == "depth_read_random":
        p = ParamScales(ONE, None)
    elif case == "pool":
        inputs[1] = alternatives
    ctx = solve._EvalContext(Assumptions(), {})
    assert solve._forward_alternatives(op, inputs, p, ctx) == expected
    nonlinear = case in {"act", "softmax", "sinkhorn", "sink_softmax", "pool"}
    diagnostic_alternatives = alternatives
    if case == "sink_softmax":
        diagnostic_alternatives = (*alternatives, p.sigma)
    assert ctx.issues == ([
        f"degenerate: input of {op.kind} probe is not Theta(1) on every coupled scaling ray "
        f"(alternatives: {', '.join(map(str, diagnostic_alternatives))}); its rule assumes Theta(1) input"
    ] if nonlinear else [])


def test_real_forward_cases_cover_the_registry():
    from tensor_engine.primitives import KINDS

    assert {_primitive_forward_case(case).kind for case in FORWARD_CASES} == KINDS


@pytest.mark.parametrize("kind", ["residual", "depth_push", "hyper_residual"])
@pytest.mark.parametrize("branch", ["same", "smaller", "constant"])
def test_complete_forward_bounds_preserve_ray_dependence(kind, branch):
    op = _primitive_forward_case(kind)
    alternatives = (Mono.of(width=-1), Mono.of(depth=-1))
    inputs = [alternatives] + [(ONE,)] * (len(op.inputs) - 1)
    inputs[-1] = {"same": alternatives, "smaller": tuple(x * 2 for x in alternatives), "constant": (ONE,)}[branch]
    ctx = solve._EvalContext(Assumptions(), {})
    assert solve._forward_alternatives(op, inputs, None, ctx) == alternatives
    reasons = {
        "residual": "branches of probe summed over depth stay within the stream's scale at init",
        "depth_push": "probe: the pushed entry stays within the stack's entry scale",
        "hyper_residual": "writes of probe summed over depth stay within the stream's scale at init",
    }
    assert ctx.issues == ([f"violated: {reasons[kind]} (scale n)"] if branch == "constant" else [])


def test_norm_delta_with_ray_dependent_denominator_is_undetermined():
    g = Graph()
    fixed = g.dim("fixed")
    x = g.input("x", fixed)
    value = g.add(g.scale(x, Mono.of(width=-1), "small_width"),
                  g.scale(x, Mono.of(depth=-1), "small_depth"), "summed")
    value = g.bias(value, "perturbation")
    g.loss(g.norm(value, "norm", gain=False))

    d = evaluate(g, {"perturbation": ParamScales(None, Mono.of(width=-1, depth=-1))})

    assert d.delta["norm"] is None
    assert d.issues == [
        "undetermined: norm norm delta has negative dependence on an input with ray-dependent dominant terms"
    ]


@pytest.mark.parametrize("left, right, change", [
    (-1, 0, -1),       # width-only ray
    (0, -1, -1),       # depth-only ray
    (-1, -1, -2),      # coupled width = depth ray
])
def test_norm_delta_projects_each_single_ray(left, right, change):
    g = Graph()
    fixed = g.dim("fixed")
    x = g.input("x", fixed)
    value = g.add(g.scale(x, Mono.of(ray=left), "left"),
                  g.scale(x, Mono.of(ray=right), "right"), "summed")
    value = g.bias(value, "perturbation")
    g.loss(g.norm(value, "norm", gain=False))

    d = evaluate(g, {"perturbation": ParamScales(None, Mono.of(ray=change))})

    assert d.delta["norm"] == Mono.of(ray=-1)
    assert d.issues == []
