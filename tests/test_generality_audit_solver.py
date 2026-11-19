"""Generality audit 2, solver area: demonstrations of the must-fix findings (ids GA2-S-n)."""
from dataclasses import replace
from fractions import Fraction

from tensor_engine import ADAM, Graph, Mono, Propagation, derive_for, export_rules, parameterize, parts
from tensor_engine.assumptions import SAMPLED_COUPLED_RULES, Assumptions, Checked
from tensor_engine.exponents import Envelope
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.solve import evaluate_resolved


# the shares master derived for moe_block and sliced_moe (539cd1d53), as sizes at the changes the engine derives (the
# expert inputs' n^-1 in sliced_moe); the sampled-rule scenarios need them
_EXPERT_INPUT = Envelope(((Mono(), Mono.of(granularity=Fraction(-1, 2), width=Fraction(1, 2))),))
_SHARES = (("W_gate", _EXPERT_INPUT), ("W_up", _EXPERT_INPUT), ("W_router", Mono.of(granularity=Fraction(-1, 2))))


def _given(changes: dict) -> Assumptions:
    """`_SHARES` read at ``changes`` (n^0 where unlisted)."""
    at = tuple((use, changes.get(use, Mono())) for use, _ in _SHARES)
    return Assumptions(propagation=Propagation(tuple((use, share + c) for (use, share), (_, c) in zip(_SHARES, at)),
                                               derived_at=at))


MOE_SHARES = _given({})
SLICED_SHARES = _given({"W_gate": Mono.of(width=-1), "W_up": Mono.of(width=-1)})


def _at_product(d, *names: str):
    """``d`` evaluated with each mu[name] at its per-axis product (its rule along each axis alone), the rest as
    returned."""
    scales = dict(d.scales)
    for name in names:
        rule = d.params[name].mu
        product = Mono.from_dict({axis: rule.get(axis) for axis in d.graph.scaling_axes})
        scales[name] = replace(d.scales[name], mu=product, grown=product)
    return evaluate_resolved(d.graph, scales, d.assumptions, d.evaluated_factors)


def _sampled_statements(rule) -> list[str]:
    return [s.statement for s in rule.assumes if s.name == SAMPLED_COUPLED_RULES.name]


def test_a_sampled_coupled_rule_is_stated_on_its_rule():
    """The default-budget MoE derivation (shares given) sets mu[embed], mu[ln], mu[W_down] from the sampled fallback;
    each owner states it about itself, in its export too. W_up's and W_gate's gradients read mu[W_down] (they pass
    W_down): with mu[W_down] at its per-axis product their gradients differ, so they state it too, naming it."""
    d = derive_for(moe_block(), ADAM, MOE_SHARES)
    marker = "certificate-checked on the samples"
    assert all(marker in d.coupled[k].text() for k in ("mu[embed]", "mu[ln]", "mu[W_down]"))
    assert any(marker in s.statement for s in d.stated)
    rules = parameterize(d, ADAM)
    moved = _at_product(d, "W_down")
    exported = export_rules(d, rules, optimizer=ADAM, base_sizes={"experts": 8, "granularity": 2, "width": 64})
    for name in ("embed", "ln", "W_down", "W_up", "W_gate"):
        (own,) = _sampled_statements(rules[name])
        assert own.startswith(f"{name}: ")
        assert own in {item["statement"] for item in exported["parameters"][name]["rests_on"]}
    for name in ("W_up", "W_gate"):
        assert moved.params[name].grad != d.params[name].grad
        assert name in d.coupled["mu[W_down]"].owners and "mu[W_down]: composed rule" in _sampled_statements(
            rules[name])[0]
    assert all(_sampled_statements(rules[name]) == [] for name in ("ln_f", "unembed"))


def sliced_moe():
    """A MoE whose experts read one row half of a projection of the normalised input (through a width^-1 scale) and
    the stream the other half (through tanh): the slices' gradients agree at the returned rules."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    ff = g.dim("ff", width=1, granularity=-1)
    experts = g.dim("experts", base_size=MOE_BASE["experts"], experts=1, granularity=1)
    topk = g.dim("topk", base_size=MOE_BASE["topk"], granularity=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    p = g.linear(x, g.dim("d2", width=1), "W_p")
    a = g.slice(p, (d,), "a", select={0: (Fraction(0), Fraction(1, 2))})
    b = g.scale(g.slice(p, (d,), "b", select={0: (Fraction(1, 2), Fraction(1))}), Mono.of(width=-1), "small_b")
    scores = g.act(g.linear(x, experts, "W_router"), "sigmoid", "scores")
    gate = g.act(g.grouped(b, experts, ff, "W_gate"), "silu", "gate")
    y = g.grouped(g.mul(gate, g.grouped(b, experts, ff, "W_up"), "glu"), experts, d, "W_down")
    routed = g.route(scores, y, experts, topk, "routed", normalize=True)
    h = g.add(h, g.add(g.act(a, "tanh", name="ta"), routed, "moe"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def test_a_sampled_rule_read_by_a_row_block_step_is_stated():
    """W_p's gradient (training and init scale) is the same with mu[W_down] at its per-axis product, but its slices'
    are not: there its row-block step reads the smaller slice (`eps_gradients`). Its rule reads mu[W_down], so states
    it. Shares given."""
    d = derive_for(sliced_moe(), ADAM, SLICED_SHARES)
    assert d.coupled["mu[W_down]"].kind is Checked.SAMPLED
    moved = _at_product(d, "W_down")
    init = replace(d.assumptions, gradient_scale="init")
    assert moved.params["W_p"].grad == d.params["W_p"].grad
    assert (evaluate_resolved(d.graph, moved.scales, init, d.evaluated_factors).params["W_p"].grad
            == evaluate_resolved(d.graph, d.scales, init, d.evaluated_factors).params["W_p"].grad)
    assert "W_p" in parts.row_block_steps(moved, ADAM).eps_gradients and "W_p" not in parts.row_block_steps(
        d, ADAM).eps_gradients
    (own,) = _sampled_statements(parameterize(d, ADAM)["W_p"])
    assert own.startswith("W_p: ") and "mu[W_down]: composed rule" in own


def test_a_sampled_rule_whose_product_point_cannot_be_evaluated_rests_every_rule_on_it(monkeypatch):
    """Finding a sampled rule's readers re-evaluates the derivation with that rule at its per-axis product: where that
    evaluation is refused, the derivation stands and every rule states the sampled rule, saying why."""
    from tensor_engine import solve
    from tensor_engine.errors import DerivationError
    real_scales, real_evaluated, armed = solve._returned_scales, solve._evaluated, []

    def returned_scales(s, sigma, mu):
        if isinstance(mu, Mono) and s.mu is not None and not isinstance(s.mu, Mono):   # a sampled rule's product
            armed.append(True)
        return real_scales(s, sigma, mu)

    def evaluated(*args, **kwargs):
        if armed:
            armed.clear()
            raise DerivationError("refused for the test")
        return real_evaluated(*args, **kwargs)

    monkeypatch.setattr(solve, "_returned_scales", returned_scales)
    monkeypatch.setattr(solve, "_evaluated", evaluated)
    d = derive_for(moe_block(), ADAM)
    verdict = d.coupled["mu[W_down]"]
    assert verdict.owners is None and "every rule reads it" in verdict.reason and "refused for the test" in verdict.reason
    rules = parameterize(d, ADAM)
    assert all(any("refused for the test" in own for own in _sampled_statements(rule)) for rule in rules.values())


def test_sampled_rules_above_the_probe_cap_rest_every_rule_without_evaluating_products(monkeypatch):
    """Above `MAX_SAMPLED_PROBES` joint points no product point is evaluated: every sampled rule is read by every rule
    (owners undecided, the cap as the reason), and each rule's exported assumptions state it, saying why."""
    from tensor_engine import solve
    real_scales, products = solve._returned_scales, []

    def returned_scales(s, sigma, mu):
        if isinstance(mu, Mono) and s.mu is not None and not isinstance(s.mu, Mono):   # a sampled rule's product
            products.append(mu)
        return real_scales(s, sigma, mu)

    monkeypatch.setattr(solve, "_returned_scales", returned_scales)
    uncapped = derive_for(moe_block(), ADAM)
    sampled = [k for k, v in uncapped.coupled.items() if v.kind is Checked.SAMPLED]
    assert sampled and products
    products.clear()
    cap = 2 ** len(sampled) - 1
    monkeypatch.setattr(solve, "MAX_SAMPLED_PROBES", cap)
    d = derive_for(moe_block(), ADAM)
    assert not products
    why = f"its {len(sampled)} sampled rules' {2 ** len(sampled)} joint points exceed the {cap} evaluated"
    for label in sampled:
        verdict = d.coupled[label]
        assert verdict.owners is None and verdict.reason.endswith(f"every rule reads it: {why}")
    rules = parameterize(d, ADAM)
    exported = export_rules(d, rules, optimizer=ADAM, base_sizes={"experts": 8, "granularity": 2, "width": 64})
    for name, rule in rules.items():
        (own,) = _sampled_statements(rule)
        assert own.count(why) == len(sampled) and all(label in own for label in sampled)
        assert own in {item["statement"] for item in exported["parameters"][name]["rests_on"]}


def test_an_unsettled_product_point_rests_every_rule_on_the_sampled_rule(monkeypatch):
    """Where the point with a sampled rule at its per-axis product evaluates but does not settle, its last iterate is
    no reading: every rule states the sampled rule, saying why."""
    from tensor_engine import solve
    real_scales, real_evaluated, armed = solve._returned_scales, solve._evaluated, []

    def returned_scales(s, sigma, mu):
        if isinstance(mu, Mono) and s.mu is not None and not isinstance(s.mu, Mono):   # a sampled rule's product
            armed.append(True)
        return real_scales(s, sigma, mu)

    def evaluated(graph, scales, assumptions=Assumptions(), factors=None, unsettled=False):
        if armed:
            armed.clear()
            point = real_evaluated(graph, scales, assumptions, factors, True)
            return solve._settled(replace(point, unsettled=("not settled for the test",)), unsettled)
        return real_evaluated(graph, scales, assumptions, factors, unsettled)

    monkeypatch.setattr(solve, "_returned_scales", returned_scales)
    monkeypatch.setattr(solve, "_evaluated", evaluated)
    d = derive_for(moe_block(), ADAM)
    verdict = d.coupled["mu[W_down]"]
    assert verdict.owners is None and "not settled for the test" in verdict.reason
    rules = parameterize(d, ADAM)
    assert all(any("not settled for the test" in own for own in _sampled_statements(rule)) for rule in rules.values())


def two_branch_moe():
    """Two routed SwiGLU branches, each over its own experts, added into one residual stream."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    branches = []
    for i in (1, 2):
        ff = g.dim(f"ff{i}", width=1, granularity=-1)
        experts = g.dim(f"experts{i}", base_size=MOE_BASE["experts"], experts=1, granularity=1)
        topk = g.dim(f"topk{i}", base_size=MOE_BASE["topk"], granularity=1)
        scores = g.act(g.linear(x, experts, f"W_router{i}"), "sigmoid", f"scores{i}")
        gate = g.act(g.grouped(x, experts, ff, f"W_gate{i}"), "silu", f"gate{i}")
        y = g.grouped(g.mul(gate, g.grouped(x, experts, ff, f"W_up{i}"), f"glu{i}"), experts, d, f"W_down{i}")
        branches.append(g.route(scores, y, experts, topk, f"routed{i}", normalize=True))
    h = g.add(h, g.add(*branches, "moe"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def test_a_sampled_rule_read_through_a_redundant_path_is_stated():
    """mu[embed], mu[W_down1] and mu[W_down2] are sampled. With mu[embed] at its per-axis product, W_router2's eps moves
    when mu[W_down1] and mu[W_down2] take their per-axis products together but not when either does alone (each
    branch's update is redundant with the other's on the stream): W_router2's eps reads mu[W_down1], so its rule
    states it."""
    d = derive_for(two_branch_moe(), ADAM)
    assert all(d.coupled[f"mu[{name}]"].kind is Checked.SAMPLED for name in ("embed", "W_down1", "W_down2"))

    def eps(*moved):
        return parameterize(_at_product(d, "embed", *moved), ADAM)["W_router2"].eps

    assert eps("W_down1") == eps() == eps("W_down2") != eps("W_down1", "W_down2")
    assert "W_router2" in d.coupled["mu[W_down1]"].owners
    assert any("mu[W_down1]: composed rule" in own for own in _sampled_statements(parameterize(d, ADAM)["W_router2"]))
