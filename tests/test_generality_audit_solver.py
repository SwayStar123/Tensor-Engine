"""Generality audit 2, solver area: demonstrations of the must-fix findings (ids GA2-S-n)."""
from dataclasses import replace
from fractions import Fraction

from tensor_engine import ADAM, Graph, Mono, derive_for, export_rules, parameterize, parts
from tensor_engine.assumptions import SAMPLED_COUPLED_RULES, Checked
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.solve import evaluate_resolved


def _at_product(d, name: str):
    """``d`` evaluated with mu[name] at its per-axis product (its rule along each axis alone), the rest as returned."""
    rule = d.params[name].mu
    product = Mono.from_dict({axis: rule.get(axis) for axis in d.graph.scaling_axes})
    scales = {**d.scales, name: replace(d.scales[name], mu=product, grown=product)}
    return evaluate_resolved(d.graph, scales, d.assumptions, d.evaluated_factors)


def _sampled_statements(rule) -> list[str]:
    return [s.statement for s in rule.assumes if s.name == SAMPLED_COUPLED_RULES.name]


def test_a_sampled_coupled_rule_is_stated_on_its_rule():
    """The default-budget MoE derivation sets mu[embed], mu[ln], mu[W_down] from the sampled fallback; each owner
    states it about itself, in its export too. W_up's and W_gate's eps read mu[W_down] (their gradients pass W_down):
    with mu[W_down] at its per-axis product their exported eps differs, so they state it too, naming it."""
    d = derive_for(moe_block(), ADAM)
    marker = "certificate-checked on the samples"
    assert all(marker in d.coupled[k].text() for k in ("mu[embed]", "mu[ln]", "mu[W_down]"))
    assert any(marker in s.statement for s in d.stated)
    rules = parameterize(d, ADAM)
    moved = parameterize(_at_product(d, "W_down"), ADAM)
    exported = export_rules(d, rules, optimizer=ADAM, base_sizes={"experts": 8, "granularity": 2, "width": 64})
    for name in ("embed", "ln", "W_down", "W_up", "W_gate"):
        (own,) = _sampled_statements(rules[name])
        assert own.startswith(f"{name}: ")
        assert own in {item["statement"] for item in exported["parameters"][name]["rests_on"]}
    for name in ("W_up", "W_gate"):
        assert moved[name].eps != rules[name].eps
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
    are not: there its damped Adam step sizes eps at the smaller slice (`eps_gradients`), which it does not at the
    returned rules. Its eps reads mu[W_down], so its rule states it."""
    d = derive_for(sliced_moe(), ADAM)
    assert d.coupled["mu[W_down]"].kind is Checked.SAMPLED
    moved = _at_product(d, "W_down")
    init = replace(d.assumptions, gradient_scale="init")
    assert moved.params["W_p"].grad == d.params["W_p"].grad
    assert (evaluate_resolved(d.graph, moved.scales, init, d.evaluated_factors).params["W_p"].grad
            == evaluate_resolved(d.graph, d.scales, init, d.evaluated_factors).params["W_p"].grad)
    assert d.params["W_p"].eps_gradient is None and "W_p" in parts.row_block_steps(moved, ADAM).eps_gradients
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
