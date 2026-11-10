"""Generality audit 2, solver area: demonstrations of the must-fix findings (ids GA2-S-n)."""
from dataclasses import replace

from tensor_engine import ADAM, Mono, derive_for, export_rules, parameterize
from tensor_engine.assumptions import SAMPLED_COUPLED_RULES, Checked
from tensor_engine.primitives.route import moe_block
from tensor_engine.rules import GradientScale
from tensor_engine.solve import evaluate_resolved


def _readers(d, label: str) -> set[str]:
    """The parameters whose init, update or gradient (training and init scale) moves when the rule ``label`` alone
    takes its per-axis product."""
    kind, name = label[:-1].split("[", 1)
    rule = getattr(d.scales[name], kind)
    product = Mono.from_dict({axis: rule.get(axis) for axis in d.graph.scaling_axes})
    moved = {**d.scales, name: replace(d.scales[name], **({kind: product} if kind == "sigma" else
                                                           {"mu": product, "grown": product}))}
    found = set()
    for scale in (GradientScale.TRAINING, GradientScale.INIT):
        assumptions = replace(d.assumptions, gradient_scale=scale)
        at, before = (evaluate_resolved(d.graph, s, assumptions, d.evaluated_factors, unsettled=True)
                      for s in (moved, d.scales))
        found |= {n for n, r in before.params.items()
                  if (r.sigma, r.mu, r.grad) != (at.params[n].sigma, at.params[n].mu, at.params[n].grad)}
    return found


def test_a_sampled_coupled_rule_is_stated_on_its_rule():
    """The default-budget MoE derivation sets mu[embed], mu[ln], mu[W_down] from the sampled fallback; every rule that
    reads one (its own, and those whose gradient, so lr and eps, move when it takes its per-axis product, e.g. W_up's
    and W_gate's through W_down) states it, about itself and naming the sampled rule, in its export too; no other rule
    does. (An earlier version asserted only the owner states it: that omission was the bug.)"""
    d = derive_for(moe_block(), ADAM)
    marker = "certificate-checked on the samples"
    assert all(marker in d.coupled[k].text() for k in ("mu[embed]", "mu[ln]", "mu[W_down]"))
    rules = parameterize(d, ADAM)
    assert any(marker in s.statement for s in d.stated)
    readers = {label: _readers(d, label) for label, v in d.coupled.items() if v.kind is Checked.SAMPLED}
    assert all(label[:-1].split("[", 1)[1] in found for label, found in readers.items())
    assert readers["mu[W_down]"] - {"W_down"}
    exported = export_rules(d, rules, optimizer=ADAM, base_sizes={"experts": 8, "granularity": 2, "width": 64})
    for name, rule in rules.items():
        own = [s.statement for s in rule.assumes if s.name == SAMPLED_COUPLED_RULES.name]
        read = [label for label, found in readers.items() if name in found]
        assert len(own) == bool(read) and all(s.startswith(f"{name}: ") for s in own), name
        assert all(f"{label}: composed rule" in own[0] for label in read), name
        assert set(own) <= {item["statement"] for item in exported["parameters"][name]["rests_on"]}
