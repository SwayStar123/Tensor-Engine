"""Generality audit 2, solver area: demonstrations of the must-fix findings (ids GA2-S-n)."""
from tensor_engine import ADAM, derive_for, export_rules, parameterize
from tensor_engine.assumptions import SAMPLED_COUPLED_RULES, Checked
from tensor_engine.primitives.route import moe_block


def test_a_sampled_coupled_rule_is_stated_on_its_rule():
    """The default-budget MoE derivation sets mu[embed], mu[ln], mu[W_down] from the sampled fallback; each rule states
    it, about itself, in its export too; no other rule rests on it."""
    d = derive_for(moe_block(), ADAM)
    marker = "certificate-checked on the samples"
    assert all(marker in d.coupled[k].text() for k in ("mu[embed]", "mu[ln]", "mu[W_down]"))
    rules = parameterize(d, ADAM)
    for name in ("embed", "ln", "W_down"):
        assert any(marker in s.statement for s in rules[name].assumes), name
    assert any(marker in s.statement for s in d.stated)
    owners = {v.owners[0] for v in d.coupled.values() if v.kind is Checked.SAMPLED}
    exported = export_rules(d, rules, optimizer=ADAM, base_sizes={"experts": 8, "granularity": 2, "width": 64})
    for name, rule in rules.items():
        own = [s.statement for s in rule.assumes if s.name == SAMPLED_COUPLED_RULES.name]
        assert len(own) == (name in owners) and all(s.startswith(f"{name}: ") for s in own), name
        assert set(own) <= {item["statement"] for item in exported["parameters"][name]["rests_on"]}
