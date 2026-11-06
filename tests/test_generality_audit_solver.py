"""Generality audit 2, solver area: xfail demonstrations of the must-fix findings (ids GA2-S-n)."""
import pytest

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.primitives.route import moe_block


@pytest.mark.xfail(strict=True, reason="GA2-S-2: a coupled rule from the sampled fallback (atlas budget exhausted) "
                                       "reaches Rule.assumes without a statement that it is sampled")
def test_a_sampled_coupled_rule_is_stated_on_its_rule():
    """The default-budget MoE derivation (the golden's `moe / adam / default`) sets mu[embed], mu[ln], mu[W_down] from
    the sampled fallback; no `Stated` carries that marker (none exists yet, so this asserts the absence a fix closes)."""
    d = derive_for(moe_block(), ADAM)
    marker = "certificate-checked on the samples"
    assert all(marker in d.coupled[k] for k in ("mu[embed]", "mu[ln]", "mu[W_down]"))
    rules = parameterize(d, ADAM)
    for name in ("embed", "ln", "W_down"):
        assert any(marker in s.statement for s in rules[name].assumes), name
    assert any(marker in s.statement for s in d.stated)
