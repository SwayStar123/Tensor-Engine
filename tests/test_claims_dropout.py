"""Area Dropout: the claims in tensor_engine/claims/dropout.py (inverted dropout y = m x / q, the noise channel).

Lean proves the identities and scaling readings; here every term's coefficient must appear in its scaling template.
"""
import pytest

from tensor_engine.claims.dropout import CLAIMS


@pytest.mark.parametrize("claim", CLAIMS, ids=lambda c: c.name)
def test_lean_templates_fill(claim):
    templates = [claim.lean_identity] + ([claim.lean_scaling] if claim.lean_scaling is not None else [])
    for template in templates:
        filled = claim._fill(template)                              # raises KeyError on a missing placeholder
        assert "{c" not in filled and "{k_" not in filled
    assert "Ops." not in claim.lean_identity                        # no Lean dropout op: self-contained Mathlib
    assert claim.lean_identity.count("(") == claim.lean_identity.count(")")
    # every exponent coefficient of the terms is used by the scaling template, and only existing ones are
    if claim.lean_scaling is not None:
        for i, term in enumerate(claim.terms):
            for name, _ in term:
                assert f"{{c{i}_{name}}}" in claim.lean_scaling
