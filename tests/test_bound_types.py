"""Attainment as a type system: every claim a primitive rule reads declares its bound type (`Claim.bounds`)."""
from __future__ import annotations

from tensor_engine.claims import CLAIMS
from tests.test_claims_positivity import returned  # noqa: F401  (the fixture: every key the rules return)


def test_every_claim_a_rule_reads_declares_its_bounds(returned):
    """The claims behind every term the rules return, over the positivity graphs and configurations, declare what
    their Lean conclusion pins: a term's type starts from its claim's."""
    read = {key[2] for key in returned} - {"passthrough"}
    assert not sorted(name for name in read if CLAIMS[name].bounds is None)
