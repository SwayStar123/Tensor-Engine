"""Checks for the exact unused-input-column part of the network-law transfer."""
from tensor_engine.claims.net_law import NETWORK_UNUSED_INPUT_COLUMN


def test_unused_column_claim_states_all_three_exact_invariants():
    statement = NETWORK_UNUSED_INPUT_COLUMN.lean_identity
    assert "netGradU" in statement and "= 0" in statement
    assert "netStepU" in statement and "= U i 1" in statement
    assert "netOut" in statement and "if j = 1 then z i else U i j" in statement
