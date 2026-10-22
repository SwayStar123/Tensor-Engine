"""Checks for the exact unused-input-column part of the network-law transfer."""
from tensor_engine.claims.net_law import NETWORK_UNUSED_INPUT_COLUMN, NETWORK_UNUSED_INPUT_COLUMN_RUN


def test_unused_column_claim_states_all_three_exact_invariants():
    statement = NETWORK_UNUSED_INPUT_COLUMN.lean_identity
    assert "netGradU" in statement and "= 0" in statement
    assert "netStepU" in statement and "= U i 1" in statement
    assert "netOut" in statement and "if j = 1 then z i else U i j" in statement


def test_unused_column_run_claim_tracks_state_and_output_for_every_step():
    statement = NETWORK_UNUSED_INPUT_COLUMN_RUN.lean_identity
    assert "b.2 = a.2" in statement
    assert "b.1 = Programs.GenX.replaceSecond a.1 z" in statement
    assert "netOut act b.2.1 b.1 b.2.2" in statement
    assert "netOut act a.2.1 a.1 a.2.2" in statement
