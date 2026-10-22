"""Checks for the exact unused-input-column part of the network-law transfer."""
from tensor_engine.claims.net_law import (
    NETWORK_INITIAL_WEIGHTS_JOINT_LAW,
    NETWORK_INITIAL_WEIGHTS_WITH_UNUSED_COLUMN,
    NETWORK_LAW_EVENT_TRANSPORT,
    NETWORK_PROGRAM_INITIAL_COLUMNS,
    NETWORK_SGD_BAD_EVENT_MEASURABLE,
    NETWORK_UNUSED_INPUT_COLUMN,
    NETWORK_UNUSED_INPUT_COLUMN_RUN,
    NETSOR_MLP_T_STEPS_NETWORK_LAW,
)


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


def test_initial_weights_claim_is_the_full_joint_product_law():
    statement = NETWORK_INITIAL_WEIGHTS_JOINT_LAW.lean_identity
    assert "gaussianColumn Ws w₁, Programs.GenX.gaussianColumn Ws w₂" in statement
    assert "Programs.blk Ws w₀" in statement
    assert "(Programs.stdPi n).prod (Programs.stdPi n)" in statement
    assert "prod (Limits.weightLaw n n)" in statement


def test_program_initial_columns_are_the_fresh_blocks():
    statement = NETWORK_PROGRAM_INITIAL_COLUMNS.lean_identity
    assert "tRw act dact dl η T Ws i 0" in statement
    assert "gaussianColumn Ws ⟨1" in statement
    assert "tRw act dact dl η T Ws i 1" in statement
    assert "gaussianColumn Ws ⟨2" in statement


def test_event_transport_requires_measurability_and_exact_pushforward():
    statement = NETWORK_LAW_EVENT_TRANSPORT.lean_identity
    assert "Measurable f" in statement
    assert "Measure.map f μ = ν" in statement
    assert "MeasurableSet E" in statement
    assert "μ (f ⁻¹' E) = ν E" in statement


def test_sgd_bad_event_measurability_covers_the_executed_run():
    statement = NETWORK_SGD_BAD_EVENT_MEASURABLE.lean_identity
    assert "Continuous act → Continuous dact → Continuous dl" in statement
    assert "Programs.GenX.sgdRun" in statement
    assert "Programs.GenX.netOut" in statement
    assert "MeasurableSet" in statement


def test_initial_weights_claim_adjoins_the_independent_unused_column():
    statement = NETWORK_INITIAL_WEIGHTS_WITH_UNUSED_COLUMN.lean_identity
    assert "gaussianColumn Ws w₁, Programs.GenX.gaussianColumn Ws w₂" in statement
    assert "Programs.blk Ws w₀), Programs.GenX.gaussianColumn Ws w₃" in statement
    assert "w₀ ≠ w₃" in statement and "w₁ ≠ w₃" in statement and "w₂ ≠ w₃" in statement
    assert "prod\n      (Programs.stdPi n)" in statement


def test_sgd_network_law_runs_iid_weights_to_the_program_limit():
    statement = NETSOR_MLP_T_STEPS_NETWORK_LAW.lean_identity
    assert "Programs.GenX.netLaw n" in statement
    assert "Programs.GenX.sgdRun" in statement
    assert "Programs.GenX.tPsi" in statement
    assert "Filter.Tendsto" in statement
