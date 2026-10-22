"""Finite-horizon learned-gain block claim."""

from tensor_engine.claims import trained_stack


def test_finite_horizon_claim_records_constants_and_scope():
    claim = trained_stack.FINITE_HORIZON_GAIN_BLOCK
    assert "F_T=rho(K+u_W)^2(g0+u_g)" in claim.statement
    assert "U_T=rho[u_W(2K+u_W)(g0+u_g)+K^2u_g]" in claim.statement
    assert "induced operator norms, not RMS or Frobenius norms" in claim.statement
    assert "Muon and SGD require separate finite-horizon update bounds" in claim.statement
    assert "Rules.TrainedDeep.finite_block_bounds" in trained_stack.EXTRA_THEOREMS
    assert "Rules.TrainedDeep.finite_stream_bounds" in trained_stack.EXTRA_THEOREMS
