"""`experiments.spectral_view`: the executed Sinkhorn's log-response is projectively invariant at every iteration count
(S1), its logit Jacobian stops changing with the iteration count within the tested range (S2), the cross-ratio lower bound
holds (S4), and the normalised stream's per-block bound holds while its product over blocks exceeds the actual suffix
transport at finite depth (N1). CPU, three seeds; depth conclusions are for the tested depths only."""
import math

import pytest

from experiments import spectral_view as experiment

SEEDS = (0, 1, 2)


@pytest.fixture(scope="module")
def sinkhorn():
    return {seed: experiment.sinkhorn_checks(seed) for seed in SEEDS}


@pytest.mark.parametrize("seed", SEEDS)
def test_log_response_is_projectively_invariant_at_every_iteration_count(sinkhorn, seed):
    for eps in (0.0, 1e-6, 1e-2):
        assert sinkhorn[seed][eps]["invariance_defect"] < 1e-12


@pytest.mark.parametrize("seed", SEEDS)
def test_logit_jacobian_is_flat_in_the_iteration_count(sinkhorn, seed):
    for eps in (0.0, 1e-6, 1e-2):
        sup, l2n = sinkhorn[seed][eps]["sup_log_jacobian"], sinkhorn[seed][eps]["l2_jacobian_times_n"]
        assert abs(sup[200] - sup[5]) <= 1e-3 * sup[5]
        assert abs(l2n[200] - l2n[5]) <= 1e-3 * l2n[5]
        assert sup[200] < 10 and l2n[200] < 10          # against 4^200 for the composed per-step bound


@pytest.mark.parametrize("seed", SEEDS)
def test_cross_ratio_direction_attains_the_lower_bound(sinkhorn, seed):
    assert sinkhorn[seed]["lower_bound_ratio"] >= 1
    assert abs(sinkhorn[seed]["lower_bound_crossosc"] - 1) < 1e-9       # crossosc(d log M) = crossosc(dZ) at eps = 0


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("L", (16, 64))
def test_block_factor_bounds_the_step_and_the_rms_identity_is_exact(seed, L):
    r = experiment.block_factor(seed, 64, L)
    assert abs(r["rms_y"] - r["rms_identity"]) < 1e-10
    assert r["step_norm"] <= r["g"] * (1 + 1e-9)
    assert r["lambda"] > r["cos"]        # the per-block sufficient condition Lambda <= cos fails at init


@pytest.mark.parametrize("seed", SEEDS)
def test_product_bound_exceeds_actual_transport_at_finite_depth(seed):
    r16, r64 = experiment.suffix_transport(seed, 64, 16), experiment.suffix_transport(seed, 64, 64)
    assert r16["actual"] < 10 and r64["actual"] < 10
    assert r16["log_product"] > math.log(1e2) and r64["log_product"] > math.log(1e4)
    assert r64["log_product"] > r16["log_product"]
