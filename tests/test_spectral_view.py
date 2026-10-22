"""`experiments.spectral_view`: the executed Sinkhorn's log-response is projectively invariant at every sampled
iteration count (S1), its logit Jacobian is stable after K = 5 in the sampled range (S2), the cross-ratio lower bound
holds on the checkerboard direction (S4), and the normalised stream's per-block bound holds while its product over
blocks exceeds the actual suffix transport at the tested depths (N1). CPU float64, seeds 0-2; every number the
research note reports is pinned here at its printed precision."""
import math

import pytest

from experiments import spectral_view as experiment

SEEDS = (0, 1, 2)
REL = 2e-3      # the pinned values are printed to four significant figures

# sup-norm logit Jacobian of log M and ||dM/dZ||_2 * n at K = 1, 2, 5 (K = 20, 200 are stable after K = 5), per seed
SUP = {0: {0.0: (3.4888, 3.6532, 3.6755), 1e-2: (2.9749, 3.1828, 3.2011)},
       1: {0.0: (3.4858, 3.6097, 3.6309), 1e-2: (2.9725, 3.1409, 3.1528)},
       2: {0.0: (3.4867, 3.7081, 3.7289), 1e-2: (2.9611, 3.2355, 3.2544)}}
L2N = {0: {0.0: (1.8200, 1.7972, 1.7942), 1e-2: (1.6702, 1.6505, 1.6482)},
       1: {0.0: (1.8257, 1.7915, 1.7893), 1e-2: (1.6677, 1.6410, 1.6392)},
       2: {0.0: (1.6521, 1.6486, 1.6543), 1e-2: (1.5157, 1.5147, 1.5211)}}
LOWER_BOUND_RATIO = {0: 83.482, 1: 71.538, 2: 68.863}
# normalised stream, n = 64, a = 1: (cos, Lambda), then per L: (||D step||, g_l, actual ||T||, product of block norms)
BLOCK = {0: (-0.1579, 2.4873), 1: (0.0699, 2.8856), 2: (-0.0300, 2.7742)}
DEPTH = {(0, 16): (1.5705, 1.8238, 2.8551, 844.0), (0, 64): (1.2482, 1.3724, 3.0021, 9.677e5),
         (1, 16): (1.5972, 1.8233, 4.5214, 1175.0), (1, 64): (1.2689, 1.3845, 3.1609, 1.489e6),
         (2, 16): (1.5487, 1.8426, 2.2860, 822.5), (2, 64): (1.2408, 1.3881, 3.3940, 1.038e6)}


def close(value, pinned, rel=REL):
    return abs(value - pinned) <= rel * abs(pinned)


@pytest.fixture(scope="module")
def sinkhorn():
    return {seed: experiment.sinkhorn_checks(seed) for seed in SEEDS}


@pytest.mark.parametrize("seed", SEEDS)
def test_log_response_is_projectively_invariant_at_every_sampled_iteration_count(sinkhorn, seed):
    for eps in (0.0, 1e-6, 1e-2):
        assert sinkhorn[seed][eps]["invariance_defect"] < 1e-13


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("eps", (0.0, 1e-2))
def test_logit_jacobian_values_and_stability_after_k_five(sinkhorn, seed, eps):
    sup, l2n = sinkhorn[seed][eps]["sup_log_jacobian"], sinkhorn[seed][eps]["l2_jacobian_times_n"]
    for K, pinned_sup, pinned_l2n in zip((1, 2, 5), SUP[seed][eps], L2N[seed][eps], strict=True):
        assert close(sup[K], pinned_sup) and close(l2n[K], pinned_l2n)
    for K in sup:
        if K >= 5:
            assert close(sup[K], sup[5], 1e-4) and close(l2n[K], l2n[5], 1e-4)


@pytest.mark.parametrize("seed", SEEDS)
def test_eps_1e6_matches_eps_zero(sinkhorn, seed):
    for K in (1, 2, 5, 20, 200):
        assert close(sinkhorn[seed][1e-6]["sup_log_jacobian"][K], sinkhorn[seed][0.0]["sup_log_jacobian"][K], 1e-4)
        assert close(sinkhorn[seed][1e-6]["l2_jacobian_times_n"][K], sinkhorn[seed][0.0]["l2_jacobian_times_n"][K],
                     1e-4)


@pytest.mark.parametrize("seed", SEEDS)
def test_checkerboard_direction_attains_the_pointwise_lower_bound(sinkhorn, seed):
    assert close(sinkhorn[seed]["lower_bound_ratio"], LOWER_BOUND_RATIO[seed])
    assert abs(sinkhorn[seed]["lower_bound_crossosc"] - 1) < 1e-12     # crossosc(d log M) = crossosc(dZ) at eps = 0


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("L", (16, 64))
def test_block_factor_values_bound_the_step_and_the_rms_identity_is_exact(seed, L):
    r = experiment.block_factor(seed, 64, L)
    cos, lam = BLOCK[seed]
    step, g = DEPTH[(seed, L)][:2]
    assert abs(r["rms_y"] - r["rms_identity"]) < 1e-10
    assert abs(r["cos"] - cos) < 1e-4 and close(r["lambda"], lam)
    assert close(r["step_norm"], step) and close(r["g"], g)
    assert r["step_norm"] <= r["g"]
    assert r["lambda"] > r["cos"]        # the per-block sufficient condition Lambda <= cos fails at init


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("L", (16, 64))
def test_product_bound_against_actual_transport_at_the_tested_depths(seed, L):
    r = experiment.suffix_transport(seed, 64, L)
    actual, product = DEPTH[(seed, L)][2:]
    assert close(r["actual"], actual)
    assert close(math.exp(r["log_product"]), product)
