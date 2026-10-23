"""`experiments.spectral_view` on the shipped maps: S1 invariance, S2 stability after K = 5, S4 and N1 bounds."""
import math

import pytest

from experiments import spectral_view as experiment

SEEDS = (0, 1, 2)
NOISE = 1e-9    # float64 autograd + SVD noise allowance (observed <= 1e-12), added to half a unit in the last digit


def pinned(value, printed, digits):
    """``value`` rounds to ``printed`` at ``digits`` decimals, up to the noise allowance."""
    return abs(value - printed) <= 0.5 * 10 ** -digits + NOISE


# ----- PINNED: the numbers the research note reports (4 decimals; products 4 significant figures) -------------------
# sup-norm logit Jacobian of log M and ||dM/dZ||_2 * n at K = 1, 2, 5 (K = 20, 200 are stable after K = 5)
SUP = {0: {0.0: (3.4888, 3.6532, 3.6755), 1e-2: (2.9749, 3.1828, 3.2011)},
       1: {0.0: (3.4858, 3.6097, 3.6309), 1e-2: (2.9725, 3.1409, 3.1528)},
       2: {0.0: (3.4867, 3.7081, 3.7289), 1e-2: (2.9611, 3.2355, 3.2544)}}
L2N = {0: {0.0: (1.8200, 1.7972, 1.7942), 1e-2: (1.6702, 1.6505, 1.6482)},
       1: {0.0: (1.8257, 1.7915, 1.7893), 1e-2: (1.6677, 1.6410, 1.6392)},
       2: {0.0: (1.6521, 1.6486, 1.6543), 1e-2: (1.5157, 1.5147, 1.5211)}}
INVARIANCE_CEILING = 3e-15
LOWER_BOUND_RATIO = {0: 83.482, 1: 71.538, 2: 68.863}
# normalised stream, n = 64, equal per-channel step a = 1: (cos, Lambda) per seed, then per (seed, L):
# (||D step||, g_l, ||D step|| and g_l for channelwise steps in [0.5, 1.5], actual ||T||, (product, half unit))
BLOCK = {0: (-0.1579, 2.4873), 1: (0.0699, 2.8856), 2: (-0.0300, 2.7742)}
DEPTH = {(0, 16): (1.5705, 1.8238, 1.5766, 2.3044, 2.8551, (844.0, 0.05)),
         (0, 64): (1.2482, 1.3724, 1.2528, 1.5959, 3.0021, (9.677e5, 50.0)),
         (1, 16): (1.5972, 1.8233, 1.6212, 2.4390, 4.5214, (1175.0, 0.5)),
         (1, 64): (1.2689, 1.3845, 1.2775, 1.6631, 3.1609, (1.489e6, 500.0)),
         (2, 16): (1.5487, 1.8426, 1.6017, 2.4428, 2.2860, (822.5, 0.05)),
         (2, 64): (1.2408, 1.3881, 1.2619, 1.6591, 3.3940, (1.038e6, 500.0))}


@pytest.fixture(scope="module")
def sinkhorn():
    return {seed: experiment.sinkhorn_checks(seed) for seed in SEEDS}


@pytest.mark.parametrize("seed", SEEDS)
def test_log_response_is_projectively_invariant_at_every_sampled_iteration_count(sinkhorn, seed):
    for eps in (0.0, 1e-6, 1e-2):
        assert sinkhorn[seed][eps]["invariance_defect"] <= INVARIANCE_CEILING


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("eps", (0.0, 1e-2))
def test_logit_jacobian_values_and_stability_after_k_five(sinkhorn, seed, eps):
    sup, l2n = sinkhorn[seed][eps]["sup_log_jacobian"], sinkhorn[seed][eps]["l2_jacobian_times_n"]
    for K, pinned_sup, pinned_l2n in zip((1, 2, 5), SUP[seed][eps], L2N[seed][eps], strict=True):
        assert pinned(sup[K], pinned_sup, 4) and pinned(l2n[K], pinned_l2n, 4)
    for K in sup:
        if K >= 5:
            assert pinned(sup[K], sup[5], 4) and pinned(l2n[K], l2n[5], 4)


@pytest.mark.parametrize("seed", SEEDS)
def test_eps_1e_minus_6_matches_eps_zero(sinkhorn, seed):
    for K in (1, 2, 5, 20, 200):
        assert pinned(sinkhorn[seed][1e-6]["sup_log_jacobian"][K], sinkhorn[seed][0.0]["sup_log_jacobian"][K], 3)
        assert pinned(sinkhorn[seed][1e-6]["l2_jacobian_times_n"][K], sinkhorn[seed][0.0]["l2_jacobian_times_n"][K], 3)


@pytest.mark.parametrize("seed", SEEDS)
def test_checkerboard_direction_attains_the_pointwise_lower_bound(sinkhorn, seed):
    assert pinned(sinkhorn[seed]["lower_bound_ratio"], LOWER_BOUND_RATIO[seed], 3)
    assert abs(sinkhorn[seed]["lower_bound_crossosc"] - 1) <= 1e-15    # crossosc(d log M) = crossosc(dZ) at eps = 0


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("L", (16, 64))
def test_block_factor_values_bound_the_shipped_step_and_the_rms_identity_is_exact(seed, L):
    r, rc = experiment.block_factor(seed, 64, L), experiment.block_factor(seed, 64, L, channelwise=True)
    cos, lam = BLOCK[seed]
    step, g, step_c, g_c = DEPTH[(seed, L)][:4]
    assert abs(r["ms_y"] - r["ms_identity"]) <= 1e-15               # N1 (i) with ms(h), ms(u) under eps: roundoff only
    assert abs(r["ms_y"] - r["ms_identity_eps0"]) > 1e-13            # the eps = 0 form is off by the eps correction
    assert pinned(r["cos"], cos, 4) and pinned(r["lambda"], lam, 4)
    assert pinned(r["step_norm"], step, 4) and pinned(r["g"], g, 4)
    assert pinned(rc["step_norm"], step_c, 4) and pinned(rc["g"], g_c, 4)
    assert r["step_norm"] <= r["g"] and rc["step_norm"] <= rc["g"]
    assert r["lambda"] > r["cos"]        # the per-block sufficient condition Lambda <= cos fails at init


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("L", (16, 64))
def test_product_bound_against_actual_transport_at_the_tested_depths(seed, L):
    r = experiment.suffix_transport(seed, 64, L)
    actual, (product, half_unit) = DEPTH[(seed, L)][4:]
    assert pinned(r["actual"], actual, 4)
    assert abs(math.exp(r["log_product"]) - product) <= half_unit + NOISE * product


# ----- S5b: the unrolled iteration, the pair recursion and the level lemma (eps-uniform decay of dc / (eps v)) ----------

@pytest.mark.parametrize("seed", SEEDS)
def test_column_sum_pair_recursion_level_lemma_and_eps_uniform_decay(seed):
    runs = {frac: experiment.column_sum_checks(seed, eps_frac=frac) for frac in (0.5, 1e-3, 1e-6)}
    for r in runs.values():
        assert r["unrolled_vs_shipped"] < 1e-14 and r["recursion_residual"] < 1e-14 and r["level_excess"] <= 1e-15
        d = r["dc_over_eps_v"]
        assert all(d[t + 1] < 0.2 * d[t] for t in range(3))      # measured ratios 0.02-0.09 over the first steps
    first = [r["dc_over_eps_v"][0] for r in runs.values()]
    assert max(first) < 1.01 * min(first)                        # dc / (eps v) does not depend on eps
