"""The derived propagation reading against the real computation (todo P0.7.1): two readouts of one hidden state
(`tensor_engine.model_zoo.models.two_heads`), one attached and one reading a stop-gradient copy, measured along width after one step.

A reading fixed for every use gets one head wrong: with nothing built through the attached head's transpose (the CLT
reading, init n^-1/2) its output change grows with width; with the whole change built (init n^-1) the detached head is
stable but its init is smaller than needed. The derivation gives each head its own reading (`experiments/propagation_pair.py`).
Slopes are log-log along width 32 .. 512 at float32 on CPU, 4 seeds: a stable quantity has slope near 0, an unstable one
(the engine's exponent is violated by a power of the width) +0.1 or more.
"""
import pytest

from experiments.propagation_pair import READINGS, slopes
from tensor_engine import ADAM, SGD
from tensor_engine.model_zoo import models as M

pytestmark = pytest.mark.slow

STABLE = 0.1        # the largest slope of a stable output change (measured: -0.14 .. +0.06)
UNSTABLE = 0.2      # the smallest slope of the change that the CLT reading wrongly allows (measured: +0.26, +0.27)


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
def test_attached_head_needs_the_coherent_reading(optimizer):
    derived, measured = slopes(M.two_heads(), optimizer, READINGS["derived"], 4)
    assert str(derived.params["W_side"].sigma) == "n^-1"        # the derivation reads it as built, like the old default
    assert measured[("delta", "W_side")] < STABLE
    _, wrong = slopes(M.two_heads(), optimizer, READINGS["side head: nothing built"], 4)
    assert wrong[("delta", "W_side")] > UNSTABLE


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
def test_detached_head_takes_the_larger_stable_init(optimizer):
    derived, measured = slopes(M.two_heads(detach=True), optimizer, READINGS["derived"], 4)
    assert str(derived.params["W_side"].sigma) == "n^(-1/2)"    # the old default would have given n^-1
    assert measured[("delta", "W_side")] < STABLE               # and it is stable


# ----- the init weight's gain on the real change: the built part is there, and grows as the share says ------------------

def _fit(case, optimizer, base, ratios, seeds):
    from experiments.init_gain import fit, gains
    widen = {"W_k": 1, "W_v": 1} if case == "gqa" else None
    result = gains(case, optimizer, base, ratios, seeds, widen)
    return result, {name: fit(ratios, base, values)[1] for name, values in result.items()}


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
def test_gqa_kv_projections_meet_a_built_part_but_wq_does_not(optimizer):
    """GQA with fixed kv heads and repetition ~ n (todo P0.7.1, the K / V init n^-1 vs GQA-muP's n^-1/2): the squared gain of
    W_k0 / W_v0 on the change of their input, relative to the CLT gain, is a + b n with b > 0: a part of that change is built
    through W^T and W acts on it coherently, so a K / V init of n^-1/2 is unstable at large width (the engine's n^-1 is the
    largest stable one; the constants b are small, so the one-step slopes at widths <= 512 look stable: gain/CLT 1.1 -> 1.5
    for K). W_q (fan_out grows: the two gains coincide) is the control: b ~ 0. The widths here are 64 .. 512 (the
    experiment goes to 2048: b_K = 0.0024, b_V = 0.008, b_Q ~ 0, Adam and SGD)."""
    _, b = _fit("gqa", optimizer, 64, (1, 2, 4, 8), 2)
    assert b["W_k"] > 0.001 and b["W_v"] > 0.003
    assert abs(b["W_q"]) < 0.0003


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
def test_a_tied_head_is_met_coherently_like_an_untied_one(optimizer):
    """The opposite-orientation source adds nothing for a tied head (the embedding's lookup input does not move), and the
    measurement agrees: with a vocabulary smaller than the width (fan_out fixed) the tied and the untied readout both meet
    their input change coherently with the same b (0.030 and 0.036 here)."""
    _, tied = _fit("tied_head", optimizer, 64, (1, 2, 4, 8), 2)
    _, untied = _fit("untied_head", optimizer, 64, (1, 2, 4, 8), 2)
    assert tied["embed"] > 0.015 and untied["unembed"] > 0.015
    assert 0.5 < tied["embed"] / untied["unembed"] < 2


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
def test_a_router_meets_a_change_built_through_other_weights_with_the_clt_gain(optimizer):
    """`gated_router_stream` after one step: the router's gradient is a CLT sum at init, so an n^-1/2 share of its input
    change is built through R^T and R0 meets the change with the CLT gain (b = -0.0007 / -0.0009 here, against the
    untied head's 0.036); the old reading (the fixed-size K's renormalised change counted as built through R) said the
    whole change, b > 0."""
    _, b = _fit("gated_router", optimizer, 64, (1, 2, 4, 8), 2)
    assert abs(b["R"]) < 0.003


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
def test_w_on_a_detached_wt_c_is_met_coherently_unless_the_transpose_is_another_weight(optimizer):
    """W acts on a stop-gradient copy of W^T c: its gain on that change grows with the width when the transposed use is W's
    own (the forward pass through the opposite orientation builds the input), and does not when it is another weight (the
    control): the share the derivation gives each (`test_propagation.py`: 0 and None). 8 seeds: the control's b is a
    noise draw around 0 (per-seed b -0.0003 +- 0.0001 under SGD), at 3 seeds +0.0007, and since R's derived init is 1
    (its input change is not built through R^T) the tied b under SGD at those 3 seeds fell from 0.0094 to 0.0065, which
    put the ratio at the threshold (9.9); 8 seeds give 150 (SGD) and 1350 (Adam)."""
    tied, b_tied = _fit("roundtrip", optimizer, 32, (1, 2, 4, 8, 16, 32), 8)
    untied, b_untied = _fit("roundtrip_untied", optimizer, 32, (1, 2, 4, 8, 16, 32), 8)
    assert tied["W"][-1] > 2.5 and untied["W"][-1] < 1.6
    assert b_tied["W"] > 10 * abs(b_untied["W"])


def test_tied_blocks_add_their_propagated_changes_coherently_and_independent_ones_do_not():
    """Engine finding 8, measured (`experiments/tied_blocks.py`): the response of the final stream to an upstream change,
    along depth 2 .. 32. At branch L^-1/2 the independent stack stays O(1) and the tied stack grows like L^1/2 (slope 0.46
    measured): the stated policy selects a coherent prop sum (`rules.depth_coherence`) from the structurally derived tie
    (`roles.depth_tied_streams`) and says the tied alpha = 1/2 stack has no stable parameterization
    (`tests/test_depth_tied.py`)."""
    import numpy as np

    from experiments.tied_blocks import DEPTHS, response
    x = np.log(DEPTHS)
    slope = {(alpha, tied): float(np.polyfit(x, np.log(response(alpha, tied, 2)), 1)[0])
             for alpha in ("-1", "-1/2") for tied in (False, True)}
    assert abs(slope["-1/2", False]) < 0.15 and slope["-1/2", True] > 0.3
    assert abs(slope["-1", False]) < 0.3 and abs(slope["-1", True]) < 0.15
