"""The derived propagation reading against the real computation (todo P0.7.1): two readouts of one hidden state
(`tests.models.two_heads`), one attached and one reading a stop-gradient copy, measured along width after one step.

A reading fixed for every use gets one head wrong: with nothing built through the attached head's transpose (the CLT
reading, init n^-1/2) its output change grows with width; with the whole change built (init n^-1) the detached head is
stable but its init is smaller than needed. The derivation gives each head its own reading (`experiments/propagation_pair.py`).
Slopes are log-log along width 32 .. 512 at float32 on CPU, 4 seeds: a stable quantity has slope near 0, an unstable one
(the engine's exponent is violated by a power of the width) +0.1 or more.
"""
import pytest

from experiments.propagation_pair import READINGS, slopes
from tensor_engine import ADAM, SGD
from tests import models as M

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
