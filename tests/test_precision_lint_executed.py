"""lint's stagnation and range findings against an executed bf16-stored run on the shipped path
(`experiments.precision_lint`, a minimal case: a bias-free MLP, Adam, muP, three widths, three seeds)."""
import pytest

from experiments.precision_lint import check_range, check_stagnation, measure
from tensor_engine import ADAM
from tensor_engine.formats import BF16
from tensor_engine.model_zoo.models import mlp
from tensor_engine.parameterization import MultiplierFree

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_range_flags_exactly_the_tensors_whose_rms_drifts",
    "test_stagnation_flags_exactly_the_parameters_whose_stall_grows",
})

pytestmark = pytest.mark.usefixtures("one_thread")

WIDTHS = (1, 4, 16)
SETUP = (lambda: mlp(2, biases=False), {"in": 32, "hidden": 32, "out": 16}, {})


@pytest.fixture(scope="module")
def measured():
    return measure("mlp", "adam", "mup", (BF16,), range(3), WIDTHS, SETUP)


def test_stagnation_flags_exactly_the_parameters_whose_stall_grows(measured):
    """muP Adam: only the hidden matrix's step / weight ratio shrinks (n^-1/2), so only its bf16 stall grows."""
    d, stagnation, _ = measured
    _, failures, flagged = check_stagnation("mlp", stagnation, d, ADAM, MultiplierFree(), BF16, WIDTHS)
    assert flagged == {"W_h1"}
    assert failures == []


def test_range_flags_exactly_the_tensors_whose_rms_drifts(measured):
    d, _, ranges = measured
    _, failures, flagged = check_range("mlp", ranges, d, ADAM, MultiplierFree(), WIDTHS)
    assert ("weight", "init", "param", "W_h1") in flagged and ("gradient", "trained", "param", "W_h1") in flagged
    assert ("gradient", "trained", "param", "W_in") not in flagged
    assert failures == []
