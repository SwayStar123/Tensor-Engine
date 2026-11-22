"""The confirmation bands selected on the wide conformance window."""
import pytest

from experiments.fuzz import understate
from experiments.fuzz.understate import CONFIRMATION
from tests.prebuild import fuzz_calibration

pytestmark = pytest.mark.usefixtures("one_thread")


@pytest.mark.slow
def test_the_band_is_the_one_calibration_selects(fuzz_calibration):
    reselected = understate.reselect(understate.CONFIRM_SPAN, samples=fuzz_calibration("samples"))
    assert reselected == CONFIRMATION, reselected
