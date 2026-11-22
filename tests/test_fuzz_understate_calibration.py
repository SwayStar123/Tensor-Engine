"""The confirmation bands selected on the wide conformance window."""
import pytest

from experiments.fuzz import understate
from experiments.fuzz.understate import CONFIRMATION
from tests.prebuild import confirmation_measurements

pytestmark = pytest.mark.usefixtures("one_thread")


@pytest.mark.slow
def test_the_band_is_the_one_calibration_selects(confirmation_measurements):
    reselected = understate.reselect(understate.CONFIRM_SPAN, measure_runs=confirmation_measurements)
    assert reselected == CONFIRMATION, reselected
