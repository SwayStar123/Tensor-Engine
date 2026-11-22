"""The confirmation bands selected on the wide conformance window."""
import pytest

from experiments.fuzz import understate
from experiments.fuzz.understate import CONFIRMATION

pytestmark = pytest.mark.usefixtures("one_thread")


@pytest.mark.slow
def test_the_band_is_the_one_calibration_selects():
    # The confirmation memory estimate is about 2 GB per worker on a 15 GB box (understate.ELEMENT_BUDGET).
    reselected = understate.reselect(understate.CONFIRM_SPAN, workers=4)
    assert reselected == CONFIRMATION, reselected
