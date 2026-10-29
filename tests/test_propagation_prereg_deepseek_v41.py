"""The derived DeepSeek-V4.1 predictions are frozen (see `tests/test_propagation_prereg.py`)."""
import pytest

from tests.propagation_prereg_shared import check_derived_frozen


@pytest.mark.slow
@pytest.mark.parametrize("key", ["deepseek_v41/adam", "deepseek_v41/muon"])
def test_derived_predictions_are_frozen(key):
    check_derived_frozen(key)
