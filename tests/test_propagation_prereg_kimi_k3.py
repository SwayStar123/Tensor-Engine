"""The derived Kimi K3 predictions are frozen (see `tests/test_propagation_prereg.py`)."""
import pytest

from tests.propagation_prereg_shared import check_derived_frozen


@pytest.mark.slow
@pytest.mark.parametrize("key", ["kimi_k3/adam", "kimi_k3/muon", "kimi_k3_residual/adam", "kimi_k3_residual/muon"])
def test_derived_predictions_are_frozen(key):
    check_derived_frozen(key)
