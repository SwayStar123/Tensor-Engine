"""Paired kappa ratios for the Adam Jacobian rescale."""
import pytest

from tensor_engine import ADAM

from .tp_kappa_helpers import assert_jacobian_rescale


@pytest.mark.parametrize("optimizer", [ADAM], ids=["adam"])
def test_a_jacobian_only_rescale_scales_kappa_by_its_power(optimizer):
    assert_jacobian_rescale(optimizer)
