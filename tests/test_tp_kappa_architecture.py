"""Paired kappa ratios for the SGD Jacobian rescale and identical Adam models."""
import pytest

from tensor_engine import ADAM, SGD, architecture_part

from .tp_kappa_helpers import MLP_BASE, REPLICAS, SIGN_PROBE, XFAIL, _model, assert_jacobian_rescale, mlp


@pytest.mark.parametrize("optimizer", [pytest.param(SGD, marks=pytest.mark.xfail(strict=True, reason=XFAIL))],
                         ids=["sgd"])
def test_a_jacobian_only_rescale_scales_kappa_by_its_power(optimizer):
    assert_jacobian_rescale(optimizer)


def test_identical_models_give_ratio_one_for_every_group():
    """Two copies of one model on shared replicas (`LimitModel.stream`): every ratio is exactly 1, with no Monte Carlo
    spread and no step term (to rounding)."""
    part = architecture_part(_model(mlp(), ADAM, MLP_BASE), _model(mlp(), ADAM, MLP_BASE), ADAM, **SIGN_PROBE,
                             replicas=REPLICAS)
    for name, group in part.groups.items():
        (match,) = group.matches
        assert match.ratio == pytest.approx(1, abs=1e-12) and match.ratio_se == pytest.approx(0, abs=1e-12), name
        assert match.ratio_bounds == pytest.approx((1, 1), abs=1e-12), name
