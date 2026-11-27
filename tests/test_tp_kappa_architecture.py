"""Paired kappa ratios for the SGD Jacobian rescale and identical Adam models."""
import pytest

from tensor_engine import ADAM, SGD, architecture_part

from .tp_kappa_helpers import MLP_BASE, PROBE, REPLICAS, _model, assert_jacobian_rescale, mlp

pytestmark = pytest.mark.torch_threads(1)     # tiny float64 matmuls: more threads only add pool overhead


@pytest.mark.parametrize("optimizer", [SGD], ids=["sgd"])
def test_a_jacobian_only_rescale_scales_kappa_by_its_power(optimizer):
    assert_jacobian_rescale(optimizer)


def test_identical_models_give_ratio_one_for_every_group():
    """Two copies of one model on shared replicas (`LimitModel.stream`): every ratio is exactly 1, with no Monte Carlo
    spread and no step term; its interval is 1 widened by the estimated rounding alone (`KAPPA_ROUNDING_ESTIMATE`,
    ~1e-8 here)."""
    part = architecture_part(_model(mlp(), ADAM, MLP_BASE), _model(mlp(), ADAM, MLP_BASE), ADAM, **PROBE,
                             replicas=REPLICAS)
    for name, group in part.groups.items():
        (match,) = group.matches
        assert match.ratio == pytest.approx(1, abs=1e-12) and match.ratio_se == pytest.approx(0, abs=1e-12), name
        low, high = match.ratio_bounds
        assert 0 < 1 - low < 1e-6 and 1 - low == pytest.approx(high - 1, rel=1e-6), (name, match.ratio_bounds)
