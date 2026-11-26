"""Paired kappa ratios for identical Adam models (the Jacobian rescale: `test_tp_kappa_rescale_adam.py`; SGD refuses behind
its final norm, `test_an_sgd_step_behind_the_final_norm_refuses_for_its_b_perp`)."""
import pytest

from tensor_engine import ADAM, architecture_part

from .tp_kappa_helpers import MLP_BASE, REPLICAS, SIGN_PROBE, _model, mlp


def test_identical_models_give_ratio_one_for_every_group():
    """Two copies of one model on shared replicas (`LimitModel.stream`): every ratio is exactly 1, with no Monte Carlo
    spread and no step term; its interval is 1 widened by the estimated rounding alone (`KAPPA_ROUNDING_ESTIMATE`,
    ~1e-8 here). W_in, behind W_h's dense mix, is refused on both sides (`kappa._mixed`)."""
    part = architecture_part(_model(mlp(), ADAM, MLP_BASE), _model(mlp(), ADAM, MLP_BASE), ADAM, **SIGN_PROBE,
                             replicas=REPLICAS)
    for name, group in part.groups.items():
        (match,) = group.matches
        if name == "W_in":
            assert "mixes its input's coordinates" in str(match.ratio), match
            continue
        assert match.ratio == pytest.approx(1, abs=1e-12) and match.ratio_se == pytest.approx(0, abs=1e-12), name
        low, high = match.ratio_bounds
        assert 0 < 1 - low < 1e-6 and 1 - low == pytest.approx(high - 1, rel=1e-6), (name, match.ratio_bounds)
