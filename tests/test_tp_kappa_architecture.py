"""Paired kappa ratios for identical Adam models (the Jacobian rescale: `test_tp_kappa_rescale_adam.py`)."""
import pytest

from tensor_engine import ADAM, architecture_part
from tensor_engine.tp.kappa import RESOLUTION

from .tp_kappa_helpers import MLP_BASE, REPLICAS, SIGN_PROBE, _model, mlp


def test_identical_models_give_ratio_one_for_every_group():
    """Two copies of one model on shared replicas (`LimitModel.stream`): every ratio is exactly 1, with no Monte Carlo
    spread and no step term; its interval is 1 widened by the estimated rounding alone (`KAPPA_ROUNDING_ESTIMATE`,
    ~1e-8 from the logits, up to ~1e-4 where b reads b_perp's second difference, `_Line.curve`): below `RESOLUTION`."""
    part = architecture_part(_model(mlp(), ADAM, MLP_BASE), _model(mlp(), ADAM, MLP_BASE), ADAM, **SIGN_PROBE,
                             replicas=REPLICAS)
    for name, group in part.groups.items():
        (match,) = group.matches
        assert match.ratio == pytest.approx(1, abs=1e-12) and match.ratio_se == pytest.approx(0, abs=1e-12), name
        low, high = match.ratio_bounds
        assert 0 < 1 - low < RESOLUTION and 1 - low == pytest.approx(high - 1, rel=1e-6), (name, match.ratio_bounds)
