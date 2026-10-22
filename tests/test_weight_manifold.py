import pytest

from tensor_engine import Mono
from tensor_engine.param_geometry import RowNormBall


def test_row_norm_ball_binding_caps_init_and_useful_update():
    ball = RowNormBall(Mono(), 2.0)
    coefficients = ball.coefficients(Mono(), Mono.of(width=1), Mono.of(width=1))

    assert coefficients.status == "active"
    assert coefficients.init == Mono.of(width="-1/2")
    assert coefficients.update == Mono.of(width="-1/2")


def test_row_norm_ball_inactive_leaves_coefficients_unchanged():
    ball = RowNormBall(Mono(), 2.0)
    init = Mono.of(width=-1)
    update = Mono.of(width=-1)
    coefficients = ball.coefficients(init, update, Mono.of(width=1))

    assert coefficients.status == "inactive"
    assert coefficients.init == init
    assert coefficients.update == update


def test_row_norm_ball_boundary_is_constant_dependent():
    coefficients = RowNormBall(Mono(), 2.0).coefficients(
        Mono.of(width="-1/2"), Mono.of(width="-1/2"), Mono.of(width=1))

    assert coefficients.status == "conditional"
    assert coefficients.init == Mono.of(width="-1/2")


def test_row_norm_ball_rejects_different_active_regimes_across_axes():
    ball = RowNormBall(Mono(), 2.0)
    with pytest.raises(ValueError, match="different active regimes.*Graph.along"):
        ball.coefficients(Mono.of(width=0, depth=-1), Mono(), Mono.of(width=1, depth=1))
