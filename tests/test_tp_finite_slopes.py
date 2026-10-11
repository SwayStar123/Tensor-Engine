from types import SimpleNamespace

from tensor_engine import Mono

from experiments.tp_finite_slopes import position_count, ray_exp, scaled_base_sizes, slope


def test_positions_axis_scales_the_training_sequence_with_width():
    assert [position_count(8, ratio, True) for ratio in (1, 2, 4)] == [8, 16, 32]
    assert [position_count(8, ratio, False) for ratio in (1, 2, 4)] == [8, 8, 8]


def test_finite_slope_uses_the_joint_width_positions_ray():
    ratios = [1.0, 2.0, 4.0]
    assert abs(slope(ratios, [r ** -0.5 for r in ratios]) + 0.5) < 1e-12
    assert ray_exp(Mono.of(width=-1, positions="1/2")) == -0.5


def test_base_width_override_changes_only_width_scaled_dimensions():
    traced = SimpleNamespace(
        bases={"width": 64},
        base_sizes={"model": 64, "latent": 32, "head": 16},
        graph=SimpleNamespace(dims={
            "model": SimpleNamespace(size=Mono.of(width=1)),
            "latent": SimpleNamespace(size=Mono.of(width=1)),
            "head": SimpleNamespace(size=Mono()),
        }),
    )
    assert scaled_base_sizes(traced, 16) == {"model": 16, "latent": 8, "head": 16}
