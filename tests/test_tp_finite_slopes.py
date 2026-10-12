from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensor_engine import Mono
from tensor_engine.frontend import trace

from experiments import tp_finite_slopes
from experiments.tp_finite_slopes import position_count, ray_exp, scaled_base_sizes, slope


class TinyTokenModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embedding = nn.Embedding(256, width)
        self.output = nn.Linear(width, 256, bias=False)

    def forward(self, tokens):
        return self.output(self.embedding(tokens))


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


@pytest.mark.parametrize("width", [0, -1, 0.5, True])
def test_base_width_rejects_non_positive_integers(width):
    traced = SimpleNamespace(bases={"width": 64}, base_sizes={}, graph=SimpleNamespace(dims={}))
    with pytest.raises(ValueError, match=rf"positive integer, got {width!r}"):
        scaled_base_sizes(traced, width)


def test_base_width_rejects_dimensions_rounded_to_zero():
    traced = SimpleNamespace(
        bases={"width": 64},
        base_sizes={"model": 64, "latent": 1},
        graph=SimpleNamespace(dims={
            "model": SimpleNamespace(size=Mono.of(width=1)),
            "latent": SimpleNamespace(size=Mono.of(width=1)),
        }),
    )
    with pytest.raises(ValueError, match="base width 1 scales dimension 'latent' to 0"):
        scaled_base_sizes(traced, 1)


@pytest.mark.parametrize("steps", [0, -1, 0.5, True])
def test_measure_rejects_non_positive_integer_steps(monkeypatch, steps):
    monkeypatch.setattr(tp_finite_slopes, "traced", lambda _: pytest.fail("validation must precede tracing"))
    with pytest.raises(ValueError, match=rf"steps must be a positive integer, got {steps!r}"):
        tp_finite_slopes.measure("tiny", steps=steps)


def test_measure_executes_a_joint_width_positions_ray_end_to_end(monkeypatch):
    traced = trace(
        TinyTokenModel,
        lambda _: (torch.randint(0, 256, (1, 3)),),
        None,
        {"tokens": "BT"},
        axes={"width": (4, 8)},
    )
    calls = []
    real_finite_trace = tp_finite_slopes.finite_trace

    def recording_finite_trace(graph, *args, **kwargs):
        tokens = args[5]
        scale = args[4]
        calls.append((tokens.shape[1], scale, graph.positions))
        return real_finite_trace(graph, *args, **kwargs)

    monkeypatch.setattr(tp_finite_slopes, "traced", lambda _: traced)
    monkeypatch.setattr(tp_finite_slopes, "finite_trace", recording_finite_trace)
    result = tp_finite_slopes.measure(
        "tiny", ratios=(1, 2), seeds=1, positions=2, depth=1,
        base_width=2, positions_axis=True,
    )

    assert [length for length, _, _ in calls] == [2, 4]
    assert [scale for _, scale, _ in calls] == [
        {"width": 1.0, "positions": 1.0},
        {"width": 2.0, "positions": 2.0},
    ]
    assert all(positions.get("positions") == 1 for _, _, positions in calls)
    assert result["engine"][("grad", "embedding_ids")] == -0.5
    assert ("value", "output.weight") in result["slopes"]
