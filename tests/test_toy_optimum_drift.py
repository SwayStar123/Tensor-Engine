import numpy as np
import pytest

from experiments import toy_optimum_drift as tod

LRS = [-5.0, -4.5, -4.0, -3.5, -3.0]


def parabolas(vertex_of, widths=(32, 64, 128), seeds=(1, 2, 3), shift=None):
    """Losses (w - v)^2 on LRS with vertex v = vertex_of(width), moved by shift[seed] per seed."""
    shift = shift or {s: 0.0 for s in seeds}
    return {(w, lr, s): (lr - vertex_of(w) - shift[s]) ** 2 + 1.0 for w in widths for lr in LRS for s in seeds}


def test_vertices_recover_parabola_minimum_and_flag_an_edge():
    v = tod.vertices(parabolas(lambda w: -4.2), [32, 64, 128], [1, 2, 3])
    assert v == pytest.approx({32: -4.2, 64: -4.2, 128: -4.2})
    assert tod.vertices(parabolas(lambda w: -6.0), [32], [1]) == {32: None}


def test_slope_is_octaves_per_doubling():
    losses = parabolas(lambda w: -3.5 - 0.5 * np.log2(w / 32))
    assert tod.slope(losses, [32, 64, 128], [1, 2, 3]) == pytest.approx(-0.5)
    assert tod.slope(losses, [32, 64], [1]) == pytest.approx(-0.5)


def test_windows_and_window_slopes_of_a_flat_then_drifting_curve():
    widths = [32, 64, 128, 256]
    assert tod.windows(widths) == [[32, 64], [64, 128], [128, 256], [64, 128, 256]]
    flat_then_down = {32: -3.5, 64: -4.0, 128: -4.0, 256: -4.0}
    mean, per_seed = tod.window_slopes(parabolas(flat_then_down.get, widths), [64, 128, 256], [1, 2])
    assert mean == pytest.approx(0.0, abs=1e-9)
    assert per_seed == pytest.approx([0.0, 0.0], abs=1e-9)


def test_t_interval_over_seeds():
    m, lo, hi = tod.t_interval([1.0, 2.0, 3.0])
    assert m == 2.0
    assert (lo, hi) == pytest.approx((2 - 4.302652729911275 / np.sqrt(3), 2 + 4.302652729911275 / np.sqrt(3)))
    assert tod.t_interval([1.0]) is None
    assert tod.t_interval([1.0, None]) is None


def test_decomposition_is_engine_minus_wd0_with_per_seed_interval():
    widths = [32, 64, 128]
    shift = {1: -0.1, 2: 0.0, 3: 0.1}
    engine = parabolas(lambda w: -3.5 - 0.5 * np.log2(w / 32), widths, shift=shift)
    wd0 = parabolas(lambda w: -3.5 - 0.2 * np.log2(w / 32), widths, shift=shift)
    a, b, d, t = tod.decomposition(engine, wd0, widths, [1, 2, 3])
    assert (a, b, d) == pytest.approx((-0.5, -0.2, -0.3))
    assert t == pytest.approx((-0.3, -0.3, -0.3))


def test_common_seeds_intersects_over_widths_and_runs():
    a = {(32, -4.0, 1): 1.0, (32, -4.0, 2): 1.0, (64, -4.0, 1): 1.0}
    b = {(32, -4.0, 1): 1.0, (32, -4.0, 3): 1.0}
    assert tod.common_seeds(a) == [1]
    assert tod.common_seeds(a, b) == [1]
