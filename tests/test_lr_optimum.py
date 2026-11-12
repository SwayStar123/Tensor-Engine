"""NumPy-only checks of the shared experiment parabola fitter."""

import numpy as np
import pytest

from experiments.reporting import quadratic_optimum, quadratic_vertex


@pytest.mark.parametrize("method", ["least_squares", "interpolate", "equally_spaced"])
def test_quadratic_vertex_recovers_planted_optimum(method):
    xs = np.array([-1.0, 0.0, 1.0])
    vertex, curvature = quadratic_vertex(xs, 3 * (xs - 0.25) ** 2 + 2, method=method)
    assert vertex == pytest.approx(0.25, abs=1e-12)
    assert curvature == pytest.approx(3.0, abs=1e-12)


@pytest.mark.parametrize("boundary", [-1.0, 1.0])
@pytest.mark.parametrize("method", ["least_squares", "interpolate", "equally_spaced"])
def test_quadratic_vertex_preserves_an_optimum_at_the_sweep_boundary(method, boundary):
    xs = np.array([-1.0, 0.0, 1.0])
    losses = (xs - boundary) ** 2 + 2
    vertex, curvature = quadratic_vertex(xs, losses, method=method)
    assert vertex == pytest.approx(boundary, abs=1e-12)
    assert curvature == pytest.approx(1.0, abs=1e-12)


def test_reporting_flags_a_boundary_grid_best_without_clipping_its_vertex():
    xs = np.array([0.0, 1.0, 2.0])
    report = quadratic_optimum(xs, (xs - 0.25) ** 2 + 2)
    assert report.grid == 0.0
    assert report.fit == pytest.approx(0.25, abs=1e-12)
    assert report.flag == "edge"


def test_interpolation_preserves_batches_and_nonuniform_grid_spacing():
    xs = np.array([[-3.0, -1.0, 2.0], [5.0, 6.0, 9.0]])
    optima = np.array([-0.25, 6.25])
    vertex, curvature = quadratic_vertex(xs, 2 * (xs - optima[:, None]) ** 2 + 1, method="interpolate")
    np.testing.assert_allclose(vertex, optima, rtol=0, atol=1e-12)
    np.testing.assert_allclose(curvature, [2.0, 2.0], rtol=0, atol=1e-12)


def test_fixed_window_can_keep_a_concave_vertex_without_a_grid_fallback():
    xs = [-0.5, 0.0, 0.5]
    losses = [-(x - 0.125) ** 2 for x in xs]
    guarded, curvature = quadratic_vertex(xs, losses, method="equally_spaced")
    assert np.isnan(guarded)
    assert curvature == -1.0
    vertex, curvature = quadratic_vertex(xs, losses, method="equally_spaced", allow_nonconvex=True)
    assert vertex == 0.125
    assert curvature == -1.0
