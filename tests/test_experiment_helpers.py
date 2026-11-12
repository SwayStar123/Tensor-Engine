import numpy as np
import pytest

from experiments.depth_coherence import graph_for
from experiments.reporting import quadratic_optimum


def test_depth_coherence_experiment_imports_and_builds_its_models():
    for architecture in ("mlp", "transformer"):
        graph = graph_for(architecture, None, tied=False)
        assert graph.loss_inputs


def test_alpha_half_interior_imports_without_running_the_experiment():
    from experiments import alpha_half_interior

    assert callable(alpha_half_interior.main)
    assert alpha_half_interior.graph.loss_inputs


def test_quadratic_optimum_flags_extrapolation_and_keeps_grid_best():
    optimum = quadratic_optimum([0.5, 2 / 3, 0.8], [1.2, 1.1, 1.05])
    assert optimum.grid == 0.8
    assert optimum.fit is not None and optimum.fit > 0.8
    assert optimum.flag == "extrapolated"
    assert quadratic_optimum([0.5, 0.8], [1.0, 0.9]).flag == "fewer than 3 points"


def test_edge_vertex_is_excluded_from_drift_and_bootstrap():
    from experiments.reporting import bootstrap_optimum, drift
    xs, losses = [0, 1, 2, 3, 4], [.09, .49, 2.89, 5, 9]
    edge = quadratic_optimum(xs, losses)
    assert edge.flag == "edge"
    assert abs(edge.fit - .3) < 1e-12
    assert drift([64, 128], [edge, quadratic_optimum(xs, [4, 1, 0, 1, 4])]) is None
    intervals, slope = bootstrap_optimum({64: {s: dict(zip(xs, losses)) for s in range(3)}})
    assert intervals[64] is None and slope is None


def test_xarch_optimum_fits_log_loss_and_refuses_edges_or_missing_neighbours():
    from experiments.xarch_transfer import fit_optimum

    xs = np.arange(-2.0, 3.0)
    losses = np.exp((xs - 0.25) ** 2)
    assert fit_optimum(xs, losses) == pytest.approx(0.25, abs=1e-12)
    assert fit_optimum(xs, np.exp((xs - xs[0]) ** 2)) is None
    assert fit_optimum(xs, np.exp((xs - xs[-1]) ** 2)) is None
    assert fit_optimum(xs, np.full(len(xs), np.inf)) is None
    losses[3] = np.inf
    assert fit_optimum(xs, losses) is None
