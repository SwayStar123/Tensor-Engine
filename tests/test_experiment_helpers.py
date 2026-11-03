import torch

from experiments.anytime_eval import force_switch, scale_level, set_alpha
from experiments.depth_coherence import graph_for
from experiments.reporting import quadratic_optimum
from tensor_engine.torch_optim import EngineOptimizer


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


def test_anytime_level_half_level_one_is_shipped_optimizer_bit_for_bit():
    """The level experiment's default overrides leave the shipped CPU update path unchanged."""
    parameters = [torch.nn.Parameter(torch.tensor([[1.0, 0.0], [0.0, float(k)]])) for k in (1, 2)]
    altered = [torch.nn.Parameter(p.detach().clone()) for p in parameters]
    group = {"lr": 1.0, "sphere": True, "per": "matrix", "side": "out", "direction": "adam"}
    shipped = EngineOptimizer([{"betas": (0.9, 0.99), **group, "params": parameters}], lr_free=True, anytime=True)
    experiment = EngineOptimizer([{"betas": (0.9, 0.99), **group, "params": altered}], lr_free=True, anytime=True)
    set_alpha(experiment, 0.5)
    t0 = 2
    for opt in (shipped, experiment):
        force_switch(opt, t0)
    for step in range(t0 + 10):
        gradient = torch.tensor([[0.2 + step, -0.3], [0.4, 0.1 - step]])
        for i, (parameter, changed) in enumerate(zip(parameters, altered)):
            parameter.grad = gradient.clone() * (i + 1)
            changed.grad = parameter.grad.clone()
        shipped.step()
        experiment.step()
        for opt in (shipped, experiment):
            force_switch(opt, t0)
        scale_level(experiment, 1.0)
        assert all(torch.equal(p, changed) for p, changed in zip(parameters, altered))
    assert shipped.t0 == experiment.t0 == t0
    assert shipped.t == experiment.t == t0 + 10


def test_edge_vertex_is_excluded_from_drift_and_bootstrap():
    from experiments.reporting import bootstrap_optimum, drift
    xs, losses = [0, 1, 2, 3, 4], [.09, .49, 2.89, 5, 9]
    edge = quadratic_optimum(xs, losses)
    assert edge.flag == "edge"
    assert abs(edge.fit - .3) < 1e-12
    assert drift([64, 128], [edge, quadratic_optimum(xs, [4, 1, 0, 1, 4])]) is None
    intervals, slope = bootstrap_optimum({64: {s: dict(zip(xs, losses)) for s in range(3)}})
    assert intervals[64] is None and slope is None
