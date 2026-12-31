"""The Stiefel manifold and the spectral-norm ball (`calculus.Stiefel`, `calculus.SpectralBall`): their execution in
`EngineOptimizer`, their rules in `Assignment`, and the derivation-consistency check that the constraint does not bind."""
import copy
import math
from dataclasses import replace

import pytest
import torch

from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine import (ADAM, DUAL, MUON, DerivationError, Manifold, Mono, Sphere, SpectralBall, Stiefel,
                           derive_for, parameterize)
from tensor_engine.assumptions import ATTAINED_STEP_MAGNITUDE
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.calculus import (ORTHOGONAL_INPUT_CAPTURE, UNCERTIFIED_INPUT_CAPTURE, Assignment, Chain, Elementwise,
                                    transform_named)
from tensor_engine.model_zoo.models import mlp
from tensor_engine.param_geometry import is_matrix, is_vector, param_geometry
from tensor_engine.torch_optim import EngineOptimizer, update_config

DOUBLE = dict(dtype=torch.float64)


def _param(*shape, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.nn.Parameter(torch.randn(*shape, generator=generator, **DOUBLE))


def _grad(p, seed):
    return torch.randn(p.shape, generator=torch.Generator().manual_seed(seed), **DOUBLE)


def _singular_values(p):
    return torch.linalg.svdvals(p.detach().reshape(-1, p.shape[-2], p.shape[-1]))


def _group(p, constraint, direction="adam", lr=0.05, step="raw", **extra):
    sphere = constraint == "stiefel"
    return {"optimizer": Chain(transform_named(direction)), "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [p], "lr": lr, "direction": direction, "sphere": sphere, "step": step,
            "constraint": constraint,
            **extra}


def _run(optimizer, p, steps, seed=100):
    for t in range(steps):
        p.grad = _grad(p, seed + t)
        optimizer.step()
        yield p.detach().clone()


# ----- Stiefel execution ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(8, 5), (5, 8)])
def test_stiefel_projects_the_init_when_the_group_is_added(shape):
    p = _param(*shape)
    s = p.detach().norm() / math.sqrt(min(shape))
    EngineOptimizer([_group(p, "stiefel")])
    assert torch.allclose(_singular_values(p), s.expand(1, min(shape)), rtol=1e-10)


@pytest.mark.parametrize("direction", ["adam", "muon"])
@pytest.mark.parametrize("step", ["raw", "normalized"])
def test_stiefel_keeps_every_singular_value_at_s(direction, step):
    p = _param(8, 5)
    s = p.detach().norm() / math.sqrt(5)
    optimizer = EngineOptimizer([_group(p, "stiefel", direction, step=step)])
    for q in _run(optimizer, p, 6):
        assert torch.allclose(_singular_values(q), s.expand(1, 5), rtol=1e-5)
        assert torch.allclose(q.norm(), s * math.sqrt(5), rtol=1e-5)


def test_stiefel_normalized_step_has_length_lr_times_frobenius_norm():
    p = _param(8, 5)
    optimizer = EngineOptimizer([_group(p, "stiefel", step="normalized", lr=0.03)])
    lengths, retract = [], optimizer._retract

    def recording(m, group, state):
        lengths.append((m - before).norm().item())
        retract(m, group, state)
    optimizer._retract = recording
    for t in range(4):
        before, p.grad = p.detach().clone(), _grad(p, t)
        optimizer.step()
        assert lengths[-1] == pytest.approx(0.03 * before.norm().item(), rel=1e-9)


def test_stiefel_stacked_members_are_constrained_separately():
    p = _param(3, 5, 4)
    s = torch.stack([m.norm() / 2 for m in p.detach()])
    optimizer = EngineOptimizer([_group(p, "stiefel", group_ndim=1, out_ndim=1)])
    for q in [p.detach().clone(), *_run(optimizer, p, 4)]:
        assert torch.allclose(_singular_values(q), s[:, None].expand(3, 4), rtol=1e-5)


def test_stiefel_refuses_weight_decay_and_a_zero_or_rank_deficient_init():
    with pytest.raises(ValueError, match="radius replaces decay"):
        EngineOptimizer([_group(_param(4, 3), "stiefel", weight_decay=0.1)])
    with pytest.raises(UnsupportedMeasurementError, match="nonzero init"):
        EngineOptimizer([_group(torch.nn.Parameter(torch.zeros(4, 3, **DOUBLE)), "stiefel")])
    generator = torch.Generator().manual_seed(0)
    rank_one = torch.randn(8, 1, generator=generator) @ torch.randn(1, 6, generator=generator)
    with pytest.raises(UnsupportedMeasurementError, match="no unique polar factor"):     # float32: rank one to rounding
        EngineOptimizer([_group(torch.nn.Parameter(rank_one), "stiefel")])


def test_stiefel_refuses_a_non_finite_step():
    p = _param(4, 3)
    optimizer = EngineOptimizer([_group(p, "stiefel")])
    p.grad = torch.full(p.shape, math.nan, **DOUBLE)
    with pytest.raises(UnsupportedMeasurementError, match="non-finite"):
        optimizer.step()


def _clustered():
    """A 256 x 256 Stiefel point plus a step: singular values 1 + 1e-5 z, on which MKL's single-thread float32 SVD
    fails to converge (as at the width-1024 tangent test's seeds; on others it returns non-orthogonal factors)."""
    generator = torch.Generator().manual_seed(14)
    q, _ = torch.linalg.qr(torch.randn(256, 256, generator=generator, **DOUBLE))
    return (q * (1 + 1e-5 * torch.randn(256, generator=generator, **DOUBLE))).float()


def _assert_polar(p, m, s):
    """p is s U V^T of m's float64 SVD to float32 rounding, with orthonormal columns (rows, if wide) to a
    length-max(m, n) dot product's rounding."""
    u, _, vh = torch.linalg.svd(m.double(), full_matrices=False)
    eps = torch.finfo(torch.float32).eps
    x = p.detach().double() / s
    assert (x - u @ vh).abs().max() <= eps
    x = x if m.shape[0] >= m.shape[1] else x.T
    assert (x.T @ x - torch.eye(min(m.shape), **DOUBLE)).abs().max() <= max(m.shape) * eps


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("matrix", [_clustered, lambda: torch.randn(64, 24), lambda: torch.randn(5, 40)],
                         ids=["clustered", "tall", "wide"])
def test_stiefel_projection_is_the_polar_factor(matrix):
    torch.manual_seed(0)
    m = matrix()
    p = torch.nn.Parameter(m.clone())
    EngineOptimizer([_group(p, "stiefel")])
    _assert_polar(p, m, m.norm().double() / math.sqrt(min(m.shape)))


@pytest.mark.usefixtures("one_thread")
def test_stiefel_tangent_step_retracts_to_the_polar_factor():
    """A Muon tangent step from the clustered point, retracted: s U V^T of the stepped matrix (stepped unretracted by a
    second optimizer from the same init)."""
    p, stepped = (torch.nn.Parameter(_clustered()) for _ in range(2))
    optimizer, unretracted = (EngineOptimizer([_group(q, "stiefel", "muon", step="tangent")]) for q in (p, stepped))
    unretracted._retract = lambda *args: None
    s = p.detach().norm().double() / math.sqrt(256)
    p.grad = torch.randn(p.shape, generator=torch.Generator().manual_seed(1))
    stepped.grad = p.grad.clone()
    optimizer.step()
    unretracted.step()
    _assert_polar(p, stepped.detach(), s)


# ----- spectral ball execution ---------------------------------------------------------------------------------

def _clip(m, r):
    u, s, vh = torch.linalg.svd(m, full_matrices=False)
    return u @ torch.diag(s.clamp(max=r)) @ vh


def test_ball_clips_a_step_that_leaves_it_and_equals_the_free_step_inside():
    p, free = _param(6, 4), _param(6, 4)
    r = torch.linalg.matrix_norm(p.detach(), ord=2)
    ball, plain = EngineOptimizer([_group(p, "spectral_ball")]), EngineOptimizer([_group(free, None)])
    outside = inside = 0
    for t in range(12):
        for optimizer in (ball, plain):
            optimizer.param_groups[0]["lr"] = 1.0 if t % 3 == 0 else 0.002     # steps that do and do not leave the ball
        free.data.copy_(p.detach())
        if p in ball.state:
            plain.state[free] = copy.deepcopy(ball.state[p])      # the same moments: it is the free step from here
        p.grad = free.grad = _grad(p, t)
        plain.step()
        ball.step()
        assert torch.linalg.matrix_norm(p.detach(), ord=2) <= r * (1 + 1e-12)
        if torch.linalg.matrix_norm(free.detach(), ord=2) > r:
            outside += 1
            assert torch.allclose(p.detach(), _clip(free.detach(), r), rtol=1e-10, atol=1e-12)
        else:
            inside += 1
            assert torch.equal(p.detach(), free.detach())
    assert outside and inside


@pytest.mark.parametrize("coupled", [False, True])
def test_ball_radius_is_the_init_spectral_norm_and_weight_decay_applies(coupled):
    """Decoupled decay shrinks the weight before the radius is read; coupled L2 only adds to the gradient."""
    p = _param(6, 4)
    p0, r = p.detach().clone(), torch.linalg.matrix_norm(p.detach(), ord=2)
    optimizer = EngineOptimizer([_group(p, "spectral_ball", lr=0.1, weight_decay=0.5, gradient_coupled_l2=coupled)])
    p.grad = torch.zeros_like(p)
    optimizer.step()
    assert torch.allclose(optimizer.state[p]["radius"], r, rtol=1e-12)
    if not coupled:
        assert torch.allclose(p.detach(), p0 * (1 - 0.1 * 0.5), rtol=1e-12)


def test_ball_radius_under_coupled_l2_is_the_init_spectral_norm():
    """Coupled L2 adds wd W to the gradient and shrinks nothing before the step, so the radius is the init's norm."""
    p = _param(6, 4)
    r = torch.linalg.matrix_norm(p.detach(), ord=2)
    optimizer = EngineOptimizer([_group(p, "spectral_ball", lr=0.1, weight_decay=0.5, gradient_coupled_l2=True)])
    p.grad = torch.zeros_like(p)
    optimizer.step()
    assert torch.allclose(optimizer.state[p]["radius"], r, rtol=1e-12)


def test_ball_refuses_a_first_step_that_decays_the_init_away():
    p = _param(6, 4)
    optimizer = EngineOptimizer([_group(p, "spectral_ball", lr=0.5, weight_decay=2.0)])
    p.grad = torch.zeros_like(p)
    with pytest.raises(ValueError, match="erases the init"):
        optimizer.step()


def test_ball_stacked_members_are_clipped_separately():
    p = _param(3, 5, 4)
    radii = _singular_values(p)[:, 0]
    optimizer = EngineOptimizer([_group(p, "spectral_ball", lr=2.0, group_ndim=1, out_ndim=1)])
    for q in _run(optimizer, p, 4):
        assert (_singular_values(q)[:, 0] <= radii * (1 + 1e-12)).all()
    assert torch.allclose(_singular_values(q)[:, 0], radii, rtol=1e-9)    # a large step ends on the boundary


# ----- group validation ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("config, match", [
    ({"constraint": "stiefel", "sphere": False}, "stiefel needs sphere=True"),
    ({"constraint": "stiefel", "sphere": True, "per": "row"}, "stiefel needs sphere=True and per='matrix'"),
    ({"constraint": "spectral_ball", "sphere": True, "step": "raw"}, "spectral_ball needs sphere=False"),
    ({"constraint": "spectral_ball", "sphere": False, "step": "normalized"}, "step='raw'"),
    ({"constraint": "oblique"}, "unknown constraint 'oblique'"),
])
def test_invalid_constraint_combinations_raise(config, match):
    group = {"optimizer": ADAM, "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [_param(4, 3)], "lr": 0.1, "direction": "adam", **config}
    with pytest.raises(ValueError, match=match):
        EngineOptimizer([group])


def test_update_config_adds_the_constraint_key_only_for_constraints():
    graph = mlp(2)
    geometry = param_geometry(graph)
    param, g = graph.params["W_h1"], geometry["W_h1"]
    for optimizer, expected in ((Sphere(ADAM), {"sphere": True, "per": "matrix", "step": "normalized"}),
                                (_assignment(ADAM, Stiefel(step="raw")),
                                 {"sphere": True, "per": "matrix", "step": "raw", "constraint": "stiefel"}),
                                (_assignment(ADAM, SpectralBall()),
                                 {"sphere": False, "per": "matrix", "step": "raw", "constraint": "spectral_ball"})):
        config = update_config(optimizer, param, g)
        assert {k: config[k] for k in expected} == expected
        assert ("constraint" in config) == ("constraint" in expected)


# ----- rules ---------------------------------------------------------------------------------------------------

def _assignment(optimizer, manifold):
    return Assignment([(is_vector, optimizer, None), (is_matrix, optimizer, manifold)], f"{optimizer.name}+{manifold}")


def _rules(optimizer):
    derivation = derive_for(mlp(2), optimizer)
    return derivation, parameterize(derivation, optimizer)


@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=lambda o: o.name)
def test_ball_rules_are_the_unconstrained_optimizers(optimizer):
    """lr, eps, weight decay, betas and the noise powers all stay the inner optimizer's."""
    ball = _assignment(optimizer, SpectralBall())
    _, free_rules = _rules(optimizer)
    _, ball_rules = _rules(ball)
    graph = mlp(2)
    geometry = param_geometry(graph)
    matrices = {name for name, p in graph.params.items() if p.is_matrix}
    kept = {name for name in matrices if optimizer.transform_for(graph.params[name], geometry[name]).keeps_row_space}
    assert ball_rules.keys() == free_rules.keys()
    for name, free in free_rules.items():
        expected = replace(free, stock=None) if name in matrices else free     # no plain step
        if name in kept:    # its clip leaves Muon's row space: the capture is uncertified and rests on attainment
            assert set(ball_rules[name].assumes) == (set(free.assumes) - {ORTHOGONAL_INPUT_CAPTURE}) | {
                UNCERTIFIED_INPUT_CAPTURE, ATTAINED_STEP_MAGNITUDE}
            assert free.capture is not None and ball_rules[name].capture is None
            # no certified capture, so no floor premise to deduplicate beside attainment
            assert free.deduplicated and ball_rules[name].deduplicated == ()
            expected = replace(expected, assumes=ball_rules[name].assumes, capture=None, deduplicated=())
        assert ball_rules[name] == expected, name
    assert bool(kept) == (optimizer is MUON)
    for name, g in param_geometry(graph).items():
        param = graph.params[name]
        assert ball.noise_powers(param, g) == optimizer.noise_powers(param, g)
        assert ball.normalises_after_filter(param, g) == optimizer.normalises_after_filter(param, g)
        assert ball.second_moment_sized(param, g) == optimizer.second_moment_sized(param, g)
        assert ball.below_damping_degree(param, g) == optimizer.below_damping_degree(param, g)
        assert ball.memory_class_for(param, g) == optimizer.memory_class_for(param, g)
    assert any(r.weight_decay is not None for r in ball_rules.values())


def test_coupled_l2_is_the_inner_optimizers_in_a_ball():
    """A spectral ball keeps the inner's gradient-coupled L2 and its declared lambda, so its rules refuse a missing
    training scale as the free optimizer's do (a fixed radius refuses coupled L2: its plant)."""
    l2 = Chain(Elementwise(), "adam_l2", gradient_coupled_l2=True, coupled_decay=0.1)
    graph = mlp(2)
    param, g = graph.params["W_h1"], param_geometry(graph)["W_h1"]
    ball = _assignment(l2, SpectralBall())
    assert ball.gradient_coupled_l2_for(param, g) and ball.coupled_l2_decay(param, g) == 0.1
    for optimizer in (l2, ball):
        with pytest.raises(ValueError, match="gradient-coupled L2 requires batch/duration training assumptions"):
            _rules(optimizer)


@pytest.mark.parametrize("step", ["normalized", "raw"])
@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=lambda o: o.name)
def test_stiefel_rules_are_the_matrix_spheres(optimizer, step):
    stiefel, sphere = _assignment(optimizer, Stiefel(step=step)), Sphere(optimizer, step=step)
    _, stiefel_rules = _rules(stiefel)
    _, sphere_rules = _rules(sphere)
    assert stiefel_rules == sphere_rules
    graph = mlp(2)
    for name, g in param_geometry(graph).items():
        param = graph.params[name]
        for rule in ("noise_powers", "normalises_after_filter", "second_moment_sized", "below_damping_degree",
                     "memory_class_for", "records_for", "rule_data_for"):
            assert getattr(stiefel, rule)(param, g) == getattr(sphere, rule)(param, g), (name, rule)
    assert all(r.weight_decay is None for n, r in stiefel_rules.items() if graph.params[n].is_matrix)


def test_stiefel_and_ball_need_a_nonzero_init():
    graph = mlp(2, zero_bias=True)
    zero = replace(graph.params["W_h1"], zero_init=True)
    for manifold in (Stiefel(), SpectralBall(), Manifold()):
        assert not manifold.holds(zero)
        assert manifold.holds(graph.params["W_h1"])


# ----- the consistency check -----------------------------------------------------------------------------------

@pytest.mark.parametrize("manifold", [Stiefel(), Stiefel(step="raw"), SpectralBall()], ids=["stiefel", "stiefel_raw", "ball"])
@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=lambda o: o.name)
def test_the_derived_step_fits_under_the_init_spectral_norm(optimizer, manifold):
    """muP hidden, readout and input matrices: the constraint does not bind, so the derived exponents stand."""
    assignment = _assignment(optimizer, manifold)
    derivation, rules = _rules(assignment)
    matrices = {name for name, p in derivation.graph.params.items() if p.is_matrix}
    assert matrices == {"W_in", "W_h1", "W_out"}
    assert all(rules[name].lr is not None for name in matrices)


def test_the_constraint_binds_when_the_step_outgrows_the_init():
    """A step with entries n^-1/2 on a width x width matrix has spectral norm n^(1/2) (aligned: its Frobenius norm),
    above the init's n^0, so the cap would change the dynamics: the derivation refuses."""
    assignment = _assignment(ADAM, SpectralBall())
    derivation, _ = _rules(assignment)
    r = derivation.params["W_h1"]
    big = replace(r, mu=Mono.of(width=-0.5))
    with pytest.raises(DerivationError, match=r"the constraint binds at scale: W_h1.*step has spectral norm.*init's"):
        assignment.lr(big, Mono())
    assert assignment.lr(r, Mono()) == ADAM.lr(r, Mono())


def test_incomparable_exponents_also_refuse():
    assignment = _assignment(ADAM, Stiefel())
    derivation, _ = _rules(assignment)
    r = derivation.params["W_h1"]
    with pytest.raises(DerivationError, match="the constraint binds at scale"):
        assignment.lr(replace(r, mu=Mono.of(width=-1, depth=1)), Mono())


@pytest.mark.parametrize("manifold", [Stiefel(), SpectralBall()], ids=["stiefel", "ball"])
def test_dual_composes_with_the_constraints(manifold):
    """DUAL is an inner optimizer like any other: the constraint projects after its per-parameter dual step (spectral
    for the hidden matrix, unit-RMS columns for the lookup), its derived steps fit under the init's spectral norm, and
    the executed matrices stay on the manifold (every singular value at s) or in the ball."""
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.validate import draw_inputs
    assignment = _assignment(DUAL, manifold)
    derivation, rules = _rules(assignment)
    matrices = ("W_in", "W_h1", "W_out")
    assert all(rules[name].lr is not None for name in matrices)
    torch.manual_seed(0)
    graph = mlp(2)
    model = GraphModel(graph, derivation, rules, Shape({n: 8 for n in graph.dims}, {"width": 1.0}, {})).double()
    groups = param_groups(model, 0.05, 1e-8, optimizer=assignment, base_betas=(0.9, 0.99))
    assert {g["name"]: (g["direction"], g.get("constraint")) for g in groups if g["name"][:-3] in matrices} == {
        f"{name}__0": ("dual", manifold.constraint) for name in matrices}
    init = {name: torch.linalg.svdvals(model.params[f"{name}__0"].detach()) for name in matrices}
    optimizer = EngineOptimizer(groups)
    inputs = draw_inputs(model, 2, 3)
    for _ in range(3):
        optimizer.zero_grad()
        (logits,), _ = model(None, inputs=inputs)
        logits.sum().backward()
        optimizer.step()
    for name in matrices:
        values = torch.linalg.svdvals(model.params[f"{name}__0"].detach())
        if manifold.constraint == "stiefel":     # projected when the group was added
            s = init[name].square().sum().sqrt() / math.sqrt(len(init[name]))
            torch.testing.assert_close(values, torch.full_like(values, s.item()), rtol=1e-9, atol=0)
        else:
            assert values.max() <= init[name].max() * (1 + 1e-9)
