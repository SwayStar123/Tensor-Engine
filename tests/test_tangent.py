"""The tangent step (`calculus.ManifoldStep.TANGENT`, `tangent.steepest`): steepest descent on a Stiefel manifold's or a
sphere's tangent space in a transform's norm. Its execution against independent solves, its rules in `Assignment`, and
a derive-and-execute check through `GraphModel`, `param_groups` and `EngineOptimizer`."""
import math

import numpy as np
import pytest
import torch
from scipy.linalg import null_space
from scipy.optimize import linprog, minimize

from tensor_engine import ADAM, DUAL, MUON, DerivationError, Manifold, Mono, Stiefel, derive_for, parameterize
from tensor_engine.calculus import LION, TANGENT_STEP, Assignment, MemoryClass
from tensor_engine.model_zoo.models import mlp
from tensor_engine.param_geometry import is_matrix, is_vector, param_geometry
from tensor_engine.tangent import UnitBall, steepest
from tensor_engine.torch_optim import EngineOptimizer

DOUBLE = dict(dtype=torch.float64)

# (constraint, per, side, shape): every normal space `tangent.normal` handles
CONSTRAINTS = [("stiefel", "matrix", "in", (6, 3)), ("stiefel", "matrix", "in", (4, 4)),
               ("stiefel", "matrix", "in", (3, 5)), (None, "matrix", "in", (4, 3)), (None, "row", "in", (4, 3)),
               (None, "row", "out", (4, 3))]
BALLS = [UnitBall("matrix", (0.5, -0.5)), UnitBall("columns", (0.5, 0.0)), UnitBall("rows", (0.0, -0.5)),
         UnitBall("entries")]


def _point(constraint, shape, seed):
    """A point of the constraint set: a Stiefel matrix with singular values 2, or a Gaussian matrix (any nonzero
    matrix is on its own sphere)."""
    generator = torch.Generator().manual_seed(seed)
    w = torch.randn(*shape, generator=generator, **DOUBLE)
    if constraint == "stiefel":
        u, _, vh = torch.linalg.svd(w, full_matrices=False)
        w = 2 * u @ vh
    return w, torch.randn(*shape, generator=generator, **DOUBLE)


def _constraints(a, w, constraint, per, side):
    """The tangent constraints' values at a, written out from their definitions (not `tangent.normal`)."""
    if constraint == "stiefel":
        m = w.T @ a + a.T @ w if w.shape[0] >= w.shape[1] else w @ a.T + a @ w.T
        return m[np.triu_indices(m.shape[0])]
    if per == "matrix":
        return np.array([np.sum(w * a)])
    return np.sum(w * a, axis=1 if side == "in" else 0)


def _tangent_basis(w, constraint, per, side):
    """An orthonormal basis (columns, flattened matrices) of the tangent space: the constraints' null space."""
    shape = w.shape
    rows = [_constraints(e.reshape(shape), w, constraint, per, side) for e in np.eye(w.size)]
    return null_space(np.array(rows).T)


def _radius(ball, shape):
    return shape[0] ** ball.radius[0] * shape[1] ** ball.radius[1]


def _dual_norm(x, ball, r):
    if ball.blocks == "matrix":
        return r * np.linalg.svd(x, compute_uv=False).sum()
    if ball.blocks == "entries":
        return r * np.abs(x).sum()
    return r * np.linalg.norm(x, axis=0 if ball.blocks == "columns" else 1).sum()


def _block_norms(a, ball):
    if ball.blocks == "matrix":
        return np.linalg.svd(a, compute_uv=False)
    if ball.blocks == "entries":
        return np.abs(a).ravel()
    return np.linalg.norm(a, axis=0 if ball.blocks == "columns" else 1)


def _independent_bounds(g, w, ball, constraint, per, side):
    """(lower, upper) on max <g, A> over tangent A in the ball, by methods sharing nothing with ADMM: the value of a
    feasible point (a linear program for the entries; SLSQP over a tangent basis, each block's norm at most r,
    rescaled into the ball) and a dual value, r ||g - n||_* minimised over the normal space n (Powell, then
    Nelder-Mead; any n gives an upper bound by weak duality)."""
    basis, shape, r = _tangent_basis(w, constraint, per, side), w.shape, _radius(ball, w.shape)
    normal = null_space(basis.T)
    if ball.blocks == "entries":
        result = linprog(-g.ravel(), A_eq=normal.T, b_eq=np.zeros(normal.shape[1]), bounds=(-r, r), method="highs")
        return -result.fun, -result.fun
    blocks = {"type": "ineq", "fun": lambda t: r ** 2 - _block_norms((basis @ t).reshape(shape), ball) ** 2}
    result = minimize(lambda t: -(g.ravel() @ basis @ t), np.zeros(basis.shape[1]), method="SLSQP",
                      constraints=[blocks], options=dict(ftol=1e-15, maxiter=2000))
    a = (basis @ result.x).reshape(shape)
    lower = np.sum(g * a) / max(1.0, _block_norms(a, ball).max() / r)

    def dual(nu):
        return _dual_norm(g - (normal @ nu).reshape(shape), ball, r)
    result = minimize(dual, np.zeros(normal.shape[1]), method="Powell", options=dict(xtol=1e-12, ftol=1e-14))
    upper = minimize(dual, result.x, method="Nelder-Mead", options=dict(xatol=1e-12, fatol=1e-14)).fun
    return lower, upper


@pytest.mark.parametrize("ball", BALLS, ids=lambda b: b.blocks)
@pytest.mark.parametrize("constraint, per, side, shape", CONSTRAINTS,
                         ids=lambda v: v if isinstance(v, str) else str(v))
def test_tangent_step_matches_an_independent_solve(constraint, per, side, shape, ball):
    """The executed step is tangent to 1e-10 relative and in the unit ball; its value <g, A> is at most an independent
    dual bound (A is feasible) and within the requested certified gap of an independent feasible point's value."""
    gap = 1e-4 if ball.blocks == "entries" else 1e-7      # the ℓ∞ ball's linear program converges sublinearly
    for seed in range(3):
        w, g = _point(constraint, shape, seed)
        step = steepest(g, w, ball, constraint, per, side, gap, 100000)
        a, w_np, g_np = step.numpy(), w.numpy(), g.numpy()
        violation = np.abs(_constraints(a, w_np, constraint, per, side)).max()
        assert violation <= 1e-10 * np.abs(a).max() * np.abs(w_np).max()
        assert ball.norm(step) <= 1 + 1e-12
        lower, upper = _independent_bounds(g_np, w_np, ball, constraint, per, side)
        value = float(np.sum(g_np * a))
        assert value <= upper * (1 + 1e-12)
        assert value >= lower * (1 - gap)


def test_a_gradient_without_tangent_part_takes_no_step():
    w, _ = _point("stiefel", (5, 3), 0)
    assert not steepest(torch.zeros(5, 3, **DOUBLE), w, BALLS[0], "stiefel", "matrix", "in", 1e-3, 10).any()


def test_an_unmet_gap_raises_with_the_gap_reached():
    w, g = _point("stiefel", (6, 3), 1)
    with pytest.raises(RuntimeError, match=r"relative gap .* above 1e-12 after 2 iterations"):
        steepest(g, w, UnitBall("entries"), "stiefel", "matrix", "in", 1e-12, 2)


# ----- execution in EngineOptimizer ----------------------------------------------------------------------------

def _group(p, direction, constraint, per="matrix", side="in", lr=0.05, **extra):
    return {"params": [p], "lr": lr, "direction": direction, "sphere": True, "step": "tangent", "per": per,
            "side": side, "constraint": constraint, **extra}


@pytest.mark.parametrize("constraint, per, side, shape", CONSTRAINTS,
                         ids=lambda v: v if isinstance(v, str) else str(v))
@pytest.mark.parametrize("direction", ["muon", "lion"])
def test_executed_steps_are_unit_tangent_steps_and_stay_on_the_manifold(constraint, per, side, shape, direction):
    """Every executed step is a unit-norm tangent vector at the iterate (recorded before the retraction), and the
    retraction keeps the matrix on its Stiefel manifold (every singular value at s) or its sphere(s)."""
    generator = torch.Generator().manual_seed(0)
    p = torch.nn.Parameter(torch.randn(*shape, generator=generator, **DOUBLE))
    optimizer = EngineOptimizer([_group(p, direction, constraint, per, side)])
    ball = optimizer.param_groups[0]["transform"].unit_ball()
    s = p.detach().norm() / math.sqrt(min(shape))
    radius = p.detach().norm(dim=None if per == "matrix" else 1 if side == "in" else 0)
    steps, retract = [], optimizer._retract

    def recording(m, group, state):
        steps.append((before, (before - m) / group["lr"]))
        retract(m, group, state)
    optimizer._retract = recording
    for t in range(4):
        before, p.grad = p.detach().clone(), torch.randn(*shape, generator=generator, **DOUBLE)
        optimizer.step()
        w, a = steps[-1]
        violation = np.abs(_constraints(a.numpy(), w.numpy(), constraint, per, side)).max()
        assert violation <= 1e-10 * a.abs().max().item() * w.abs().max().item()
        assert ball.norm(a) == pytest.approx(1, abs=1e-9)
        if constraint == "stiefel":
            torch.testing.assert_close(torch.linalg.svdvals(p.detach()), s.expand(min(shape)), rtol=1e-12, atol=0)
        else:
            norms = p.detach().norm(dim=None if per == "matrix" else 1 if side == "in" else 0)
            torch.testing.assert_close(norms, radius, rtol=1e-12, atol=0)


@pytest.mark.parametrize("group, match", [
    (dict(direction="adam"), "no norm's LMO"),
    (dict(sphere=False, constraint=None), "needs a manifold"),
    (dict(sphere=False, constraint="spectral_ball"), "spectral_ball needs sphere=False and step='raw'"),
])
def test_invalid_tangent_groups_raise(group, match):
    p = torch.nn.Parameter(torch.randn(4, 3, **DOUBLE))
    with pytest.raises(ValueError, match=match):
        EngineOptimizer([{**_group(p, "muon", "stiefel"), **group}])


def test_lr_free_refuses_tangent_steps():
    p = torch.nn.Parameter(torch.randn(4, 3, **DOUBLE))
    with pytest.raises(ValueError, match="raw or tangent steps"):
        EngineOptimizer([_group(p, "muon", None)], lr_free=True)


# ----- rules ---------------------------------------------------------------------------------------------------

def _assignment(optimizer, manifold):
    return Assignment([(is_vector, ADAM, None), (is_matrix, optimizer, manifold)],
                      f"{optimizer.name}+{manifold.description}")


@pytest.mark.parametrize("optimizer", [MUON, DUAL, LION], ids=lambda o: o.name)
@pytest.mark.parametrize("manifold", [Stiefel, Manifold], ids=["stiefel", "sphere"])
def test_tangent_rules_are_the_raw_steps_lr_undamped(optimizer, manifold):
    """The tangent step keeps the raw step's lr (its unit norm is the LMO step's, stated `TANGENT_STEP`), has no
    damping (eps None, noise powers (0, None)), normalises after the filter (fixed memory) and takes no weight decay."""
    graph = mlp(2)
    tangent, raw = _assignment(optimizer, manifold(step="tangent")), _assignment(optimizer, manifold(step="raw"))
    tangent_rules = parameterize(derive_for(graph, tangent), tangent)
    raw_rules = parameterize(derive_for(graph, raw), raw)
    geometry = param_geometry(graph)
    for name in ("W_in", "W_h1", "W_out"):
        assert tangent_rules[name].lr == raw_rules[name].lr
        assert tangent_rules[name].eps is None and tangent_rules[name].weight_decay is None
        param, g = graph.params[name], geometry[name]
        assert tangent.noise_powers(param, g) == (0, None)
        assert tangent.below_damping_degree(param, g) is None
        assert tangent.damping_homogeneity_for(param, g) is None
        assert tangent.normalises_after_filter(param, g)
        assert tangent.memory_class_for(param, g) is MemoryClass.FIXED
        assert TANGENT_STEP in tangent.assumptions_for(param, g, 1)
        assert TANGENT_STEP not in raw.assumptions_for(param, g, 1)


def test_a_tangent_step_refuses_a_direction_that_is_no_lmo():
    with pytest.raises(DerivationError, match="no norm's LMO"):
        derive_for(mlp(2), _assignment(ADAM, Stiefel(step="tangent")))


# ----- derive and execute ----------------------------------------------------------------------------------------

def test_derived_tangent_muon_executes_on_stiefel_and_descends_at_first_order():
    """derive_for -> parameterize -> GraphModel -> param_groups -> EngineOptimizer with Muon's tangent step on every
    matrix: the derived exponents are Muon's (lr n^(1/2), 1, n^(-1/2) for W_in, W_h1, W_out; no eps), the groups run
    the tangent step on the Stiefel manifold, every matrix stays on it, the loss falls at every step, and one small
    step changes the loss by -sum_p lr_p <G_p, A_p> to first order, where <G_p, A_p> is at least the projected LMO
    step's value per unit norm and at most the dual norm of G_p's tangent part."""
    from tensor_engine.tangent import normal
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.validate import _draw_inputs

    graph = mlp(2, biases=False)
    assignment = _assignment(MUON, Stiefel(step="tangent"))
    derivation = derive_for(graph, assignment)
    rules = parameterize(derivation, assignment)
    n = Mono.of(width=1)
    assert {name: (rules[name].lr, rules[name].eps) for name in ("W_in", "W_h1", "W_out")} == {
        "W_in": (n / 2, None), "W_h1": (Mono(), None), "W_out": (-n / 2, None)}

    def build():
        torch.manual_seed(0)
        model = GraphModel(graph, derivation, rules, Shape({d: 8 for d in graph.dims}, {"width": 2.0}, {})).double()
        groups = param_groups(model, 0.02, 1e-8, optimizer=assignment)
        assert {(g["step"], g["constraint"]) for g in groups} == {("tangent", "stiefel")}
        return model, EngineOptimizer(groups)

    torch.manual_seed(1)
    model, optimizer = build()
    inputs = _draw_inputs(model, 4, 3)
    target = torch.randn_like(model(None, inputs=inputs)[0][0])

    def loss():
        (y,), _ = model(None, inputs=inputs)
        return (y - target).pow(2).mean()
    values = []
    for _ in range(20):
        optimizer.zero_grad()
        value = loss()
        value.backward()
        optimizer.step()
        values.append(value.item())
        for group in optimizer.param_groups:
            (p,) = group["params"]
            singular = torch.linalg.svdvals(p.detach())
            s = optimizer.state[p]["radius"] / math.sqrt(min(p.shape))
            torch.testing.assert_close(singular, s.expand_as(singular), rtol=1e-10, atol=0)
    assert all(later < earlier for earlier, later in zip(values, values[1:]))

    errors = []
    for eta in (1e-3, 1e-4):
        model, optimizer = build()
        optimizer.zero_grad()
        start = loss()
        start.backward()
        predicted = 0.0
        for group in optimizer.param_groups:
            group["lr"] *= eta
            (p,) = group["params"]
            ball, w, g = group["transform"].unit_ball(), p.detach(), p.grad
            a = steepest(g, w, ball, "stiefel", "matrix", "in", 1e-3, 5000)    # Nesterov's first step is (1 + mu) G
            projected = ball.lmo(g)
            projected = projected - normal(w, "stiefel", "matrix", "in")(projected)
            tangent_g = g - normal(w, "stiefel", "matrix", "in")(g)
            value = (g * a).sum().item()
            assert (g * projected).sum().item() / ball.norm(projected) <= value
            assert value <= (tangent_g * ball.lmo(tangent_g)).sum().item()
            predicted -= group["lr"] * value
        optimizer.step()
        with torch.no_grad():
            errors.append(abs((loss() - start).item() / predicted - 1))
    assert errors[0] < 1e-3 and errors[1] < errors[0] / 5          # first order: the error shrinks with the step
