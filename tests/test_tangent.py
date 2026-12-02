"""The tangent step (`calculus.ManifoldStep.TANGENT`, `tangent.steepest`): steepest descent on a Stiefel manifold's or a
sphere's tangent space in a transform's norm. Its execution against independent solves, its rules in `Assignment`, and
a derive-and-execute check through `GraphModel`, `param_groups` and `EngineOptimizer`."""
import functools
import math

import numpy as np
import pytest
import torch
from scipy.linalg import null_space
from scipy.optimize import linprog, minimize

from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine import ADAM, DUAL, MUON, DerivationError, Manifold, Mono, Stiefel, derive_for, parameterize
from tensor_engine.assumptions import ATTAINED_STEP_MAGNITUDE
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.calculus import transform_named, Chain, LION, TANGENT_STEP, Assignment, MemoryClass, Orthogonal, executed_transforms
from tensor_engine.max_norm import plan, within_uses
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.param_geometry import is_matrix, is_vector, norm_value, param_geometry
from tensor_engine.tangent import normal, steepest
from tensor_engine.torch_bridge import param_groups as bridge_param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.unit_ball import UnitBall
from tensor_engine.update_norms import Clipped, SignOrthogonal

DOUBLE = dict(dtype=torch.float64)
pytestmark = pytest.mark.usefixtures("one_thread")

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


def _blocks(a, ball):
    """The ball's blocks of a: (their norms, the gradient of each norm squared) for the matrix (singular values) and
    the vectors; the ℓ∞ ball is solved as a linear program instead."""
    if ball.blocks == "matrix":
        u, s, vh = np.linalg.svd(a, full_matrices=False)
        return s, np.stack([2 * s[k] * np.outer(u[:, k], vh[k]) for k in range(len(s))])
    axis = 0 if ball.blocks == "columns" else 1
    norms = np.linalg.norm(a, axis=axis)
    masks = np.eye(len(norms))[:, None, :] if axis == 0 else np.eye(len(norms))[:, :, None]
    return norms, 2 * masks * a[None]


def _smoothed_dual(x, ball, delta):
    """sum over blocks of sqrt(|block|^2 + delta^2) (an upper bound on the dual norm, smooth) and its gradient in x."""
    if ball.blocks == "matrix":
        values, vectors = np.linalg.eigh(x.T @ x)
        root = np.sqrt(np.clip(values, 0, None) + delta ** 2)
        return root.sum(), x @ (vectors / root) @ vectors.T
    norms = np.sqrt(np.sum(x * x, axis=0 if ball.blocks == "columns" else 1, keepdims=True) + delta ** 2)
    return norms.sum(), x / norms


def _independent_upper(g, w, ball, constraint, per, side):
    """An upper bound on max <g, A> over tangent A in the ball, sharing nothing with ADMM: the LP optimum (entries);
    else r ||g - n||_* at the n of the normal space found by L-BFGS on the smoothed dual, the sum over blocks of
    sqrt(|block|^2 + delta^2), with delta -> 1e-9 |g| (any n gives an upper bound, by weak duality)."""
    basis, shape, r = _tangent_basis(w, constraint, per, side), w.shape, _radius(ball, w.shape)
    normal = null_space(basis.T)
    if ball.blocks == "entries":
        result = linprog(-g.ravel(), A_eq=normal.T, b_eq=np.zeros(normal.shape[1]), bounds=(-r, r), method="highs")
        return -result.fun
    nu = np.zeros(normal.shape[1])
    for delta in 10.0 ** -np.arange(1, 10) * np.linalg.norm(g):
        def smoothed(n):
            value, gradient = _smoothed_dual(g - (normal @ n).reshape(shape), ball, delta)
            return value, -(normal.T @ gradient.ravel())
        nu = minimize(smoothed, nu, jac=True, method="L-BFGS-B", options=dict(maxiter=10000, gtol=1e-14)).x
    return r * _blocks(g - (normal @ nu).reshape(shape), ball)[0].sum()


def _independent_lower(g, w, balls, constraint, per, side):
    """The value of a feasible point found without ADMM: the LP optimum (one entries ball); else SLSQP over a tangent
    basis with each block of every ball at most r, rescaled into the balls."""
    if len(balls) == 1 and balls[0].blocks == "entries":
        return _independent_upper(g, w, balls[0], constraint, per, side)
    basis, shape = _tangent_basis(w, constraint, per, side), w.shape

    def constraint_values(t):
        return np.concatenate([_radius(b, shape) ** 2 - _blocks((basis @ t).reshape(shape), b)[0] ** 2 for b in balls])

    def constraint_jacobian(t):
        return -np.concatenate([_blocks((basis @ t).reshape(shape), b)[1].reshape(-1, g.size) for b in balls]) @ basis
    blocks = {"type": "ineq", "fun": constraint_values, "jac": constraint_jacobian}
    objective = -(g.ravel() @ basis)
    result = minimize(lambda t: objective @ t, np.zeros(basis.shape[1]), jac=lambda t: objective, method="SLSQP",
                      constraints=[blocks], options=dict(ftol=1e-15, maxiter=1000))
    a = (basis @ result.x).reshape(shape)
    return np.sum(g * a) / max(1.0, *(_blocks(a, b)[0].max() / _radius(b, shape) for b in balls))


def _gap(ball):
    return 1e-4 if ball.blocks == "entries" else 1e-7      # the ℓ∞ ball's linear program converges sublinearly


def _check_step(g, w, ball, constraint, per, side):
    """The executed step is tangent to 1e-10 relative and of unit norm; its value is at most an independent upper
    bound (it is feasible) and at least (1 - 10 gap) times it (the bound is tight on these cases). Returns it."""
    gap = _gap(ball)
    step = steepest(g, w, ball, constraint, per, side, gap, 100000, {})
    a, w_np, g_np = step.numpy(), w.numpy(), g.numpy()
    violation = np.abs(_constraints(a, w_np, constraint, per, side)).max()
    assert violation <= 1e-10 * np.abs(a).max() * np.abs(w_np).max()
    assert ball.norm(step) == pytest.approx(1, abs=1e-12)
    upper, value = _independent_upper(g_np, w_np, ball, constraint, per, side), float(np.sum(g_np * a))
    assert (1 - 10 * gap) * upper <= value <= upper * (1 + 1e-12)
    return value


@pytest.mark.parametrize("ball", BALLS, ids=lambda b: b.blocks)
@pytest.mark.parametrize("constraint, per, side, shape", CONSTRAINTS,
                         ids=lambda v: v if isinstance(v, str) else str(v))
def test_tangent_step_matches_an_independent_solve(constraint, per, side, shape, ball):
    """`_check_step`, and the value is within the certified gap of an independent feasible point's (SLSQP)."""
    for seed in range(3):
        w, g = _point(constraint, shape, seed)
        value = _check_step(g, w, ball, constraint, per, side)
        assert value >= _independent_lower(g.numpy(), w.numpy(), [ball], constraint, per, side) * (1 - _gap(ball))


@pytest.mark.parametrize("ball", BALLS, ids=lambda b: b.blocks)
def test_a_rectangular_stiefel_step_is_solved(ball):
    """A rectangular 20 x 15 Stiefel matrix, whose dual's singular values spread widely: `_check_step`."""
    w, g = _point("stiefel", (20, 15), 0)
    _check_step(g, w, ball, "stiefel", "matrix", "in")


def test_a_gradient_without_tangent_part_takes_no_step():
    """A zero gradient: its tangent part is exactly zero, so the zero step is optimal and its recorded gap is 0."""
    w, _ = _point("stiefel", (5, 3), 0)
    state = {}
    assert not steepest(torch.zeros(5, 3, **DOUBLE), w, BALLS[0], "stiefel", "matrix", "in", 1e-3, 10, state).any()
    assert state == {"tangent_share": 0.0, "tangent_rounding": state["tangent_rounding"], "tangent_gap": 0.0,
                     "tangent_iterations": 0} and state["tangent_rounding"] > 0


def test_a_nearly_normal_gradient_steps_along_its_tangent_part():
    """g = W S + 1e-8 noise (float64), far above the projection's rounding bound (`Normal.rounding`, ~1e-13 here): the
    step is the one for g's tangent part alone (the primal pairs with P_T g, so the normal part's roundoff does not
    swamp it), and its share and the bound are recorded."""
    w, noise = _point("stiefel", (128, 64), 0)
    generator = torch.Generator().manual_seed(1)
    s = torch.randn(64, 64, generator=generator, **DOUBLE)
    g = w @ (s + s.T) + 1e-8 * noise
    state = {}
    step = steepest(g, w, BALLS[0], "stiefel", "matrix", "in", 1e-3, 5000, state)
    project = normal(w, "stiefel", "matrix", "in")
    tangent_part = g - project(g)
    alone = steepest(tangent_part, w, BALLS[0], "stiefel", "matrix", "in", 1e-3, 5000, {})
    assert state["tangent_gap"] <= 1e-3 and 1e-10 < state["tangent_share"] < 1e-7      # the noise's 1e-8
    assert state["tangent_rounding"] == project.rounding and 100 * state["tangent_rounding"] < state["tangent_share"]
    torch.testing.assert_close(step, alone, rtol=0, atol=1e-6)
    assert BALLS[0].norm(step) == pytest.approx(1, abs=1e-12)


def _normal_gradients():
    """(constraint, per, side, W, a gradient in its normal space made in floating point, so with a rounding-noise
    tangent part): W S on Stiefel (wide and tall random W, a badly conditioned one, float32 W), a multiple of W on the
    spheres."""
    generator = torch.Generator().manual_seed(7)
    symmetric = lambda n: (lambda s: s + s.T)(torch.randn(n, n, generator=generator, **DOUBLE))
    ill = torch.randn(40, 6, generator=generator, **DOUBLE) * torch.logspace(0, -3, 6, **DOUBLE)
    wide, tall, w32 = (torch.randn(*shape, generator=generator, **DOUBLE) for shape in ((2, 5), (30, 8), (12, 4)))
    w32 = w32.float().double()
    return [("stiefel", "matrix", "in", wide, symmetric(2) @ wide),
            ("stiefel", "matrix", "in", tall, tall @ symmetric(8)),
            ("stiefel", "matrix", "in", ill, ill @ symmetric(6)), ("stiefel", "matrix", "in", w32, w32 @ symmetric(4)),
            (None, "matrix", "in", tall, 3.0 * tall), (None, "row", "in", tall, torch.randn(30, 1, **DOUBLE) * tall),
            (None, "row", "out", tall, torch.randn(1, 8, **DOUBLE) * tall)]


@pytest.mark.parametrize("case", range(7))
@pytest.mark.parametrize("ball", BALLS, ids=lambda b: b.blocks)
def test_a_gradient_in_the_normal_space_takes_a_zero_step_with_its_share_recorded(case, ball):
    """A gradient in the normal space, made in floating point (`_normal_gradients`: W S at random W, the case whose
    rounding-noise tangent part ADMM used to chase until it raised, and multiples of W on the spheres): its tangent
    part is not determined by float64 (its share is at most the projection's rounding bound), so the step is exactly
    zero with no raise, no iteration, and the share and the bound recorded; the bound is above the share, as derived,
    with at most a tenth of it used here. The gap recorded is 1 (the zero step is gamma = 1 in `max_norm_step` (g))
    unless the executed tangent part is exactly zero, where the zero step is optimal (gap 0)."""
    constraint, per, side, w, g = _normal_gradients()[case]
    state = {}
    step = steepest(g, w, ball, constraint, per, side, 1e-3, 5000, state)
    rounded = (g - normal(w, constraint, per, side)(g)).any()
    assert not step.any() and state["tangent_iterations"] == 0 and state["tangent_gap"] == (1.0 if rounded else 0.0)
    assert 0 <= state["tangent_share"] <= state["tangent_rounding"]
    assert state["tangent_share"] <= 0.1 * state["tangent_rounding"] or state["tangent_share"] == 0.0


def test_a_float32_gradient_keeps_its_own_rounding_as_its_tangent_part():
    """g = 5 W in float32: g's own rounding (6e-8 relative) is a tangent part the data determines, far above the
    float64 projection's bound (1e-13), so it still takes a unit tangent step; the bound covers the projection's
    arithmetic only, not g's representation."""
    w, _ = _point("stiefel", (128, 64), 0)
    w32 = w.float()
    state = {}
    step = steepest(5 * w32, w32, BALLS[0], "stiefel", "matrix", "in", 1e-3, 5000, state)
    assert 1e-9 < state["tangent_share"] < 1e-6 and 1e3 * state["tangent_rounding"] < state["tangent_share"]
    assert state["tangent_gap"] <= 1e-3 and BALLS[0].norm(step) == pytest.approx(1, abs=1e-12)
    assert (w32.double().T @ step + step.T @ w32.double()).abs().max() < 1e-12


def test_a_warm_start_reaches_the_same_step():
    """A step keeps its final multiplier in the state (``tangent_u``); the next starts from it, so it is reached from
    any multiplier: a repeat from the kept one and from a far-off one give the same step to the gap."""
    w, g = _point("stiefel", (12, 5), 2)
    state = {}
    first = steepest(g, w, BALLS[0], "stiefel", "matrix", "in", 1e-6, 5000, state)
    assert state["tangent_u"].shape == g.shape
    again = steepest(g, w, BALLS[0], "stiefel", "matrix", "in", 1e-6, 5000, state)
    far = {"tangent_u": 10 * torch.randn(12, 5, generator=torch.Generator().manual_seed(3), **DOUBLE)}
    moved = steepest(g, w, BALLS[0], "stiefel", "matrix", "in", 1e-6, 5000, far)
    value = (g * first).sum().item()
    for step, kept in ((again, state), (moved, far)):
        assert kept["tangent_gap"] <= 1e-6 and (g * step).sum().item() == pytest.approx(value, rel=2e-6)


def test_an_unmet_gap_raises_and_records_the_gap_reached():
    w, g = _point("stiefel", (6, 3), 1)
    state = {}
    with pytest.raises(UnsupportedMeasurementError, match=r"relative gap .* above 1e-12 after 2 iterations"):
        steepest(g, w, UnitBall("entries"), "stiefel", "matrix", "in", 1e-12, 2, state)
    assert state["tangent_iterations"] == 2 and state["tangent_gap"] > 1e-12
    with pytest.raises(ValueError, match="at least 1"):
        steepest(g, w, UnitBall("entries"), "stiefel", "matrix", "in", 1e-3, 0, {})


def test_a_rank_deficient_stiefel_point_raises():
    w, g = _point("stiefel", (6, 3), 0)
    w[:, 2] = w[:, 1]
    with pytest.raises(UnsupportedMeasurementError, match="well conditioned .* rank deficient"):
        steepest(g, w, BALLS[0], "stiefel", "matrix", "in", 1e-3, 10, {})


def _conditioned(cond: float):
    """An 8 x 8 matrix with cond(W^T W) = cond."""
    generator = torch.Generator().manual_seed(0)
    q1, q2 = (torch.linalg.qr(torch.randn(8, 8, generator=generator, **DOUBLE))[0] for _ in range(2))
    return q1 @ torch.diag(torch.logspace(0, -math.log10(cond) / 2, 8, **DOUBLE)) @ q2


def test_a_stiefel_point_whose_rounding_bound_reaches_one_raises_not_steps_zero():
    """At cond(W^T W) = 2.9e14 the bound (m + k) eps cond is 1.03: a share of 0.73 is still 'undetermined', so every
    step would be silently zero. `normal` raises with the reason; at 1e13 (bound 0.035) the step is the unit step."""
    w = _conditioned(2.9e14)
    g = torch.randn(8, 8, generator=torch.Generator().manual_seed(1), **DOUBLE)
    with pytest.raises(UnsupportedMeasurementError, match=r"rounding bound .* = 1\.0\d* >= 1"):
        steepest(g, w, BALLS[0], "stiefel", "matrix", "in", 1e-3, 10, {})
    state = {}
    w = _conditioned(1e13)
    assert normal(w, "stiefel", "matrix", "in").rounding < 0.1
    step = steepest(g, w, BALLS[3], "stiefel", "matrix", "in", 1e-1, 5000, state)
    assert state["tangent_share"] > state["tangent_rounding"] and BALLS[3].norm(step) == pytest.approx(1, abs=1e-12)


def test_a_float32_point_raises_at_its_work_dtype_s_rounding_bound():
    """A float32 parameter's ADMM iterates run on a float32 projection, whose bound (m + k) eps32 cond reaches 1 at
    cond 1e6 where float64's is 4e-9: the raise names the work dtype."""
    w = _conditioned(1e6)
    g = torch.randn(8, 8, generator=torch.Generator().manual_seed(1), **DOUBLE)
    assert normal(w, "stiefel", "matrix", "in").rounding < 1e-8
    with pytest.raises(UnsupportedMeasurementError, match=r">= 1 in torch\.float32"):
        steepest(g.float(), w.float(), BALLS[0], "stiefel", "matrix", "in", 1e-3, 10, {})


# ----- execution in EngineOptimizer ----------------------------------------------------------------------------

def _group(p, direction, constraint, per="matrix", side="in", lr=0.05, **extra):
    return {"optimizer": Chain(transform_named(direction)), "betas": (0.9, 0.99), "params": [p], "lr": lr, "direction": direction, "sphere": True,
            "step": "tangent",
            "per": per,
            "side": side, "constraint": constraint, **extra}


@pytest.mark.parametrize("constraint, per, side, shape", CONSTRAINTS,
                         ids=lambda v: v if isinstance(v, str) else str(v))
@pytest.mark.parametrize("direction", ["muon", "lion"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["float64", "float32"])
def test_executed_steps_are_unit_tangent_steps_and_stay_on_the_manifold(constraint, per, side, shape, direction, dtype):
    """Every executed step is a unit-norm tangent vector at the iterate (recorded before the retraction), its gap and
    iterations are in the state, and the retraction keeps the matrix on its Stiefel manifold (every singular value at
    s) or its sphere(s): to 1e-10 in float64, to float32's roundoff (1e-5) in float32."""
    tol = 1e-10 if dtype == torch.float64 else 1e-5
    generator = torch.Generator().manual_seed(0)
    p = torch.nn.Parameter(torch.randn(*shape, generator=generator, dtype=dtype))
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
        before, p.grad = p.detach().clone(), torch.randn(*shape, generator=generator, dtype=dtype)
        optimizer.step()
        w, a = (x.double() for x in steps[-1])
        violation = np.abs(_constraints(a.numpy(), w.numpy(), constraint, per, side)).max()
        assert violation <= tol * a.abs().max().item() * w.abs().max().item()
        assert ball.norm(a) == pytest.approx(1, abs=tol)
        state = optimizer.state[p]
        assert state["tangent_gap"] <= 1e-3 and 1 <= state["tangent_iterations"] <= 5000
        if constraint == "stiefel":
            torch.testing.assert_close(torch.linalg.svdvals(p.detach()), s.expand(min(shape)), rtol=tol, atol=0)
        else:
            norms = p.detach().norm(dim=None if per == "matrix" else 1 if side == "in" else 0)
            torch.testing.assert_close(norms, radius, rtol=tol, atol=0)


@pytest.mark.parametrize("group, match, error", [
    (dict(direction="adam"), "LMO of no `UnitBall`", UnsupportedMeasurementError),
    (dict(sphere=False, constraint=None), "needs a manifold", ValueError),
    (dict(sphere=False, constraint="spectral_ball"), "spectral_ball needs sphere=False and step='raw'", ValueError),
    (dict(step="raw", tangent_gap=1e-2, eps=DEFAULT_EPS), r"\['tangent_gap'\] apply to step='tangent' only",
     ValueError),
])
def test_invalid_tangent_groups_raise(group, match, error):
    p = torch.nn.Parameter(torch.randn(4, 3, **DOUBLE))
    with pytest.raises(error, match=match):
        EngineOptimizer([{**_group(p, "muon", "stiefel"), **group}])


# ----- rules ---------------------------------------------------------------------------------------------------

STILL = DUAL.with_settings(momentum=0.0)      # a momentum-free step, derived for as run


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
        assert tangent.records_for(param, g)[1] is None
        assert tangent.normalises_after_filter(param, g)
        assert tangent.memory_class_for(param, g) is MemoryClass.FIXED
        assert TANGENT_STEP in tangent.assumptions_for(param, g)
        assert ATTAINED_STEP_MAGNITUDE not in tangent.assumptions_for(param, g)     # undamped: nothing to attain
        assert TANGENT_STEP not in raw.assumptions_for(param, g)


def test_a_tangent_step_refuses_a_direction_that_is_no_lmo():
    with pytest.raises(DerivationError, match="LMO of no `UnitBall`"):
        derive_for(mlp(2), _assignment(ADAM, Stiefel(step="tangent")))


def test_the_executed_transforms_with_a_unit_ball():
    """Lion, Muon and MARS over them; every other executed transform declares none (`Transform.unit_ball` overrides
    say why). A clip that cannot bind on a radius-1 ball (d >= 1) keeps its inner's; one that can, none."""
    assert {t.name: t.unit_ball() for t in executed_transforms() if t.unit_ball() is not None} == {
        "lion": UnitBall("entries"), "muon": UnitBall("matrix"), "mars_lion": UnitBall("entries"),
        "mars_muon": UnitBall("matrix")}
    assert Clipped(Orthogonal(), 1.0).unit_ball() == UnitBall("matrix")
    assert Clipped(Orthogonal(), 0.5).unit_ball() is None
    assert SignOrthogonal().unit_ball() == UnitBall("matrix")


@pytest.mark.parametrize("transform", [t for t in executed_transforms() if t.unit_ball() is not None]
                         + [Clipped(Orthogonal(), 1.0), SignOrthogonal()], ids=lambda t: t.name)
def test_an_executed_step_is_the_lmo_of_its_filtered_gradient(transform):
    """Over steps (so momentum and MARS's correction carry state), the executed direction's LMO is the LMO of the
    filtered gradient the tangent step maximises against (Newton-Schulz keeps the singular vectors, the sign its
    entries' signs, a clip that does not bind the step): `filtered` is the input of the transform's own LMO."""
    generator = torch.Generator().manual_seed(0)
    ball, executed, filtered = transform.unit_ball(), {}, {}
    for t in range(1, 4):
        g = torch.randn(6, 4, generator=generator, **DOUBLE)
        step = transform.execute(g, executed, t, (0.9, 0.99), 1e-12)
        torch.testing.assert_close(ball.lmo(step), ball.lmo(transform.filtered(g, filtered, (0.9, 0.99))))


# ----- a tied parameter: the max of its uses' norms -------------------------------------------------------------

TIED_CASES = [(2, 5, True), (4, 64, False), (16, 64, False)]       # (d, vocab, whether the step is rescaled)


@functools.cache
def _tied_rules(manifold):
    graph = deep_transformer(tied=True)
    assignment = _assignment(STILL, manifold(step="tangent"))
    return graph, assignment, parameterize(derive_for(graph, assignment), assignment)


def _tied_step(manifold, rows, cols, seed, **extra):
    """The shipped path (`param_groups` of the tied embedding of deep_transformer(tied=True) as a (rows, cols) table,
    `EngineOptimizer`) takes one tangent step of a Gaussian gradient. Returns (group, w, g, the executed step per unit
    lr, before the retraction)."""
    graph, assignment, rules = _tied_rules(manifold)
    generator = torch.Generator().manual_seed(seed)
    table = torch.nn.Parameter(torch.randn(rows, cols, generator=generator, **DOUBLE))
    (group,) = bridge_param_groups({"embed": table}, rules, {"width": 1.0, "depth": 1.0}, 1.0, 1e-12,
                                   optimizer=assignment, graph=graph, base_betas=(0.9, 0.99))
    optimizer = EngineOptimizer([{**group, **extra}])
    w, steps, retract = table.detach().clone(), [], optimizer._retract
    table.grad = torch.randn(rows, cols, generator=generator, **DOUBLE)

    def recording(m, group, state):
        steps.append((w - m) / group["lr"])
        retract(m, group, state)
    optimizer._retract = recording
    optimizer.step()
    return optimizer.param_groups[0], w, table.grad, steps[0]


@pytest.mark.parametrize("manifold", [Stiefel, Manifold], ids=["stiefel", "sphere"])
@pytest.mark.parametrize("rows, cols, rescaled", TIED_CASES)
def test_a_tied_matrix_takes_a_tangent_step_in_every_use_s_ball(manifold, rows, cols, rescaled):
    """The tied embedding of deep_transformer(tied=True) under DUAL's tangent step: the step is the governing use's
    (the head's) tangent step divided by s = max(1, the uses' norms of it), computed from `param_geometry.norm_value`;
    it is tangent to 1e-10 and in every use's ball, and s > 1 at d = 2, vocab 5 (the lookup's ball binds) and = 1 at
    the others."""
    group, w, g, a = _tied_step(manifold, rows, cols, 0)
    uses = param_geometry(deep_transformer(tied=True))["embed"].norm.uses
    transform = group["transform"]
    raw = steepest(g, w, transform.unit_ball(), group["constraint"], group["per"], group["side"],
                   group["tangent_gap"], group["tangent_iterations"], {})
    s = max(1.0, *(norm_value(use, 0, raw) for use in uses))
    assert (s > 1 + 1e-6) == rescaled
    torch.testing.assert_close(a, raw / s)
    violation = np.abs(_constraints(a.numpy(), w.numpy(), group["constraint"], group["per"], group["side"])).max()
    assert violation <= 1e-10 * a.abs().max().item() * w.abs().max().item()
    assert max(norm_value(use, 0, a) for use in uses) <= 1 + 1e-10


def _independent_upper_in_all(g, w, balls, constraint, per, side):
    """An upper bound on max <g, A> over tangent A in every ball, sharing nothing with ADMM or SLSQP (weak duality):
    for any normal N and split g - N = sum_i X_i, <g, A> = <g - N, A> <= sum_i r_i ||X_i||_*; the sum is minimised by
    L-BFGS on its smoothing (as `_independent_upper`, delta -> 1e-9 |g|) and evaluated unsmoothed."""
    shape, normal = w.shape, null_space(_tangent_basis(w, constraint, per, side).T)
    radii, size = [_radius(b, shape) for b in balls], g.size

    def parts(x):
        n, rest = normal @ x[:normal.shape[1]], x[normal.shape[1]:].reshape(len(balls) - 1, *shape)
        return n, [*rest, g - n.reshape(shape) - rest.sum(0)]

    def smoothed(x, delta):
        n, ys = parts(x)
        values, gradients = zip(*(_smoothed_dual(y, b, delta) for y, b in zip(ys, balls)))
        last = radii[-1] * gradients[-1]
        gx = [radii[i] * gradients[i] - last for i in range(len(balls) - 1)]
        jacobian = np.concatenate([-(normal.T @ last.ravel()), *map(np.ravel, gx)])
        return sum(r * v for r, v in zip(radii, values)), jacobian
    x = np.zeros(normal.shape[1] + (len(balls) - 1) * size)
    for delta in 10.0 ** -np.arange(1, 10) * np.linalg.norm(g):
        x = minimize(smoothed, x, args=(delta,), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=10000, gtol=1e-14)).x
    return sum(r * _blocks(y, b)[0].sum() for r, y, b in zip(radii, parts(x)[1], balls))


@pytest.mark.parametrize("manifold", [Stiefel, Manifold], ids=["stiefel", "sphere"])
@pytest.mark.parametrize("rows, cols, seed", [(2, 5, 0), (2, 5, 1), (2, 8, 0), (3, 20, 1)])
def test_a_tied_tangent_step_is_within_max_one_c_of_the_optimum_over_every_ball(manifold, rows, cols, seed):
    """Tied views with C = sqrt(vocab) / d > 1 (the head governs; the step is rescaled): the executed step's descent is
    at least OPT_T / max(1, C) (1 - gap), OPT_T the optimum over tangent A in the lookup's and the head's balls,
    bracketed by SLSQP over a tangent basis (a feasible value, below OPT_T) and a weak-duality bound (above it), both
    sharing nothing with ADMM; and at most the upper bound."""
    group, w, g, a = _tied_step(manifold, rows, cols, seed, tangent_gap=1e-6)
    norm = param_geometry(deep_transformer(tied=True))["embed"].norm
    ((_, _, lead, span),) = plan(norm.uses, rows, cols)
    c = math.exp(span)
    assert lead.kind == "spectral" and c == pytest.approx(math.sqrt(cols) / rows) and c > 1
    assert max(norm_value(use, 0, a) for use in norm.uses) <= 1 + 1e-10
    assert norm_value(norm.uses[0], 0, a) == pytest.approx(1)       # the lookup's ball binds: s > 1
    # the uses' balls written out here (the lookup's columns of norm <= sqrt(d), the head's operator norm <=
    # sqrt(vocab / d)), not read from `unit_ball`, which the test checks
    balls = [UnitBall("columns", (0.5, 0.0)), UnitBall("matrix", (-0.5, 0.5))]
    args = group["constraint"], group["per"], group["side"]
    lower = _independent_lower(g.numpy(), w.numpy(), balls, *args)
    upper = _independent_upper_in_all(g.numpy(), w.numpy(), balls, *args)
    descent = (g * a).sum().item()
    assert upper * (1 - 1e-4) <= lower <= upper * (1 + 1e-6)         # the bracket is tight: OPT_T is pinned
    assert descent >= lower / max(1.0, c) * (1 - 1e-6)
    assert descent <= upper * (1 + 1e-6)


def _wide_stiefel_point():
    """An exactly representable point of the wide Stiefel manifold: two rows of the identity."""
    return torch.eye(2, 5, **DOUBLE)


@pytest.mark.parametrize("manifold, point, gradient", [
    (Stiefel, _wide_stiefel_point, lambda w: torch.zeros_like(w)),
    (Stiefel, _wide_stiefel_point, lambda w: torch.tensor([[1.0, 2.0], [2.0, 3.0]], **DOUBLE) @ w),
    (Manifold, lambda: torch.randn(2, 5, generator=torch.Generator().manual_seed(0), **DOUBLE), torch.zeros_like),
    (Manifold, lambda: torch.randn(2, 5, generator=torch.Generator().manual_seed(0), **DOUBLE), lambda w: 2.0 * w)],
    ids=["stiefel-zero", "stiefel-normal", "sphere-zero", "sphere-normal"])
def test_a_tied_matrix_whose_gradient_has_no_tangent_part_takes_a_zero_step(manifold, point, gradient):
    """The tied embedding on a Stiefel manifold or a sphere, its gradient exactly zero or in the normal space (S W, S
    symmetric; 2 W): the tangent step before the retraction is exactly zero, no ADMM iteration runs, and the matrix
    stays on its manifold."""
    graph, assignment, rules = _tied_rules(manifold)
    table = torch.nn.Parameter(point())
    (group,) = bridge_param_groups({"embed": table}, rules, {"width": 1.0, "depth": 1.0}, 1.0, 1e-12,
                                   optimizer=assignment, graph=graph, base_betas=(0.9, 0.99))
    optimizer = EngineOptimizer([group])
    w, steps, retract = table.detach().clone(), [], optimizer._retract
    table.grad = gradient(w)

    def recording(m, group, state):
        steps.append((w - m) / group["lr"])
        retract(m, group, state)
    optimizer._retract = recording
    optimizer.step()
    (step,) = steps
    assert torch.equal(step, torch.zeros_like(w))
    state = optimizer.state[table]
    assert (state["tangent_iterations"], state["tangent_share"]) == (0, 0.0)
    torch.testing.assert_close(table.detach(), w, rtol=0, atol=1e-14)
    assert torch.isfinite(table).all()


def test_a_tied_matrix_derives_and_executes_a_tangent_step():
    """derive_for -> parameterize -> GraphModel -> param_groups -> EngineOptimizer on deep_transformer(tied=True) with
    DUAL's tangent step on every matrix: the tied matrix's rules are the raw step's (lr n, no eps, no decay, the
    tangent step's stated assumption), its group steps in its derived uses' balls (the governing use's, carrying all
    uses), and one executed step is tangent and in every use's ball."""
    from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
    graph = deep_transformer(tied=True)
    tangent, raw = _assignment(STILL, Stiefel(step="tangent")), _assignment(STILL, Stiefel(step="raw"))
    derivation = derive_for(graph, tangent)
    rules = parameterize(derivation, tangent)
    n = Mono.of(width=1)
    assert (rules["embed"].lr, rules["embed"].eps, rules["embed"].weight_decay) == (n, None, None)
    assert rules["embed"].lr == parameterize(derive_for(graph, raw), raw)["embed"].lr
    geometry = param_geometry(graph)["embed"]
    assert TANGENT_STEP in tangent.assumptions_for(graph.params["embed"], geometry)
    shape = Shape({"vocab": 64, "d_model": 4, "heads": 2, "head_dim": 2, "d_ff": 8}, {"width": 2.0, "depth": 1.0},
                  {"stream": 1})
    torch.manual_seed(3)
    model = GraphModel(graph, derivation, rules, shape).double()
    (group,) = [x for x in param_groups(model, 0.02, 1e-8, optimizer=tangent, base_betas=(0.9, 0.99))
                if x["name"].startswith("embed")]
    (p,) = group["params"]
    assert (group["step"], group["constraint"], group["lr"]) == ("tangent", "stiefel", 0.02 * 2.0)
    optimizer = EngineOptimizer([group])
    ball = optimizer.param_groups[0]["transform"].unit_ball()
    assert ball.blocks == "matrix" and ball.uses == geometry.norm.uses
    tokens, targets = torch.randint(0, 64, (2, 6)), torch.randint(0, 64, (2, 6))
    loss_fn(model(tokens)[0], targets).backward()
    w, steps, retract = p.detach().clone(), [], optimizer._retract

    def recording(m, group, state):
        steps.append((w - m) / group["lr"])
        retract(m, group, state)
    optimizer._retract = recording
    optimizer.step()
    (a,) = steps
    violation = np.abs(_constraints(a.numpy(), w.numpy(), "stiefel", "matrix", group["side"])).max()
    assert violation <= 1e-10 * a.abs().max().item() * w.abs().max().item()
    assert max(norm_value(use, 0, a) for use in geometry.norm.uses) <= 1 + 1e-10


def test_a_tangent_step_refuses_what_no_one_ball_holds():
    """Refused with the case's own reason: `Dual.solve` (its solve is the plain max-norm step's), disjoint slices
    (one governing use each), a single use reading only a slice (the ball is on the whole view); and a ball with
    several groups' uses refuses to rescale."""
    from fractions import Fraction

    from tensor_engine.dual import Dual
    from tests.test_dual_max_norm import THIRDS, _packed
    tied = param_geometry(deep_transformer(tied=True))["embed"]
    with pytest.raises(DerivationError, match="tangent step over the intersection.*not implemented"):
        Dual(solve=True).resolved(tied).unit_ball()
    thirds = Dual().resolved(param_geometry(_packed(THIRDS))["bias"])
    with pytest.raises(DerivationError, match="3 disjoint groups"):
        thirds.unit_ball()
    half = Dual().resolved(param_geometry(_packed([(Fraction(0), Fraction(1, 2))]))["bias"])
    with pytest.raises(DerivationError, match=r"reads only part \(Fraction\(0, 1\), Fraction\(1, 2\)\)"):
        half.unit_ball()
    with pytest.raises(UnsupportedMeasurementError, match="not 3 groups"):
        within_uses(thirds.uses, torch.ones(1, 6))


# ----- derive and execute ----------------------------------------------------------------------------------------

def test_derived_tangent_muon_executes_on_stiefel_and_descends_at_first_order():
    """derive_for -> parameterize -> GraphModel -> param_groups -> EngineOptimizer with Muon's tangent step on every
    matrix: the derived exponents are Muon's (lr n^(1/2), 1, n^(-1/2) for W_in, W_h1, W_out; no eps), the groups run
    the tangent step on the Stiefel manifold, every matrix stays on it, the loss falls at every step, and one small
    step changes the loss by -sum_p lr_p <G_p, A_p> to first order, where <G_p, A_p> is at least the projected LMO
    step's value per unit norm and at most the dual norm of G_p's tangent part."""
    from tensor_engine.tangent import normal
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.validate import draw_inputs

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
        groups = param_groups(model, 0.02, 1e-8, optimizer=assignment, base_betas=(0.9, 0.99))
        assert {(g["step"], g["constraint"]) for g in groups} == {("tangent", "stiefel")}
        return model, EngineOptimizer(groups)

    torch.manual_seed(1)
    model, optimizer = build()
    inputs = draw_inputs(model, 4, 3)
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
            a = steepest(g, w, ball, "stiefel", "matrix", "in", 1e-3, 5000, {})    # Nesterov's first is (1 + mu) G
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


def test_the_certificate_s_dual_value_bounds_every_feasible_value_for_a_rank_deficient_x():
    """x with singular values 1, 1e-14, 1e-15 (below `RANK_TOLERANCE` of the top): the LMO drops them, so <x, lmo(x)>
    falls short of the nuclear norm, while `dual` (what `steepest` takes the certificate's dual value from) is at least
    <x, A> for the feasible polar factor A of x, which keeps them, to rounding."""
    ball = UnitBall("matrix", (0.5, -0.5))
    u, _ = torch.linalg.qr(torch.randn(4, 3, generator=torch.Generator().manual_seed(0), **DOUBLE))
    v, _ = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(1), **DOUBLE))
    x = (u * torch.tensor([1.0, 1e-14, 1e-15], **DOUBLE)) @ v.T
    feasible = ball.r(*x.shape) * u @ v.T
    assert ball.norm(feasible) == pytest.approx(1, abs=1e-12)
    assert (x * ball.lmo(x)).sum() < ball.dual(x) - 1e-15
    assert ball.dual(x) >= (x * feasible).sum() * (1 - 1e-15)


def test_steepest_takes_the_certificate_s_dual_value_from_the_dual_norm():
    """A ball whose dual norm is doubled (the LMO untouched) leaves a certified gap of at least 1/2 at the cap: the
    certificate's dual value is `UnitBall.dual`, not <x, lmo(x)>."""
    class Doubled(UnitBall):
        def dual(self, x):
            return 2 * super().dual(x)

    w, g = _point(None, (4, 3), 0)
    state = {}
    with pytest.raises(UnsupportedMeasurementError, match="relative gap"):
        steepest(g, w, Doubled("matrix", (0.5, -0.5)), None, "matrix", "in", 1e-7, 50, state)
    assert state["tangent_gap"] >= 0.5 - 1e-6
