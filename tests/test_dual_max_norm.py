"""DUAL on a parameter with several uses (`max_norm`): a tied lookup and head, a packed bias with sliced uses."""
import dataclasses
import functools
import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.bounds import UPPER
from tensor_engine.calculus import Chain
from tensor_engine.dual import DUAL, Dual
from tensor_engine.errors import DerivationError, UnsupportedMeasurementError
from tensor_engine.frontend import trace
from tensor_engine.graph import Graph
from tensor_engine.max_norm import bound, certified, plan, rescaled
from tensor_engine.model_zoo import models as M
from tensor_engine.param_geometry import norm_value, param_geometry, part
from tensor_engine.torch_bridge import param_groups as bridge_param_groups
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.unit_ball import UnitBall, operator_norm
from tensor_engine import validate
from tensor_engine.validate import (Check, Deviation, conformance, expect, expected_quantities, measured, off,
                                     powered_seeds, stale)

STILL = DUAL.with_settings(momentum=0.0)      # a momentum-free step, derived for as run
n = Mono.of(width=1)
ONE = Mono()


def _packed(parts) -> Graph:
    """d -> one linear map per part, each plus its slice ``(lo, hi)`` of one packed bias, summed -> a readout."""
    g = Graph()
    d, packed = g.dim("d", width=1), g.dim("packed", width=1)
    x = g.input("x", d, encoding="dense")
    total = None
    for i, span in enumerate(parts):
        y = g.bias(g.linear(x, d, f"W{i}"), f"b{i}", param_name="bias", param_dims=(packed,), param_slice=span)
        total = y if total is None else g.add(total, y, f"sum{i}")
    g.loss(g.linear(total, g.dim("out"), "W_out"))
    return g


THIRDS = [(Fraction(i, 3), Fraction(i + 1, 3)) for i in range(3)]
OVERLAP = [(Fraction(0), Fraction(1, 3)), (Fraction(1, 3), Fraction(2, 3)), (Fraction(0), Fraction(1))]

# (graph, parameter) -> (governing kind, its block fans, derived lr, eps): the max-norm step's rules
DERIVED = {
    "deep_transformer": (lambda: M.deep_transformer(tied=True), "embed", ("spectral", n, ONE, n, n / -2)),
    "lookup_mlp": (lambda: M.lookup_mlp(tied=True), "embed", ("spectral", n, n, n / 2, n)),
    "tied_roundtrip": (M.tied_roundtrip, "W", ("spectral", n, ONE, ONE, n / 2)),
    "thirds": (lambda: _packed(THIRDS), "bias", ("columns", ONE, n, ONE, n / -2)),
    "overlap": (lambda: _packed(OVERLAP), "bias", ("columns", ONE, n, ONE, n / -2)),
}


@pytest.mark.parametrize("case", sorted(DERIVED))
def test_a_parameter_with_several_uses_derives_from_its_governing_use(case):
    """The norm is the max of its uses' norms (one per distinct read), each use named in its reason; its rules are
    those of the use whose norm the max is along the scaling axes (a tied head bounds its lookup by sqrt(vocab) / d; a
    whole bias bounds its slices; disjoint slices each bound themselves), and every tensor a use writes changes by its
    natural scale per step (no use is lazy)."""
    build, name, (kind, fan_in, fan_out, lr, eps) = DERIVED[case]
    graph = build()
    norm = param_geometry(graph)[name].norm
    uses = [op for op in graph.ops if op.param is not None and op.param.name == name]
    assert (norm.kind, norm.fan_in, norm.fan_out) == (kind, fan_in, fan_out) and len(norm.uses) > 1
    assert norm.reason.startswith(f"{kind}: the max of its uses' norms") and all(op.output.name in norm.reason
                                                                               for op in uses)
    d = derive_for(graph, DUAL)
    rule = parameterize(d, DUAL)[name]
    assert (rule.lr, rule.eps) == (lr, eps)
    assert d.lazy() == {} and all(d.forward[op.output.name].min(ONE).le(d.delta[op.output.name]) for op in uses)


def test_tied_transformer_exponents():
    """deep_transformer(tied=True) under DUAL: the head's derived multiplier n^-1 is not in its use norm, so the tied
    matrix's lr is n (both uses move Θ(1) per step), not the n^0 every untied parameter gets."""
    d = derive_for(M.deep_transformer(tied=True), DUAL)
    rules = parameterize(d, DUAL)
    assert d.factors["unembed"] == n * -1 and d.factors["res_attn"] == Mono.of(depth=-1)
    assert (rules["embed"].lr, rules["embed"].init_std) == (n, ONE)
    assert {name: rule.lr for name, rule in rules.items() if name != "embed"} == {name: ONE for name in rules
                                                                                 if name != "embed"}


def test_no_governing_use_is_refused():
    """Two overlapping slices of a packed bias, each holding a part the other does not: neither norm bounds the other's
    along the scaling axes, so DUAL refuses rather than guess the step's scale."""
    graph = _packed([(Fraction(0), Fraction(2, 3)), (Fraction(1, 3), Fraction(1))])
    norm = param_geometry(graph)["bias"].norm
    assert norm.kind is None and "no use's norm bounds the others'" in norm.reason
    with pytest.raises(DerivationError, match="no use's norm bounds the others'"):
        derive_for(graph, DUAL)


ATOMS = {"op": UnitBall("matrix", (0.5, -0.2)), "column": UnitBall("columns", (0.2, 0.1)),
         "row": UnitBall("rows", (-0.3, -0.1)), "entry": UnitBall("entries")}


def _atom_norm(a, x):
    """``x`` in ball ``a``'s norm, in numpy: its raw block norm over the radius on x's shape."""
    scale = math.exp(a.scale(math.log(x.shape[0]), math.log(x.shape[1])))
    if a.blocks == "matrix":
        return scale * np.linalg.norm(x, 2)
    if a.axis is not None:
        return scale * np.linalg.norm(x, axis=a.axis).max()
    return np.abs(x).max()


@pytest.mark.parametrize("j, k", list(itertools.product(ATOMS, repeat=2)))
def test_bound_is_the_attained_sup_of_the_ratio(j, k):
    """`bound` (claim `max_norm_step`) is the sup of n_j / n_k on a 3 x 5 matrix: one of a single entry, a single full
    line along j's axis, or the all-ones matrix attains it, and no random matrix exceeds it."""
    a, b = ATOMS[j], ATOMS[k]
    view = (math.log(3), math.log(5))
    limit = math.exp(bound(a, b, view, view))
    line = np.zeros((3, 5))
    line[(slice(None), 0) if a.axis == 0 else (0, slice(None))] = 1.0
    single = np.zeros((3, 5))
    single[0, 0] = 1.0
    extremal = [single, line, np.ones((3, 5))]
    assert max(_atom_norm(a, x) / _atom_norm(b, x) for x in extremal) == pytest.approx(limit, rel=1e-12)
    rng = np.random.default_rng(0)
    for x in rng.standard_normal((500, 3, 5)) * rng.exponential(size=(500, 3, 5)):
        assert _atom_norm(a, x) / _atom_norm(b, x) <= limit * (1 + 1e-12)


@pytest.mark.parametrize("shape", [(3, 40), (40, 3), (5, 5), (1, 7)])
@pytest.mark.parametrize("dtype, magnitude", [(torch.float32, 1.0), (torch.float64, 1.0), (torch.float64, 1e160),
                                              (torch.float64, 1e-160)])
def test_the_operator_norm_is_the_top_singular_value_to_rounding(shape, dtype, magnitude):
    """`operator_norm` equals numpy's float64 SVD norm of the same values to 1e-14 relative, for wide, tall, square and
    one-row matrices, a rank-one and a zero matrix, and a badly scaled one (singular values 1 and 1e-9), at magnitudes
    1 and 1e+-160 (float64: the Gram matrix's entries would overflow or underflow unscaled)."""
    torch.manual_seed(11)
    cases = [torch.randn(*shape), torch.randn(shape[0], 1) @ torch.randn(1, shape[1]), torch.zeros(*shape)]
    cases.append(torch.randn(*shape) * torch.logspace(0, -9, shape[1])[None])
    for x in cases:
        x = x.to(dtype) * magnitude
        assert operator_norm(x).item() == pytest.approx(np.linalg.norm(x.double().numpy(), 2), rel=1e-14, abs=0)


def test_a_rescaling_without_a_governing_use_raises():
    """`rescaled` over no ball raises: claim `max_norm_step` (g) rescales into the balls of a governing use's group."""
    with pytest.raises(ValueError, match="governing use's ball"):
        rescaled((), torch.ones(2, 3))


SOLVE = Chain(Dual(solve=True), "dual_solve")


def _tied(solve=False) -> Dual:
    """The resolved DUAL step of deep_transformer(tied=True)'s embedding (d_model x vocab, a lookup and a head)."""
    return Dual(solve=solve).resolved(param_geometry(M.deep_transformer(tied=True))["embed"])


def _slsqp(objective, constraints, size, starts=2):
    """The best feasible max of <g, x> over the intersection of convex ``constraints`` (vector-valued, >= 0) from random
    starts (scipy SLSQP: an independent solver)."""
    rng, best = np.random.default_rng(1), -math.inf
    for _ in range(starts):
        result = minimize(lambda x: -objective @ x, rng.standard_normal(size) * 0.1, method="SLSQP",
                          constraints=[{"type": "ineq", "fun": c} for c in constraints],
                          options={"ftol": 1e-14, "maxiter": 500})
        if all(np.all(c(result.x) >= -1e-9) for c in constraints):
            best = max(best, objective @ result.x)
    return best


ANGLES = 720        # an operator ball as ||D^T u|| <= r on this many unit u: OPT is overestimated by < 3e-6
RELAXED = 1e-5      # the tolerance that leaves


def _ball(a, rows, cols, lo=0, hi=None):
    """A unit ball on columns lo:hi of a (rows, cols) matrix as convex quadratic constraints, for SLSQP:
    squared lines and entries; an operator norm (two rows) through ||D^T u||^2 <= r^2 on `ANGLES` unit vectors u,
    an outer approximation (radius r / cos(pi / (2 ANGLES)))."""
    hi = cols if hi is None else hi
    r2 = a.r(rows, hi - lo) ** 2

    def part(x):
        return x.reshape(rows, cols)[:, lo:hi]
    if a.blocks == "entries":
        return lambda x: 1 - part(x).ravel() ** 2
    if a.axis is not None:
        return lambda x: r2 - (part(x) ** 2).sum(axis=a.axis)
    assert rows == 2
    theta = np.pi * np.arange(ANGLES) / ANGLES
    u = np.stack([np.cos(theta), np.sin(theta)])
    return lambda x: r2 - ((part(x).T @ u) ** 2).sum(axis=0)


def _gradients(rows, cols):
    torch.manual_seed(4)
    dense = torch.randn(rows, cols, dtype=torch.double)
    sparse = torch.zeros(rows, cols, dtype=torch.double)
    sparse[:, :2] = torch.randn(rows, 2, dtype=torch.double)
    rank_one = torch.randn(rows, 1, dtype=torch.double) @ torch.randn(1, cols, dtype=torch.double)
    return [dense, sparse + 0.05 * dense, rank_one]


def _value(local, d):
    return max(_atom_norm(a, d[:, lo:hi]) for a, (lo, hi) in local)


def _check_guarantees(local, g, constraints):
    """Against SLSQP's optimum over the same balls: the rescaled own step of a use with an exact LMO (here the one with
    the least C; the bound holds for any use with its own C) is in every ball and has descent >= OPT / max(1, C), = OPT
    when C <= 1; the ADMM solve is in every ball and within its gap of OPT. Returns C."""
    views = [(math.log(g.shape[0]), math.log(hi - lo)) for _, (lo, hi) in local]
    logs = {k: max(bound(a, b, view, views[k]) for (a, _), view in zip(local, views))
            for k, (b, _) in enumerate(local)}
    reference = _slsqp(g.numpy().ravel(), constraints, g.numel())
    lead = min(logs, key=logs.get)
    ratio = math.exp(logs[lead])
    a, (lo, hi) = local[lead]
    own = torch.zeros_like(g)
    own[:, lo:hi] = a.lmo(g[:, lo:hi])
    step = rescaled(local, own)
    solve = certified(local, g, 1e-6)
    for d in (step, solve):
        assert _value(local, d.numpy()) <= 1 + 1e-12
    ours, solved = (g * step).sum().item(), (g * solve).sum().item()
    assert ours >= reference / max(1.0, ratio) * (1 - RELAXED)
    if ratio <= 1:
        assert ours >= reference * (1 - RELAXED) and reference >= ours * (1 - 1e-6)
    assert solved >= reference * (1 - RELAXED) and reference >= solved * (1 - 1e-6)
    return ratio


@pytest.mark.parametrize("pair", list(itertools.combinations(ATOMS, 2)))
def test_the_rescaled_step_and_the_admm_solve_against_slsqp_on_every_pair_of_norms(pair):
    """Every pair of norm forms on a 2 x 3 matrix, both uses reading all of it (`_check_guarantees`), on two random
    gradients."""
    local = tuple((ATOMS[name], (0, 3)) for name in pair)
    for seed in range(2):
        torch.manual_seed(seed)
        g = torch.randn(2, 3, dtype=torch.double)
        _check_guarantees(local, g, [_ball(a, 2, 3) for a, _ in local])


def test_a_solve_short_of_its_gap_is_an_unsupported_measurement(monkeypatch):
    from tensor_engine import max_norm
    monkeypatch.setattr(max_norm, "ITERATIONS", max_norm.CHECK)
    local = tuple((ATOMS[name], (0, 3)) for name in sorted(ATOMS)[:2])
    with pytest.raises(UnsupportedMeasurementError, match="max-norm solve reached a relative gap"):
        certified(local, torch.randn(2, 3, dtype=torch.double), 1e-15)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_the_tied_step_against_slsqp(which):
    """A 2 x 5 tied view (sqrt(vocab) / d > 1: the head governs with C = sqrt(5) / 2): `_check_guarantees` on the
    executed layout, and the shipped steps: the default is the head's own Newton-Schulz step rescaled into both balls
    (so in both) with descent >= (17/25) / (121/100) OPT / C (`spectral_entry_scale`'s band floor over its ceiling,
    which s can reach; the band holds only above Newton-Schulz's criterion, so this is not proven for every gradient),
    the `solve` option the certified solve, within its gap of SLSQP's optimum."""
    g = _gradients(2, 5)[which]
    norm = param_geometry(M.deep_transformer(tied=True))["embed"].norm
    ((_, local, lead, span),) = plan(norm.uses, 2, 5)
    assert lead.kind == "spectral" and math.exp(span) == pytest.approx(math.sqrt(5) / 2)
    constraints = [_ball(a, 2, 5, lo, hi) for a, (lo, hi) in local]
    _check_guarantees(local, g, constraints)
    default, solve = _tied().direction(g, eps=1e-300), _tied(solve=True).direction(g, eps=1e-300)
    own = Dual(kind="spectral", flipped=True).direction(g, eps=1e-300)
    torch.testing.assert_close(default, own / max(1.0, max(norm_value(use, 0, own) for use in norm.uses)))
    assert max(norm_value(use, 0, d) for use in norm.uses for d in (default, solve)) <= 1 + 1e-12
    reference = _slsqp(g.numpy().ravel(), constraints, 10)
    solved = (g * solve).sum().item()
    assert solved >= reference * (1 - RELAXED) and reference >= solved * (1 - 1e-6)
    assert (g * default).sum().item() >= 68 / 121 * reference / math.exp(span) * (1 - RELAXED)


def test_the_executed_lead_is_the_derived_one_at_every_size():
    """The derived lead is the head (its norm bounds the lookup's by sqrt(vocab) / d along width); at d = 1, vocab 64
    the lookup would have the smaller C (1 against 8), and the step still is the head's own, rescaled (C = 8); a packed
    bias read whole and in slices steps by the whole at every size."""
    norm = param_geometry(M.deep_transformer(tied=True))["embed"].norm
    for rows, cols in ((1, 64), (2, 5), (16, 64)):
        ((_, _, lead, span),) = plan(norm.uses, rows, cols)
        assert lead.kind == "spectral" and lead.governs and math.exp(span) == pytest.approx(max(1, cols ** 0.5 / rows))
    torch.manual_seed(7)
    g = torch.randn(1, 64, dtype=torch.double)
    own = Dual(kind="spectral", flipped=True).direction(g, eps=1e-12)
    torch.testing.assert_close(_tied().direction(g, eps=1e-12),
                               own / max(1.0, max(norm_value(use, 0, own) for use in norm.uses)))
    bias = param_geometry(_packed(OVERLAP))["bias"].norm
    assert [use.slice for use in bias.uses if use.governs] == [(Fraction(0), Fraction(1))]
    assert all(lead.slice == (Fraction(0), Fraction(1)) for _, _, lead, _ in plan(bias.uses, 1, 6))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [16, 1])
def test_the_step_runs_in_half_precision(dtype, rows):
    """Half precision: the norms are computed and the rescale divided in float32, and the step lies in every use's
    ball to its rounding, with C <= 1 (16 x 64) and with the rescale active (1 x 64: C = 8, s > 1)."""
    torch.manual_seed(8)
    g = torch.randn(rows, 64).to(dtype)
    step = _tied().direction(g, eps=1e-7)
    norm = param_geometry(M.deep_transformer(tied=True))["embed"].norm
    own = Dual(kind="spectral", flipped=True).direction(g.float(), eps=1e-7)
    assert (max(norm_value(use, 0, own) for use in norm.uses) > 1.5) == (rows == 1)       # the rescale acts
    assert step.dtype == dtype and max(norm_value(use, 0, step.float()) for use in norm.uses) <= 1.02


def test_a_max_of_norms_with_no_governing_use_is_refused_and_a_zero_gradient_steps_zero():
    """A hand-built `Dual` whose uses mark no governing one raises with the reason; `solve` on a zero gradient
    with eps 0 steps by zero (no 0 / 0 in its damping)."""
    norm = param_geometry(M.deep_transformer(tied=True))["embed"].norm
    loose = tuple(dataclasses.replace(use, governs=False) for use in norm.uses)
    with pytest.raises(DerivationError, match="no single governing use"):
        Dual(kind="spectral", flipped=True, rows=1, uses=loose).direction(torch.randn(2, 5, dtype=torch.double))
    zero = torch.zeros(2, 5, dtype=torch.double)
    assert torch.equal(_tied(solve=True).direction(zero, eps=0.0), zero)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("case, shape", [("deep_transformer", (2, 5)), ("deep_transformer", (16, 64)),
                                         ("thirds", (1, 12)), ("overlap", (1, 6))])
def test_the_default_max_norm_step_of_a_zero_gradient_is_exactly_zero(case, shape, dtype):
    """The default step (eps 1e-7, not `solve`) of an exactly zero gradient is exactly zero, with no NaN: the
    tied matrix (rescale active at 2 x 5, not at 16 x 64), a packed bias read in disjoint thirds and in overlapping
    slices."""
    build, name, _ = DERIVED[case]
    transform = Dual().resolved(param_geometry(build())[name])
    zero = torch.zeros(shape, dtype=dtype)
    step = transform.direction(zero, eps=1e-7)
    assert step.dtype == dtype and torch.equal(step, zero)


def test_a_gradient_zero_on_one_slice_gives_a_finite_feasible_step_zero_there():
    """A packed bias whose gradient vanishes on one slice: disjoint thirds step the others to unit RMS along their own
    gradient (closed form, eps 1e-7) and the zero third by exactly zero; in overlapping slices (the whole governs) a
    gradient zero on the middle slice leaves it exactly zero, and one supported on the first slice only has the whole
    step rescaled until that slice's norm is at its bound (sqrt(3) times the whole's: s < sqrt(3) by the damping)."""
    eps = 1e-7
    torch.manual_seed(9)
    g = torch.randn(1, 12, dtype=torch.double)
    g[:, 4:8] = 0
    thirds = param_geometry(_packed(THIRDS))["bias"].norm
    step = Dual().resolved(param_geometry(_packed(THIRDS))["bias"]).direction(g, eps)
    assert torch.equal(step[:, 4:8], torch.zeros(1, 4, dtype=torch.double))
    for lo in (0, 8):
        torch.testing.assert_close(step[:, lo:lo + 4], g[:, lo:lo + 4] * 2 / (g[:, lo:lo + 4].norm() + eps))
    assert norm_value(thirds, 0, step) <= 1 + 1e-12
    bias = param_geometry(_packed(OVERLAP))["bias"]
    transform, norm = Dual().resolved(bias), bias.norm
    g = torch.randn(1, 6, dtype=torch.double)
    g[:, 2:4] = 0
    step = transform.direction(g, eps)
    assert torch.isfinite(step).all() and torch.equal(step[:, 2:4], torch.zeros(1, 2, dtype=torch.double))
    assert norm_value(norm, 0, step) <= 1 + 1e-12
    g = torch.zeros(1, 6, dtype=torch.double)
    g[:, :2] = torch.randn(1, 2, dtype=torch.double)
    own = transform._of(next(use for use in transform.uses if use.governs)).direction(g, eps)
    first = next(use for use in norm.uses if use.slice == OVERLAP[0])
    slice_norm = norm_value(first, 0, part(first, own))
    assert 1.5 < slice_norm < math.sqrt(3) and norm_value(norm, 0, own) == pytest.approx(slice_norm)
    step = transform.direction(g, eps)
    torch.testing.assert_close(step, own / slice_norm)
    assert norm_value(norm, 0, step) == pytest.approx(1, abs=1e-12) and torch.equal(step[:, 2:], own[:, 2:] * 0)


def test_a_tied_gradient_zero_on_columns_gives_a_step_zero_on_them():
    """A tied lookup and head whose gradient has two nonzero columns (the other tokens never seen): the step's other
    columns are exactly zero (the polar factor and its rescale keep a zero column), it is finite and in both balls with
    the rescale active (2 x 5: C > 1)."""
    torch.manual_seed(0)
    g = torch.zeros(2, 5, dtype=torch.double)
    g[:, [0, 3]] = torch.randn(2, 2, dtype=torch.double)
    norm = param_geometry(M.deep_transformer(tied=True))["embed"].norm
    step = _tied().direction(g, eps=1e-7)
    assert torch.isfinite(step).all() and torch.equal(step[:, [1, 2, 4]], torch.zeros(2, 3, dtype=torch.double))
    own = Dual(kind="spectral", flipped=True).direction(g, eps=1e-7)
    assert max(norm_value(use, 0, own) for use in norm.uses) > 1 + 1e-6
    assert max(norm_value(use, 0, step) for use in norm.uses) <= 1 + 1e-12


def _stacked_tied() -> Graph:
    """A stack of ``grp`` independent d x vocab members, each member read as a one-hot lookup (``grouped``) and, through
    a linear use of the shared parameter, as a head (transposed): a tied parameter with `Param.group_dims`."""
    g = Graph()
    d, vocab, grp = g.dim("d", width=1), g.dim("vocab", width=1), g.dim("grp")
    g.loss(g.grouped(g.input("tok", vocab), grp, d, "E"), MSE)     # the lookup reaches a loss: a live use
    head = g.act(g.linear(g.input("dense", d, encoding="dense"), vocab, "head", shared="E"), "relu", name="a")
    g.loss(g.linear(head, g.dim("out"), "R"))
    return g


def test_a_stacked_tied_parameter_steps_each_member_in_the_max_of_its_uses_norms():
    """`grouped` builds a stack of members (`Param.group_dims`) and `linear(shared=)` can read it transposed, so a
    stacked tied parameter is expressible: its norm is the max of the lookup's and the head's (the head governs, as for
    the unstacked tied matrix), and the optimizer steps every member (own state) as the unstacked step does, each
    rescaled by its own s = max(1, uses' norms of its own step), not one s for the stack."""
    graph = _stacked_tied()
    norm = param_geometry(graph)["E"].norm
    assert graph.params["E"].group_dims and (norm.kind, norm.flipped) == ("spectral", True)
    assert [(use.kind, use.governs) for use in norm.uses] == [("columns", False), ("spectral", True)]
    rules = parameterize(derive_for(graph, STILL), STILL)
    members = _gradients(2, 5)
    table = torch.nn.Parameter(torch.zeros(3, 2, 5, dtype=torch.double))
    (group,) = bridge_param_groups({"E": table}, rules, {"width": 1.0, "depth": 1.0}, 1.0, 1e-12, optimizer=STILL,
                                   graph=graph, base_betas=(0.9, 0.99))
    assert group["group_ndim"] == 1
    table.grad = torch.stack(members)
    EngineOptimizer([group]).step()
    step = -table.detach() / group["lr"]
    own = Dual(kind="spectral", flipped=True)
    scales = []
    for member, got in zip(members, step):
        raw = own.direction(member, group["eps"])
        scales.append(max(1.0, max(norm_value(use, 0, raw) for use in norm.uses)))
        torch.testing.assert_close(got, raw / scales[-1])
        torch.testing.assert_close(got, Dual().resolved(param_geometry(graph)["E"]).direction(member, group["eps"]))
    assert max(scales) > 1.1 and min(scales) == 1.0       # one member rescaled, the others not: no joint s
    assert norm_value(norm, 1, step) <= 1 + 1e-12


@pytest.mark.parametrize("which", [0, 1, 2])
def test_overlapping_slices_against_slsqp(which):
    """A packed bias of 6 read whole and as its first two thirds (the whole governs, C = sqrt(3)): the default step
    (exact own steps: unit-RMS lines) and `solve`, through `Dual.direction`, against SLSQP."""
    g = _gradients(2, 6)[which][:1]
    norm = param_geometry(_packed(OVERLAP))["bias"].norm
    ((_, local, _, span),) = plan(norm.uses, 1, 6)
    assert math.exp(span) == pytest.approx(math.sqrt(3))
    constraints = [_ball(a, 1, 6, lo, hi) for a, (lo, hi) in local]
    reference = _slsqp(g.numpy().ravel(), constraints, 6)
    for solve in (False, True):
        step = Dual(solve=solve).resolved(param_geometry(_packed(OVERLAP))["bias"]).direction(g, eps=1e-300)
        assert _value(local, step.numpy()) <= 1 + 1e-12
        ours = (g * step).sum().item()
        assert ours >= (reference * (1 - 1e-6) if solve else reference / math.sqrt(3) * (1 - 1e-9))
        assert reference >= ours * (1 - 1e-6)


def test_a_governing_use_with_c_at_most_one_gives_its_own_step():
    """Where sqrt(vocab) <= d the head's norm bounds the lookup's at these sizes (C = sqrt(64) / 16): the step is the
    head's own scaled Newton-Schulz polar factor, divided only by its own norm where Newton-Schulz overshoots."""
    torch.manual_seed(0)
    g = torch.randn(16, 64, dtype=torch.double)
    norm = param_geometry(M.deep_transformer(tied=True))["embed"].norm
    own = Dual(kind="spectral", flipped=True).direction(g, eps=1e-12)
    lookup, head = (norm_value(use, 0, own) for use in norm.uses)
    assert lookup <= head * math.sqrt(64) / 16 * (1 + 1e-12)
    for solve in (False, True):
        torch.testing.assert_close(_tied(solve).direction(g, eps=1e-12), own / max(1.0, head))


def test_disjoint_slices_step_each_slice_on_its_own():
    """Disjoint slices dualise apart: each slice of the packed bias steps to unit RMS along its own gradient."""
    transform = Dual().resolved(param_geometry(_packed(THIRDS))["bias"])
    torch.manual_seed(1)
    g = torch.randn(1, 12, dtype=torch.double)
    step = transform.direction(g, eps=0.0)
    for lo in (0, 4, 8):
        torch.testing.assert_close(step[:, lo:lo + 4], g[:, lo:lo + 4] * 2 / g[:, lo:lo + 4].norm())


@pytest.mark.parametrize("solve", [False, True])
@pytest.mark.parametrize("rows, cols", [(2, 5), (16, 64)])
def test_the_max_norm_step_is_degree_zero_and_degree_one_below_its_damping(rows, cols, solve):
    """Scaling the gradient and eps together leaves the step unchanged; with eps 1e8 times the gradient the step is
    linear in the gradient (its `damping`'s grade) and far inside every ball (Newton-Schulz's quintic amplifies
    a tiny input by 3.4445^5 ~ 490). On 2 x 5 `solve` solves; the rest is the rescaled own step."""
    transform = _tied(solve)
    g = _gradients(rows, cols)[1]
    torch.testing.assert_close(transform.direction(7.0 * g, 7e-3), transform.direction(g, 1e-3))
    eps = 1e8 * g.norm().item()
    small = transform.direction(g, eps)
    torch.testing.assert_close(transform.direction(2.0 * g, eps), 2.0 * small, rtol=1e-4, atol=0.0)
    norm = param_geometry(M.deep_transformer(tied=True))["embed"].norm
    assert 0 < max(norm_value(use, 0, small) for use in norm.uses) < 1e-4


def test_the_correlation_map_is_the_governing_use_s_and_raises_only_for_the_admm_solve():
    """The rescaled step has its governing use's correlations (a positive rescale), so its map is that use's, and it
    vmaps (`experiments.step_correlation.MeasuredMap` samples it); `solve` raises where it solves instead of returning a wrong
    map."""
    spectral = Dual(kind="spectral", flipped=True)
    for rows in (4, 16):
        assert _tied().correlation_map(rows, 64)(0.5) == spectral.correlation_map(rows, 64)(0.5)
    with pytest.raises(DerivationError, match="convex solve"):
        _tied(solve=True).correlation_map(4, 64)
    assert _tied(solve=True).correlation_map(16, 64)(0.5) == spectral.correlation_map(16, 64)(0.5)
    torch.manual_seed(2)
    for rows in (4, 16):
        batch = torch.randn(3, rows, 64)
        torch.testing.assert_close(torch.func.vmap(_tied().stateless_step())(batch),
                                   torch.stack([_tied().direction(u) for u in batch]))


def _loss(model, tokens, targets):
    return loss_fn(model(tokens)[0], targets)


@functools.cache
def _tied_derivation(optimizer):
    graph = M.deep_transformer(tied=True)
    d = derive_for(graph, optimizer)
    return graph, d, parameterize(d, optimizer)


@pytest.mark.parametrize("d_model, optimizer", [(4, STILL), (4, SOLVE.with_settings(momentum=0.0)), (16, STILL)],
                         ids=["4", "4-solve", "16"])
def test_the_shipped_path_steps_a_tied_matrix_against_autograd(d_model, optimizer):
    """derive_for -> parameterize -> GraphModel -> param_groups -> EngineOptimizer on a tied transformer (vocab 64;
    d_model 4: C = 2, `solve` solves; 16: C = 1/2). The gradient the step dualises is autograd's, the sum of
    the lookup's and the head's (each measured with the other use reading a detached copy); the step is in every use's
    ball and the loss change of p - h D is -h <G, D> to second order (its remainder falls ~4x when h halves)."""
    graph, d, rules = _tied_derivation(optimizer)
    shape = Shape({"vocab": 64, "d_model": d_model, "heads": 2, "head_dim": d_model // 2, "d_ff": 2 * d_model},
                  {"width": 1.0, "depth": 1.0}, {"stream": 1})
    torch.manual_seed(3)                               # before the model: its init draws from the global stream
    model = GraphModel(graph, d, rules, shape).double()
    tokens, targets = torch.randint(0, 64, (2, 6)), torch.randint(0, 64, (2, 6))
    (group,) = [g for g in param_groups(model, 1e-3, 1e-12, optimizer=optimizer, base_betas=(0.9, 0.99))
                if g["name"].startswith("embed")]
    (p,) = group["params"]
    uses = [op for op in graph.ops if op.param is not None and op.param.name == "embed"]
    parts = []
    for op in uses:
        others = [other for other in uses if other is not op]
        for other in others:
            other.attrs["parameter_detached"] = True
        p.grad = None
        _loss(model, tokens, targets).backward()
        for other in others:
            del other.attrs["parameter_detached"]
        parts.append(p.grad.clone())
    model.zero_grad()
    loss = _loss(model, tokens, targets)
    loss.backward()
    assert all(part.abs().sum() > 0 for part in parts)
    torch.testing.assert_close(p.grad, sum(parts))
    before, grad = p.detach().clone(), p.grad.clone()
    EngineOptimizer([group]).step()
    step = (before - p.detach()) / group["lr"]
    torch.testing.assert_close(step, group["transform"].direction(grad, group["eps"]))
    assert max(norm_value(use, 0, step) for use in param_geometry(graph)["embed"].norm.uses) <= 1 + 1e-12
    descent = (grad * step).sum().item()
    remainders = []
    for h in (1e-4, 5e-5):                             # small enough that the h^2 term dominates the remainder
        with torch.no_grad():
            p.copy_(before - h * step)
            remainders.append(_loss(model, tokens, targets).item() - loss.item() + h * descent)
    assert abs(remainders[0]) < 0.01 * 1e-4 * descent and 0.2 < remainders[1] / remainders[0] < 0.3


def test_a_tied_matrix_stored_transposed_steps_transposed():
    """Stored (vocab, d) as nn.Embedding: every use's layout flips, so the step is the stored-orientation step
    transposed."""
    graph = M.deep_transformer(tied=True)
    rules = parameterize(derive_for(graph, STILL), STILL)
    torch.manual_seed(5)
    grad = torch.randn(8, 64, dtype=torch.double)
    steps = []
    for transposed in (False, True):
        table = torch.nn.Parameter(torch.zeros((64, 8) if transposed else (8, 64), dtype=torch.double))
        (group,) = bridge_param_groups({"embed": table}, rules, {"width": 1.0, "depth": 1.0}, 1.0, 1e-12,
                                       optimizer=STILL, graph=graph, transposed={"embed"} if transposed else (),
                                       base_betas=(0.9, 0.99))
        table.grad = grad.T.clone() if transposed else grad.clone()
        EngineOptimizer([group]).step()
        steps.append(-table.detach() / group["lr"])
    torch.testing.assert_close(steps[1], steps[0].T)


def _shared_score_bias() -> Graph:
    """Two causal attention layers adding one learned (bucket, head) score-bias table, shared by name."""
    g = Graph()
    feats, d, classes = g.dim("feats"), g.dim("d_model", width=1), g.dim("classes")
    heads, head_dim, buckets = g.dim("heads", width=1), g.dim("head_dim"), g.dim("buckets", base_size=4)
    index = [[min(q - k, 3) if k <= q else -1 for k in range(5)] for q in range(5)]
    h = g.linear(g.input("x", feats, encoding="dense"), d, "embed")
    for i in range(2):
        q, k, v = (g.linear(h, (heads, head_dim), f"W_{c}{i}") for c in "qkv")
        scores = g.contract(q, k, over=head_dim, name=f"scores{i}", scale=None, free_axes=("width",))
        biased = g.score_bias(scores, f"biased{i}", buckets, index, (heads,), zero_init=False, param_name="rel")
        attn = g.reshape(g.attend(g.softmax(biased, f"probs{i}"), v, f"attn{i}"), (d,), f"merge{i}")
        h = g.add(h, g.linear(attn, d, f"W_o{i}"), f"res{i}")
    g.loss(g.linear(h, classes, "head"))
    return g


def test_a_score_bias_table_shared_by_two_layers_steps_in_its_one_norm():
    """A `score_bias` table read by two layers reads alike in both (every stored axis written): one "columns" norm of
    the whole table, not a max of uses' norms; DUAL derives it with no lazy tensor and steps it to unit RMS along its
    gradient."""
    graph = _shared_score_bias()
    norm = param_geometry(graph)["rel"].norm
    assert norm.kind == "columns" and norm.uses == () and all(f"biased{i}" in norm.reason for i in range(2))
    d = derive_for(graph, STILL)
    assert d.lazy() == {}
    table = torch.nn.Parameter(torch.zeros(4, 8, dtype=torch.double))
    (group,) = bridge_param_groups({"rel": table}, parameterize(d, STILL), {"width": 1.0}, 1.0, 1e-12, optimizer=STILL,
                                   graph=graph, base_betas=(0.9, 0.99))
    torch.manual_seed(7)
    table.grad = torch.randn_like(table)
    EngineOptimizer([group]).step()
    torch.testing.assert_close(-table.detach() / group["lr"], table.grad / table.grad.square().mean().sqrt())


class _Attention(torch.nn.Module):
    """nn.MultiheadAttention with separate q / k / v projections (kdim, vdim): its in_proj_bias is packed, read in
    thirds."""
    def __init__(self, width):
        super().__init__()
        self.attn = torch.nn.MultiheadAttention(width, 2, kdim=width // 2, vdim=width // 4, batch_first=True)

    def forward(self, query, key, value):
        return self.attn(query, key, value, need_weights=False)[0]


def _example(model):
    return tuple(torch.randn(2, length, size) for length, size in ((3, model.attn.embed_dim), (5, model.attn.kdim),
                                                                    (5, model.attn.vdim)))


def test_a_traced_packed_bias_derives_and_steps_each_slice_on_its_own():
    """The frontend reads MultiheadAttention's packed in_proj_bias as three slices; DUAL derives it (each slice bounds
    itself) and, on the user's module through the traced param groups, steps each third to unit RMS along its own
    gradient."""
    traced = trace(_Attention, _example, (8, 16), {name: "BTF" for name in ("query", "key", "value")},
                   objective=CROSS_ENTROPY)
    norm = param_geometry(traced.graph)["attn.in_proj_bias"].norm
    assert norm.kind == "columns" and [use.slice for use in norm.uses] == THIRDS
    rules = parameterize(derive_for(traced.graph, STILL), STILL)
    model = _Attention(16).double()
    (group,) = [g for g in traced.param_groups(model, rules, {"width": 16}, 1e-3, 1e-12, optimizer=STILL,
                                               base_betas=(0.9, 0.99), reference=traced.bases)
                if g["name"] == "attn.in_proj_bias"]
    (bias,) = group["params"]
    torch.manual_seed(6)
    bias.grad = torch.randn_like(bias)
    before = bias.detach().clone()
    EngineOptimizer([group]).step()
    step = (before - bias.detach()) / group["lr"]
    for g, d in zip(bias.grad.split(16), step.split(16)):
        torch.testing.assert_close(d, g * 4 / g.norm())


# the tied head at d << vocab (findings 2026-10-30): its RMS over vocab classes mixes k Θ(1) aligned logits (the
# input token's at init, the batch's tokens' in the update) with vocab - k CLT logits at n^-1/2, scaling like
# sqrt(a k / vocab + b / n) with O(1) amplitudes a, b: -1/2 while the CLT classes dominate, as at these sizes, and the
# engine's 0 once n >> vocab / k. The whole-vocab slope only shows the CLT part; the parts measured apart are the check
CLT_CLASSES = -0.5
CROSSOVER = ("the head's RMS over vocab = 512 classes is dominated by the CLT classes at these widths (d_model 32-256 "
             "<< vocab / k), below the aligned logits' exponent")
# the tied embedding's own change is one RMS over its use outputs' changes (`validate._class_changes`): the head's vocab
# logits per position outnumber the lookup's d_model entries, so it shows the same crossover
HEAD_CROSSOVER = (*(Deviation(quantity, "unembed", UPPER, CROSSOVER) for quantity in ("forward", "delta")),
                  Deviation("own", "embed", UPPER, CROSSOVER))
# the finite-size allowance (`validate.off`) of the dense transformer's width check at these settings: a pre-norm
# block's subleading terms over d_model 32-256 at two heads (`test_conformance.TRANSFORMER_SIZES`)
TIED_SIZES = 0.3
# seeds giving every check of each run k se within TIED_SIZES (`validate.off`'s power rule): the width run's, 32 needed
# at 28 seeds (the damped W_q; 29 on held-out seeds 2000-2027, none on 1000-1027)
TIED_SEEDS, PARTS_SEEDS = powered_seeds(32), 12
_TIED_BASE = {"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}


@pytest.mark.slow
def test_tied_transformer_conformance_across_widths():
    """deep_transformer(tied=True) under DUAL on the shipped path at d_model 32-128, vocab 512 (sqrt(vocab) <= d <<
    vocab: the head's own step, rescaled), 4 positions per step: every expected quantity is measured, and has the
    engine's width exponent within TIED_SIZES, the lookup's change included, but the tied head's two and the tied
    embedding's own change (read over the head's logits too): the crossover's deviation below the engine's (seen), at
    its CLT classes' exponent within the same allowance."""
    graph = M.deep_transformer(tied=True)
    checks = conformance(graph, DUAL, "width", ratios=(1, 2, 4), base=_TIED_BASE, base_depth={"stream": 2}, batch=1,
                         seq=4, seeds=TIED_SEEDS, gradient_scale="init")
    assert measured(checks) == expected_quantities(graph, first_step=True)
    checks = expect(checks, HEAD_CROSSOVER, "width")
    clt = [dataclasses.replace(c, engine=CLT_CLASSES, expected=None) for c in checks if c.expected]
    assert off(checks, TIED_SIZES) == [] and stale([checks], HEAD_CROSSOVER, TIED_SIZES) == []
    assert off(clt, TIED_SIZES) == []


@pytest.mark.slow
def test_the_tied_heads_aligned_logits_have_the_engines_exponent():
    """The crossover's two parts, measured apart on the shipped path (d_model 32-256, vocab 512, 4 positions): the
    input token's own logit at init and the batch's tokens' logit changes in a step have the engine's exponent for the
    head (its coherent reading), the other classes' logits their CLT exponent, each within TIED_SIZES. This, not the
    whole-vocab slope (dominated by the CLT classes at these sizes), checks the engine's exponent."""
    graph = M.deep_transformer(tied=True)
    d = derive_for(graph, DUAL)
    rules = parameterize(d, DUAL)
    ratios, parts = (1, 2, 4, 8), []
    for ratio in ratios:
        seeds = []
        for seed in range(PARTS_SEEDS):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, Shape(_TIED_BASE, {"width": float(ratio), "depth": 1.0},
                                                      {"stream": 2})).double()
            optimizer = EngineOptimizer(param_groups(model, 1e-3, 1e-4, optimizer=DUAL, base_betas=(0.9, 0.99)))
            tokens, targets = torch.randint(0, 512, (1, 4)), torch.randint(0, 512, (1, 4))
            (before,), _ = model(tokens)
            loss_fn([before], targets).backward()
            optimizer.step()
            with torch.no_grad():
                (after,), _ = model(tokens)
            own = torch.zeros_like(before, dtype=torch.bool).scatter_(-1, tokens.unsqueeze(-1), True)
            batch = torch.zeros(512, dtype=torch.bool)
            batch[torch.cat([tokens.ravel(), targets.ravel()])] = True
            change = (after - before).detach()
            seeds.append([before.detach()[own].square().mean().sqrt().item(),
                          before.detach()[~own].square().mean().sqrt().item(),
                          change[:, :, batch].square().mean().sqrt().item(),
                          change[:, :, ~batch].square().mean().sqrt().item()])
        parts.append(seeds)
    forward, delta = (validate.engine_slope(m["unembed"], "width", ratios) for m in (d.forward, d.delta))
    rows = (("forward", "own logit", forward), ("forward", "other logits", CLT_CLASSES),
            ("delta", "batch logits", delta), ("delta", "other changes", CLT_CLASSES))
    checks = []
    for i, (quantity, label, engine) in enumerate(rows):
        # one readout, no pooled copies: the paired reading
        f = validate.fit(np.log(ratios), [[seed[i] for seed in seeds] for seeds in parts], 1, varying=False)
        checks.append(Check(quantity, label, engine, f.slope, f.se, len(parts[0])))
    assert off(checks, TIED_SIZES) == []


def test_an_undamped_polar_lead_leaves_the_solve_undamped():
    """`Dual(orthogonaliser="exact_polar", solve=True)` on the tied embedding (C > 1 at 2 x 5): the governing use's own
    step is undamped (`Dual._own_damping` None), so the solved step does not move with eps; a zero gradient steps
    zero and a NaN one NaN."""
    t = Dual(solve=True, orthogonaliser="exact_polar").resolved(param_geometry(M.deep_transformer(tied=True))["embed"])
    assert all(t._own_damping(use) is None for use in t.uses if use.governs)
    g = torch.randn(2, 5, generator=torch.Generator().manual_seed(3), dtype=torch.double) * 1e-3
    assert torch.equal(t.direction(g, eps=10.0), t.direction(g, eps=0.0))
    assert torch.equal(t.direction(torch.zeros_like(g), eps=10.0), torch.zeros_like(g))
    g[0, 0] = math.nan
    assert torch.isnan(t.direction(g, eps=1e-7)).any()


def test_a_nan_gradient_propagates_through_the_damped_solve():
    """The damped solve's factor m / (m + eps) is NaN at a NaN gradient, as the own step is, not a zero step."""
    g = torch.randn(2, 5, generator=torch.Generator().manual_seed(4), dtype=torch.double)
    g[1, 2] = math.nan
    assert torch.isnan(_tied(solve=True).direction(g, eps=1e-7)).any()


def test_the_solve_damps_where_the_own_step_forms_its_damping():
    """Newton-Schulz's ||G||_F + eps is formed in at least float32 (`OrthogonaliserRules.formed`): an fp16 gradient's
    solved step is its float32 copy's, rounded. A lines lead forms m / (m + eps) in the state's dtype."""
    from tensor_engine.grades import Formed
    from tensor_engine.max_norm import _damping
    t = _tied(solve=True)
    assert {t._own_damping(use)[1] for use in t.uses if use.governs} == {Formed.FLOAT32}
    g = (torch.randn(2, 5, generator=torch.Generator().manual_seed(5)) * 1e-2).to(torch.float16)
    assert torch.equal(t.direction(g, eps=1e-3), t.direction(g.float(), eps=1e-3).to(torch.float16))
    lines = UnitBall.of("rows", False)
    factor = _damping(lines, g, 1e-3, (None, Formed.STATE))
    m = g.norm(dim=lines.axis).max()
    assert factor.dtype == torch.float16 and torch.equal(factor, m / (m + 1e-3))
    assert not torch.equal(factor.float(), _damping(lines, g, 1e-3, (None, Formed.FLOAT32)))      # the check can fire
