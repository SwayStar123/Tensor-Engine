"""DUAL on a parameter with several uses (`max_norm`): a tied lookup and head, a packed bias with sliced uses."""
import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.dual import DUAL, Dual
from tensor_engine.errors import DerivationError
from tensor_engine.frontend import trace
from tensor_engine.graph import Graph
from tensor_engine.max_norm import Atom, bound
from tensor_engine.model_zoo import models as M
from tensor_engine.param_geometry import norm_value, param_geometry
from tensor_engine.torch_bridge import param_groups as bridge_param_groups
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer

n = Mono.of(width=1)
ONE = Mono()


def _packed(parts) -> Graph:
    """d -> one linear map per part, each plus its slice ``(lo, hi)`` of one packed bias, summed -> a readout."""
    g = Graph()
    d, packed = g.dim("d", width=1), g.dim("packed", width=1)
    x = g.input("x", d, encoding="dense")
    total = None
    for i, part in enumerate(parts):
        y = g.bias(g.linear(x, d, f"W{i}"), f"b{i}", param_name="bias", param_dims=(packed,), param_slice=part)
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


ATOMS = {"op": Atom("op", None, 0.3), "column": Atom("line", 0, -0.2), "row": Atom("line", 1, 0.4),
         "entry": Atom("entry", None, 0.0)}


def _atom_norm(a, x):
    scale = math.exp(a.scale)
    if a.form == "op":
        return scale * np.linalg.norm(x, 2)
    if a.form == "line":
        return scale * np.linalg.norm(x, axis=a.axis).max()
    return np.abs(x).max()


@pytest.mark.parametrize("j, k", list(itertools.product(ATOMS, repeat=2)))
def test_bound_is_the_attained_sup_of_the_ratio(j, k):
    """`bound` (claim `max_norm_step`) is the sup of n_j / n_k on a 3 x 5 matrix: one of a single entry, a single full
    line along j's axis, or the all-ones matrix attains it, and no random matrix exceeds it."""
    a, b = ATOMS[j], ATOMS[k]
    limit = math.exp(bound(a, b, math.log(3), math.log(5)))
    line = np.zeros((3, 5))
    line[(slice(None), 0) if a.axis == 0 else (0, slice(None))] = 1.0
    single = np.zeros((3, 5))
    single[0, 0] = 1.0
    extremal = [single, line, np.ones((3, 5))]
    assert max(_atom_norm(a, x) / _atom_norm(b, x) for x in extremal) == pytest.approx(limit, rel=1e-12)
    rng = np.random.default_rng(0)
    for x in rng.standard_normal((500, 3, 5)) * rng.exponential(size=(500, 3, 5)):
        assert _atom_norm(a, x) / _atom_norm(b, x) <= limit * (1 + 1e-12)


def _tied() -> Dual:
    """The resolved DUAL step of deep_transformer(tied=True)'s embedding (d_model x vocab, a lookup and a head)."""
    return Dual().resolved(param_geometry(M.deep_transformer(tied=True))["embed"])


def _slsqp(objective, constraints, size, starts=4):
    """The best feasible max of <g, x> from random starts (scipy SLSQP: an independent solver)."""
    rng, best = np.random.default_rng(1), -math.inf
    for _ in range(starts):
        result = minimize(lambda x: -objective @ x, rng.standard_normal(size) * 0.3, method="SLSQP",
                          constraints=[{"type": "ineq", "fun": c} for c in constraints],
                          options={"ftol": 1e-12, "maxiter": 300})
        if all(c(result.x) >= -1e-9 for c in constraints):
            best = max(best, objective @ result.x)
    return best


def _tied_constraints(cols):
    """Unit balls of a 2-row tied view's lookup (every column RMS <= 1) and head (sqrt(2 / cols) ||D||_op <= 1, i.e.
    r^2 I - D D^T PSD with r^2 = cols / 2: for 2 x 2, both diagonal entries and the determinant >= 0; polynomial)."""
    def gram(x):
        m = x.reshape(2, cols)
        return cols / 2 - m[0] @ m[0], m[0] @ m[1], cols / 2 - m[1] @ m[1]
    columns = [lambda x, j=j: 2 - (x.reshape(2, cols)[:, j] ** 2).sum() for j in range(cols)]
    return columns + [lambda x: gram(x)[0], lambda x: gram(x)[2], lambda x: gram(x)[0] * gram(x)[2] - gram(x)[1] ** 2]


def _gradients(rows, cols):
    torch.manual_seed(4)
    dense = torch.randn(rows, cols, dtype=torch.double)
    sparse = torch.zeros(rows, cols, dtype=torch.double)
    sparse[:, :2] = torch.randn(rows, 2, dtype=torch.double)
    rank_one = torch.randn(rows, 1, dtype=torch.double) @ torch.randn(1, cols, dtype=torch.double)
    return [dense, sparse + 0.05 * dense, rank_one]


@pytest.mark.parametrize("which", [0, 1, 2])
def test_the_tied_step_is_feasible_and_optimal_against_slsqp(which):
    """On a 2 x 5 tied view (sqrt(vocab) / d > 1: neither use's norm bounds the other's, so the step is the certified
    solve) the step is in every use's unit ball (to rounding) and its descent <G, D> is within the solve's stated gap of
    the best of an independent SLSQP solve over the same balls, which in turn is within 1e-5 of it."""
    transform = _tied()
    g = _gradients(2, 5)[which]
    step = transform.direction(g, eps=1e-300)
    norm = param_geometry(M.deep_transformer(tied=True))["embed"].norm
    assert max(norm_value(use, 0, step) for use in norm.uses) <= 1 + 1e-12
    ours = (g * step).sum().item()
    reference = _slsqp(g.numpy().ravel(), _tied_constraints(5), 10)
    assert ours >= reference * (1 - transform.gap) and reference >= ours * (1 - 1e-5)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_overlapping_slices_step_is_feasible_and_optimal_against_slsqp(which):
    """A packed bias of 6 read whole and as its first two thirds: the step has unit-or-less RMS on every use's part and
    is within the solve's gap of the best SLSQP solve over the same balls, and that within 1e-5 of it."""
    transform = Dual().resolved(param_geometry(_packed(OVERLAP))["bias"])
    g = _gradients(2, 6)[which][:1]
    step = transform.direction(g, eps=1e-300)
    parts = [(0, 2), (2, 4), (0, 6)]
    assert max(step[0, lo:hi].square().mean().item() for lo, hi in parts) <= 1 + 1e-12
    ours = (g * step).sum().item()
    constraints = [lambda x, lo=lo, hi=hi: (hi - lo) - (x[lo:hi] ** 2).sum() for lo, hi in parts]
    reference = _slsqp(g.numpy().ravel(), constraints, 6)
    assert ours >= reference * (1 - transform.gap) and reference >= ours * (1 - 1e-5)


def test_a_governing_use_gives_its_own_step():
    """Where sqrt(vocab) <= d the head's norm bounds the lookup's at these sizes: the step is the head's own (the scaled
    Newton-Schulz polar factor of the flipped block), and the lookup's norm of it is at most the head's."""
    transform = _tied()
    torch.manual_seed(0)
    g = torch.randn(16, 64, dtype=torch.double)
    step = transform.direction(g, eps=1e-12)
    torch.testing.assert_close(step, Dual(kind="spectral", flipped=True).direction(g, eps=1e-12))
    norm = param_geometry(M.deep_transformer(tied=True))["embed"].norm
    lookup, head = (norm_value(use, 0, step) for use in norm.uses)
    assert lookup <= head * math.sqrt(64) / 16 * (1 + 1e-12)


def test_disjoint_slices_step_each_slice_on_its_own():
    """Disjoint slices dualise apart: each slice of the packed bias steps to unit RMS along its own gradient."""
    transform = Dual().resolved(param_geometry(_packed(THIRDS))["bias"])
    torch.manual_seed(1)
    g = torch.randn(1, 12, dtype=torch.double)
    step = transform.direction(g, eps=0.0)
    for lo in (0, 4, 8):
        torch.testing.assert_close(step[:, lo:lo + 4], g[:, lo:lo + 4] * 2 / g[:, lo:lo + 4].norm())


@pytest.mark.parametrize("rows, cols", [(2, 5), (16, 64)])
def test_the_max_norm_step_is_degree_zero_with_its_damping(rows, cols):
    """Scaling the gradient and eps together leaves the step unchanged, on the solve (2 x 5) and the closed form."""
    transform = _tied()
    g = _gradients(rows, cols)[1]
    torch.testing.assert_close(transform.direction(7.0 * g, 7e-3), transform.direction(g, 1e-3))


def test_the_null_map_is_stated_only_where_the_step_is_closed_form():
    """At a shape where one use's norm is the max the step has that use's map and vmaps (the confinement null samples
    it); where it is a solve the map raises instead of returning a wrong one."""
    transform = _tied()
    with pytest.raises(NotImplementedError, match="convex solve"):
        transform.correlation_map(4, 64)
    assert transform.correlation_map(16, 64)(0.5) == Dual(kind="spectral", flipped=True).correlation_map(16, 64)(0.5)
    torch.manual_seed(2)
    batch = torch.randn(3, 16, 64)
    torch.testing.assert_close(torch.func.vmap(transform.null_map_sampler())(batch),
                               torch.stack([transform.direction(u) for u in batch]))


def _loss(model, tokens, targets):
    return loss_fn(model(tokens)[0], targets)


@pytest.mark.parametrize("d_model", [4, 16])
def test_the_shipped_path_steps_a_tied_matrix_against_autograd(d_model):
    """derive_for -> parameterize -> GraphModel -> param_groups -> EngineOptimizer on a tied transformer (vocab 64;
    d_model 4: the solve, 16: the head's closed form). The gradient the step dualises is autograd's, the sum of the
    lookup's and the head's (each measured with the other use reading a detached copy); the step is in every use's
    ball (the closed form: within Newton-Schulz's band) and the loss change of p - h D is -h <G, D> to second order (its
    remainder falls ~4x when h halves)."""
    graph = M.deep_transformer(tied=True)
    d = derive_for(graph, DUAL)
    shape = Shape({"vocab": 64, "d_model": d_model, "heads": 2, "head_dim": d_model // 2, "d_ff": 2 * d_model},
                  {"width": 1.0, "depth": 1.0}, {"stream": 1})
    model = GraphModel(graph, d, parameterize(d, DUAL), shape).double()
    torch.manual_seed(3)
    tokens, targets = torch.randint(0, 64, (2, 6)), torch.randint(0, 64, (2, 6))
    (group,) = [g for g in param_groups(model, 1e-3, 1e-12, optimizer=DUAL) if g["name"].startswith("embed")]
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
    EngineOptimizer([group], momentum=0.0).step()
    step = (before - p.detach()) / group["lr"]
    torch.testing.assert_close(step, group["transform"].direction(grad, group["eps"]))
    norms = [norm_value(use, 0, step) for use in param_geometry(graph)["embed"].norm.uses]
    assert max(norms) <= (1 + 1e-12 if d_model == 4 else 1.21)
    descent = (grad * step).sum().item()
    remainders = []
    for h in (1e-3, 5e-4):
        with torch.no_grad():
            p.copy_(before - h * step)
            remainders.append(_loss(model, tokens, targets).item() - loss.item() + h * descent)
    assert abs(remainders[0]) < 0.01 * 1e-3 * descent and 0.2 < remainders[1] / remainders[0] < 0.3


def test_a_tied_matrix_stored_transposed_steps_transposed():
    """Stored (vocab, d) as nn.Embedding: every use's layout flips, so the step is the stored-orientation step
    transposed."""
    graph = M.deep_transformer(tied=True)
    rules = parameterize(derive_for(graph, DUAL), DUAL)
    torch.manual_seed(5)
    grad = torch.randn(8, 64, dtype=torch.double)
    steps = []
    for transposed in (False, True):
        table = torch.nn.Parameter(torch.zeros((64, 8) if transposed else (8, 64), dtype=torch.double))
        (group,) = bridge_param_groups({"embed": table}, rules, {"width": 1.0, "depth": 1.0}, 1.0, 1e-12,
                                       optimizer=DUAL, graph=graph, transposed={"embed"} if transposed else ())
        table.grad = grad.T.clone() if transposed else grad.clone()
        EngineOptimizer([group], momentum=0.0).step()
        steps.append(-table.detach() / group["lr"])
    torch.testing.assert_close(steps[1], steps[0].T)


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
    traced = trace(_Attention, _example, (8, 16), {name: "BTF" for name in ("query", "key", "value")})
    norm = param_geometry(traced.graph)["attn.in_proj_bias"].norm
    assert norm.kind == "columns" and [use.slice for use in norm.uses] == THIRDS
    rules = parameterize(derive_for(traced.graph, DUAL), DUAL)
    model = _Attention(16).double()
    (group,) = [g for g in traced.param_groups(model, rules, {"width": 16}, 1e-3, 1e-12, optimizer=DUAL)
                if g["name"] == "attn.in_proj_bias"]
    (bias,) = group["params"]
    torch.manual_seed(6)
    bias.grad = torch.randn_like(bias)
    before = bias.detach().clone()
    EngineOptimizer([group], momentum=0.0).step()
    step = (before - bias.detach()) / group["lr"]
    for g, d in zip(bias.grad.split(16), step.split(16)):
        torch.testing.assert_close(d, g * 4 / g.norm())
