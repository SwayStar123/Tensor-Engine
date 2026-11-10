"""The transposed-use bounds of the random backward reading (`provenance.transpose_bounds`, claims.TRANSPOSE_SANDWICH /
TRANSPOSE_UNORDERED): the guard on graphs, the bounds executed through the shipped ops, and what `derive_for` states.

Executed checks (float64, `torch_ops`, torch autograd): a use's backward product W^T g against its CLT size
s^2 fan_out ms(g) (claims.LINEAR_BACKWARD_RANDOM), averaged over ``SEEDS`` draws; the tolerance is ``SIGMAS`` standard
errors of that mean, plus, at the sandwich's upper end, the exact finite-width excess of the Wishart moment
(E ||W^T W x||^2 / E ||W x||^2 = 1 + rho + 1/fan_in).
"""
from __future__ import annotations

import math

import pytest
import torch

from tensor_engine import ADAM, Assumptions, Graph, Mono, derive_for, provenance, torch_ops
from tensor_engine.assumptions import RANDOM_BACKWARD_INDEPENDENCE
from tensor_engine.calculus import SGD
from tensor_engine.primitives import of
from tensor_engine.primitives.linear import Linear
from tensor_engine.primitives.route import moe_block
from tests.derivation_grid import GRAPHS

WIDTHS = (128, 256, 512)
SEEDS = 8
SIGMAS = 4
UNCANCELLED = "trained random backward non-cancellation"
INIT, TRAINING = Assumptions(gradient_scale="init"), Assumptions(gradient_scale="training")


def _ordered(g: Graph, optimizer=None) -> dict[str, str | None]:
    return {name: bound.ordered for name, bound in provenance.transpose_bounds(g, optimizer).items()}


def _chain(act="tanh", zero=False, aspect=1) -> Graph:
    """x -> V (fixed in) -> W1 -> act -> W2 -> act -> R (fixed out); W1's fan-out grows as width^aspect."""
    g = Graph()
    d_in, n, m, out = g.dim("in"), g.dim("n", width=1), g.dim("m", width=aspect), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "V")
    h = g.act(g.linear(h, m, "W1"), act, "h1")
    h = g.act(g.linear(h, m, "W2", zero_init=zero), act, "h2")
    g.loss(g.linear(h, out, "R"))
    return g


def _stack(depth: Mono, tied: bool, streams: int = 1) -> Graph:
    """``streams`` residual streams in sequence, each one block (norm -> W -> tanh -> residual) of ``depth`` layers."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    h = g.linear(g.input("tok", vocab), n, "E")
    for s in range(streams):
        h = g.stream(h, f"s{s}", depth=depth)
        branch = g.act(g.linear(g.norm(h, f"ln{s}", eps=1e-5), n, f"W{s}"), "tanh", f"a{s}")
        h = g.residual(h, branch, f"r{s}", scale=Mono())
        if tied:
            g.tie_depth(f"W{s}")
    g.loss(g.linear(h, vocab, "U"))
    return g


def _alternating() -> Graph:
    """P39's cancellation program on a graph: x = E e, W x, W^T (W x), W (W^T W x - 2 x), read out."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    x = g.linear(g.input("tok", vocab), n, "E")
    h1 = g.linear(g.linear(x, n, "W"), n, "Wt", shared="W", parameter_transpose=True)
    h2 = g.linear(g.add(h1, g.scale(x, Mono(), "cx", base_factor=-2.0), "d"), n, "W2", shared="W")
    g.loss(g.linear(h2, vocab, "U"))
    return g


# ----- the guard on graphs ------------------------------------------------------------------------------------------

def test_a_smooth_mlp_holds_for_its_square_matrices_only():
    bounds = _ordered(_chain())
    assert bounds["W1"] is None and bounds["W2"] is None
    assert "a side does not grow" in bounds["V"] and "a side does not grow" in bounds["R"]


def test_a_relu_mlp_is_outside_the_class():
    """relu' has a kink: the backward's phi' g is not pseudo-Lipschitz."""
    assert "relu" in provenance.program_outside(_chain("relu"))
    assert all(reason is not None for reason in _ordered(_chain("relu")).values())


def test_a_growing_aspect_ratio_or_a_zero_init_fails_for_that_matrix_alone():
    bounds = _ordered(_chain(aspect=2))
    assert "different rates" in bounds["W1"] and bounds["W2"] is None
    bounds = _ordered(_chain(zero=True))
    assert "no Gaussian draw" in bounds["W2"] and bounds["W1"] is None


def test_a_kept_base_init_puts_the_program_outside():
    g = Graph()
    g.init_laws["W"] = "rescaled"          # a traced module's own table, kept and rescaled (`init_law.base_law`)
    d_in, n = g.dim("in"), g.dim("n", width=1)
    h = g.act(g.linear(g.act(g.linear(g.input("x", d_in), n, "V"), "tanh"), n, "W"), "tanh")
    g.loss(g.linear(h, d_in, "R"))
    assert "rescaled init" in provenance.program_outside(g)


def test_storage_copies_of_different_laws_put_the_program_outside():
    """One vector read as a gain before a stream (copy 0 starts at ones) and as a bias inside its block (each layer's
    copy a random draw, `measurable._values`): no draw of one law."""
    def stack(shared: bool) -> Graph:
        g = Graph()
        vocab, n = g.dim("vocab"), g.dim("n", width=1)
        h = g.stream(g.gain(g.linear(g.input("tok", vocab), n, "E"), "c", (n,)), "s", depth=Mono())
        b = g.bias(h, "b", param_name="c" if shared else None)
        h = g.residual(h, g.act(g.linear(b, n, "W"), "tanh"), "r", scale=Mono())
        g.loss(g.linear(h, vocab, "U"))
        return g
    assert "mixed init" in provenance.program_outside(stack(shared=True))
    assert provenance.program_outside(stack(shared=False)) is None


def test_tied_embedding_and_unembedding_fail():
    """A fixed vocabulary side, and the two orientations."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    h = g.act(g.linear(g.linear(g.input("tok", vocab), n, "E"), n, "W"), "tanh")
    g.loss(g.linear(h, vocab, "U", shared="E"))
    assert "a side does not grow" in _ordered(g)["E"]


def test_a_transposed_use_in_the_forward_pass_fails():
    bounds = provenance.transpose_bounds(_alternating(), SGD)
    assert "both orientations" in bounds["W"].ordered
    assert bounds["W"].unordered is None        # the any-order bound needs no chronology


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("streams", [1, 2])
def test_a_block_stack_holds_at_fixed_depth_and_fails_when_its_depth_grows(tied, streams):
    fixed, growing = _ordered(_stack(Mono(), tied, streams)), _ordered(_stack(Mono.of(depth=1), tied, streams))
    assert all(fixed[f"W{s}"] is None for s in range(streams))
    assert all("grows along depth" in reason for reason in growing.values())


def test_a_growing_count_puts_the_program_outside():
    g = Graph(positions=Mono.of(positions=1))
    d_in, n = g.dim("in"), g.dim("n", width=1)
    h = g.act(g.linear(g.act(g.linear(g.input("x", d_in), n, "V"), "tanh"), n, "W"), "tanh")
    g.loss(g.linear(h, d_in, "R"))
    assert "grows along positions" in provenance.program_outside(g)


def test_a_top_k_route_is_outside_the_class():
    g = moe_block()
    route = next(op for op in g.ops if op.kind == "route")
    assert of(route).outside_program(route) is not None
    assert all(bound.ordered is not None and bound.unordered is not None
               for bound in provenance.transpose_bounds(g, SGD).values())


def test_norms_need_a_denominator_bounded_below():
    def norm_chain(**norm):
        g = Graph()
        d_in, n = g.dim("in"), g.dim("n", width=1)
        h = g.norm(g.linear(g.input("x", d_in), n, "V"), "ln", **norm)
        g.loss(g.linear(g.act(g.linear(h, n, "W"), "tanh"), d_in, "R"))
        return g
    assert provenance.program_outside(norm_chain(eps=1e-5)) is None
    assert "denominator" in provenance.program_outside(norm_chain(eps=0.0))
    assert "denominator" in provenance.program_outside(norm_chain(eps=1e-5, kind="l2"))


def test_the_training_map_needs_steps_linear_in_the_gradient():
    g = _chain()
    assert provenance.transpose_bounds(g, SGD)["W1"].unordered is None
    assert "not linear" in provenance.transpose_bounds(g, ADAM)["W1"].unordered
    assert "no optimizer" in provenance.transpose_bounds(g)["W1"].unordered


# ----- executed through the shipped ops -----------------------------------------------------------------------------

def _mean_se(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1) / len(values))


def _clt_ratio(product: torch.Tensor, g: torch.Tensor, s: float) -> float:
    """ms(W^T g) over its CLT size s^2 fan_out ms(g) (claims.LINEAR_BACKWARD_RANDOM, k = 1), entries summed over the
    batch."""
    return float(product.pow(2).sum() / product.shape[-1] / (s ** 2 * g.pow(2).sum()))


def _backward_ratio(n: int, rho: int, act: str, seed: int, batch: int = 16) -> float:
    """At W's use in E e -> W (rho n x n) -> act -> loss |.|^2 / 2, the input gradient W^T g against its CLT size."""
    gen = torch.Generator().manual_seed(seed)
    s = 1 / math.sqrt(n)
    E = torch.randn(n, batch, generator=gen, dtype=torch.float64)
    W = torch.randn(rho * n, n, generator=gen, dtype=torch.float64) * s
    x = torch_ops.linear(torch.eye(batch, dtype=torch.float64), E, 1, 1).requires_grad_()
    pre = torch_ops.linear(x, W, 1, 1)
    pre.retain_grad()
    torch_ops.act(pre, act).pow(2).sum().div(2).backward()
    return _clt_ratio(x.grad, pre.grad, s)


def _guarded(act: str, rho: int) -> Graph:
    """The graph `_backward_ratio` executes."""
    g = Graph()
    vocab, n, m = g.dim("vocab"), g.dim("n", width=1), g.dim("m", width=1, base_size=rho)
    h = g.act(g.linear(g.linear(g.input("tok", vocab), n, "E"), m, "W"), act, "h")
    g.loss(h)
    return g


@pytest.mark.parametrize("act, rho", [("identity", 2), ("tanh", 2), ("tanh", 1)])
def test_the_sandwich_holds_where_the_guard_does(act, rho):
    """In [1, 1 + rho] of the CLT size at every width; the quadratic loss (g = W x) attains the upper end, so the band
    can fire."""
    assert _ordered(_guarded(act, rho))["W"] is None
    for n in WIDTHS:
        mean, se = _mean_se([_backward_ratio(n, rho, act, seed) for seed in range(SEEDS)])
        assert 1 - SIGMAS * se <= mean <= 1 + rho + 1 / n + SIGMAS * se, (n, mean, se)
        if act == "identity":
            assert abs(mean - (1 + rho + 1 / n)) <= SIGMAS * se, (n, mean, se)


def _c_ratio(n: int, c: float, seed: int) -> float:
    """P39's witness on a square T: g0 = T 1, g1 = T^T g0, g2 = T (g1 - c 1), g2 against its CLT size."""
    gen = torch.Generator().manual_seed(seed)
    s = 1 / math.sqrt(n)
    W = torch.randn(n, n, generator=gen, dtype=torch.float64) * s
    one = torch.ones(1, n, dtype=torch.float64)
    x = torch_ops.linear(torch_ops.linear(one, W, 1, 1), W, 1, 1, transpose=True) - c * one
    return _clt_ratio(torch_ops.linear(x, W, 1, 1), x, s)


def _alternation_ratio(n: int, terms: int, seed: int) -> float:
    """P39's alternating construction: pure Gaussians xi_j = T eta_{j-1} - xi_{j-1}, eta_j = T^T xi_j - eta_{j-1}
    (eta_{-1} = 1, xi_{-1} = 0), then T^T X on X = sum_j (-1)^j xi_j: in the limit (x_0^2 + sum_j (x_j + x_{j+1})^2) /
    sum_j x_j^2 = 2 / terms of its CLT size."""
    gen = torch.Generator().manual_seed(seed)
    s = 1 / math.sqrt(n)
    W = torch.randn(n, n, generator=gen, dtype=torch.float64) * s
    xi, eta = torch.zeros(1, n, dtype=torch.float64), torch.ones(1, n, dtype=torch.float64)
    x = torch.zeros(1, n, dtype=torch.float64)
    for j in range(terms):
        xi = torch_ops.linear(eta, W, 1, 1) - xi
        eta = torch_ops.linear(xi, W, 1, 1, transpose=True) - eta
        x = x + (-1) ** j * xi
    return _clt_ratio(torch_ops.linear(x, W, 1, 1, transpose=True), x, s)


def test_the_cancellation_program_falls_below_the_ordered_lower_end_and_stays_stated():
    """c = 2 gives 1/2; longer alternations 2 / terms, towards 0. The guard rejects such a graph (W in both orientations
    at init), and the parameters upstream keep the statement."""
    for n in WIDTHS:
        for ratio, limit in ((lambda seed: _c_ratio(n, 2.0, seed), 0.5),
                             (lambda seed: _alternation_ratio(n, 4, seed), 0.5),
                             (lambda seed: _alternation_ratio(n, 8, seed), 0.25)):
            mean, se = _mean_se([ratio(seed) for seed in range(SEEDS)])
            assert abs(mean - limit) <= SIGMAS * se, (n, limit, mean, se)
    d = derive_for(_alternating(), SGD, INIT)
    assert RANDOM_BACKWARD_INDEPENDENCE in d.param_stated["E"]


def _reuse_ratios(n: int, seed: int) -> tuple[float, float]:
    """P48 6.4: a vector x = 1 trained one SGD step (rate 1/3) on |W^T x|^2 / 2 (frozen square W), then reused: the
    forward W^T x_1 against its CLT size; and the trained backward of a target loss |W x - 2|^2 / 2 after one step at
    the same rate, W^T g_1 against its CLT size."""
    gen = torch.Generator().manual_seed(seed)
    s = 1 / math.sqrt(n)
    W = torch.randn(n, n, generator=gen, dtype=torch.float64) * s
    x = torch.ones(1, n, dtype=torch.float64, requires_grad=True)
    torch_ops.linear(x, W, 1, 1, transpose=True).pow(2).sum().div(2).backward()
    x1 = (x - x.grad / 3).detach()
    forward = _clt_ratio(torch_ops.linear(x1, W, 1, 1, transpose=True), x1, s)
    x = torch.ones(1, n, dtype=torch.float64, requires_grad=True)
    (torch_ops.linear(x, W, 1, 1) - 2).pow(2).sum().div(2).backward()
    x1 = (x - x.grad / 3).detach().requires_grad_()
    out = torch_ops.linear(x1, W, 1, 1)
    out.retain_grad()
    (out - 2).pow(2).sum().div(2).backward()
    return forward, _clt_ratio(x1.grad, out.grad, s)


def test_trained_reuse_falls_below_the_ordered_lower_end_and_its_lower_side_stays_stated():
    """After one SGD step the reuse is 2/5 of its CLT size (P48 6.4) and a trained backward product falls below it too:
    the trained reading keeps its lower side stated (within the any-order bound's [0, 4] for a square W), while the
    init reading of the same graph is the sandwich's."""
    for n in WIDTHS:
        ratios = [_reuse_ratios(n, seed) for seed in range(SEEDS)]
        mean, se = _mean_se([r[0] for r in ratios])
        assert abs(mean - 0.4) <= SIGMAS * se, (n, mean, se)
        mean, se = _mean_se([r[1] for r in ratios])
        assert 0 < mean + SIGMAS * se and mean + SIGMAS * se < 1, (n, mean, se)
    g = Graph()
    one, n = g.dim("one"), g.dim("n", width=1)
    g.loss(g.linear(g.linear(g.input("e", one), n, "x"), n, "W"))
    g.freeze("W")
    trained = derive_for(g, SGD).param_stated["x"]
    assert RANDOM_BACKWARD_INDEPENDENCE not in trained
    assert any(s.name == UNCANCELLED and "W (W)" in s.statement for s in trained)
    assert all(s.name != UNCANCELLED for s in derive_for(g, SGD, INIT).param_stated["x"])
    assert RANDOM_BACKWARD_INDEPENDENCE in derive_for(g, ADAM).param_stated["x"]


# ----- what derive_for states ---------------------------------------------------------------------------------------

def _carriers(derivation, name: str) -> set[str]:
    return {p for p, found in derivation.param_stated.items() if any(s.name == name for s in found)}


def test_init_readings_are_discharged_exactly_where_the_guard_holds():
    """W1 (n -> width^2) fails the aspect ratio, W2 (square) holds: V's gradient passes W1's reading (stated), W1's
    gradient only W2's (discharged)."""
    d = derive_for(_chain(aspect=2), SGD, INIT)
    assert _carriers(d, RANDOM_BACKWARD_INDEPENDENCE.name) == {"V"}
    trained = derive_for(_chain(aspect=2), SGD)
    assert _carriers(trained, RANDOM_BACKWARD_INDEPENDENCE.name) == {"V"}
    assert _carriers(trained, UNCANCELLED) == {"V", "W1"}


@pytest.mark.parametrize("model", ["mlp2_relu", "mlp3_tanh_nobias", "transformer", "deep", "moe"])
@pytest.mark.parametrize("assumptions", [INIT, TRAINING], ids=["init", "training"])
def test_the_discharge_changes_nothing_where_the_guard_fails(model, assumptions, monkeypatch):
    """Against the same derivation with no bound read: equal where no matrix is covered; where every reading is (the
    tanh MLP), nothing is left of the family at init and only the lower side in training."""
    g = GRAPHS[model]()
    covered = {name for name, bound in provenance.transpose_bounds(g, SGD).items()
               if (bound.ordered if assumptions is INIT else bound.unordered) is None}
    d = derive_for(g, SGD, assumptions)
    monkeypatch.setattr(Linear, "backward_certificates", lambda self, op: {})
    plain = derive_for(g, SGD, assumptions)
    found = _carriers(d, RANDOM_BACKWARD_INDEPENDENCE.name)
    if not covered:
        assert found == _carriers(plain, RANDOM_BACKWARD_INDEPENDENCE.name) and not _carriers(d, UNCANCELLED)
    else:
        assert found == set()                   # the tanh MLP: both its readings (W_h1, W_h2) covered
        lower = _carriers(d, UNCANCELLED)
        assert lower == (set() if assumptions is INIT else _carriers(plain, RANDOM_BACKWARD_INDEPENDENCE.name))
