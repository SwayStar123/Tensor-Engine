"""The transposed-use bounds of the random backward reading (claims.TRANSPOSE_SANDWICH, TRANSPOSE_SANDWICH_LIMIT),
executed through the shipped ops (float64 `torch_ops`, torch autograd): a use's backward product W^T g against its CLT
size s^2 fan_out ms(g) (claims.LINEAR_BACKWARD_RANDOM), averaged over ``SEEDS`` draws, tolerance ``SIGMAS`` standard
errors of that mean, plus, at the sandwich's upper end, the exact finite-width Wishart excess 1 / fan_in. No rule reads
the bounds (no graph's loss end is in the Lean class, docs/todo.md), so every program here keeps the statement.
"""
from __future__ import annotations

import math

import pytest
import torch

from tensor_engine import Assumptions, Graph, derive_for, torch_ops
from tensor_engine.assumptions import RANDOM_BACKWARD_INDEPENDENCE
from tensor_engine.calculus import SGD

WIDTHS = (128, 256, 512)
SEEDS = 8
SIGMAS = 4
TIED_SEEDS = 64             # one shared input vector: few draws make a noisy standard error
INIT = Assumptions(gradient_scale="init")


def _mean_se(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1) / len(values))


def _clt_ratio(product: torch.Tensor, g: torch.Tensor, s: float) -> float:
    """ms(W^T g) over its CLT size s^2 fan_out ms(g) (claims.LINEAR_BACKWARD_RANDOM, k = 1), summed over the batch."""
    return float(product.pow(2).sum() / product.shape[-1] / (s ** 2 * g.pow(2).sum()))


def _gaussian(rows: int, cols: int, gen: torch.Generator) -> torch.Tensor:
    return torch.randn(rows, cols, generator=gen, dtype=torch.float64) / math.sqrt(cols)


def _backward_ratio(n: int, rho: int, act: str, seed: int, batch: int = 16) -> float:
    """At W's use in E e -> W (rho n x n) -> act -> loss |.|^2 / 2, the input gradient W^T g against its CLT size."""
    gen = torch.Generator().manual_seed(seed)
    E, W = torch.randn(n, batch, generator=gen, dtype=torch.float64), _gaussian(rho * n, n, gen)
    x = torch_ops.linear(torch.eye(batch, dtype=torch.float64), E, 1, 1).requires_grad_()
    pre = torch_ops.linear(x, W, 1, 1)
    pre.retain_grad()
    torch_ops.act(pre, act).pow(2).sum().div(2).backward()
    return _clt_ratio(x.grad, pre.grad, 1 / math.sqrt(n))


def _ordered_graph(act: str, rho: int) -> Graph:
    """The graph `_backward_ratio` executes; its loss is `Graph.loss`'s, not the quadratic one."""
    g = Graph()
    vocab, n, m = g.dim("vocab"), g.dim("n", width=1), g.dim("m", width=1, base_size=rho)
    g.loss(g.act(g.linear(g.linear(g.input("tok", vocab), n, "E"), m, "W"), act, "h"))
    return g


@pytest.mark.parametrize("act, rho", [("identity", 2), ("tanh", 2), ("tanh", 1)])
def test_an_ordered_program_lies_in_the_sandwich(act, rho):
    """In [1, 1 + rho] of the CLT size at every width; the quadratic loss (g = W x) attains the upper end, so the band
    can fire. The graph's loss gradient is not given, so the engine states the reading."""
    for n in WIDTHS:
        mean, se = _mean_se([_backward_ratio(n, rho, act, seed) for seed in range(SEEDS)])
        assert 1 - SIGMAS * se <= mean <= 1 + rho + 1 / n + SIGMAS * se, (n, mean, se)
        if act == "identity":
            assert abs(mean - (1 + rho + 1 / n)) <= SIGMAS * se, (n, mean, se)
    assert RANDOM_BACKWARD_INDEPENDENCE in derive_for(_ordered_graph(act, rho), SGD, INIT).param_stated["E"]


def _alternation_ratio(n: int, terms: int, seed: int) -> float:
    """P39's alternating construction: xi_j = T eta_{j-1} - xi_{j-1}, eta_j = T^T xi_j - eta_{j-1} (eta_{-1} = 1,
    xi_{-1} = 0), then T^T X on X = sum_j (-1)^j xi_j: 2 / terms of its CLT size in the limit."""
    gen = torch.Generator().manual_seed(seed)
    W = _gaussian(n, n, gen)
    xi, eta = torch.zeros(1, n, dtype=torch.float64), torch.ones(1, n, dtype=torch.float64)
    x = torch.zeros(1, n, dtype=torch.float64)
    for j in range(terms):
        xi = torch_ops.linear(eta, W, 1, 1) - xi
        eta = torch_ops.linear(xi, W, 1, 1, transpose=True) - eta
        x = x + (-1) ** j * xi
    return _clt_ratio(torch_ops.linear(x, W, 1, 1, transpose=True), x, 1 / math.sqrt(n))


def _alternating() -> Graph:
    """P39's cancellation program on a graph: x = E e, W x, W^T (W x), W (W^T W x - 2 x), read out."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    x = g.linear(g.input("tok", vocab), n, "E")
    h1 = g.linear(g.linear(x, n, "W"), n, "Wt", shared="W", parameter_transpose=True)
    h2 = g.linear(g.add(h1, g.scale(x, g.dim("one").size, "cx", base_factor=-2.0), "d"), n, "W2", shared="W")
    g.loss(g.linear(h2, vocab, "U"))
    return g


@pytest.mark.parametrize("terms, limit", [(4, 0.5), (8, 0.25)])
def test_alternating_uses_cancel_below_the_ordered_lower_end_and_stay_stated(terms, limit):
    for n in WIDTHS:
        mean, se = _mean_se([_alternation_ratio(n, terms, seed) for seed in range(SEEDS)])
        assert abs(mean - limit) <= SIGMAS * se, (n, mean, se)
    assert RANDOM_BACKWARD_INDEPENDENCE in derive_for(_alternating(), SGD, INIT).param_stated["E"]


def _tied_energies(n: int, seed: int) -> list[float]:
    """P51 6.1: a tied embedding T and unembedding T^T on x = 1, loss |T^T T x|^2 / 2; the forward T, T^T then reverse
    mode's T, T^T. Mean squares of the four products (limits 1, 2, 5, 14: Catalan moments of T^T T, finite-width
    corrections O(1/n), below the tolerance at these widths)."""
    W = _gaussian(n, n, torch.Generator().manual_seed(seed))
    x = torch.ones(1, n, dtype=torch.float64, requires_grad=True)
    h = torch_ops.linear(x, W, 1, 1)
    h.retain_grad()
    out = torch_ops.linear(h, W, 1, 1, transpose=True)
    out.pow(2).sum().div(2).backward()      # out's gradient is out; h's is T out; x's is T^T (T out)
    return [float(v.detach().pow(2).mean()) for v in (h, out, h.grad, x.grad)]


def _tied_graph() -> Graph:
    g = Graph()
    vocab, n = g.dim("vocab", width=1), g.dim("n", width=1)
    g.loss(g.linear(g.linear(g.input("tok", vocab), n, "E"), vocab, "U", shared="E", parameter_transpose=True))
    return g


def test_a_tied_embedding_breaks_the_sandwich_and_stays_stated():
    """Chronology T, T^T, T, T^T: the backward products are 5/2 and 14/5 of their CLT sizes, above the ordered upper end
    1 + rho = 2 (a forward use after a transposed one)."""
    for n in WIDTHS:
        runs = [_tied_energies(n, seed) for seed in range(TIED_SEEDS)]
        for i, limit in enumerate((1, 2, 5, 14)):
            mean, se = _mean_se([r[i] for r in runs])
            assert abs(mean - limit) <= SIGMAS * se, (n, i, mean, se)
        for i, ratio in ((2, 5 / 2), (3, 14 / 5)):
            mean, se = _mean_se([r[i] / r[i - 1] for r in runs])
            assert mean - SIGMAS * se > 2 and abs(mean - ratio) <= SIGMAS * se, (n, i, mean, se)
    assert RANDOM_BACKWARD_INDEPENDENCE in derive_for(_tied_graph(), SGD, INIT).param_stated["E"]
