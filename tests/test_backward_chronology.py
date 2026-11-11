"""The transposed-use bounds of the random backward reading (claims.TRANSPOSE_SANDWICH, TRANSPOSE_SANDWICH_LIMIT),
executed through the shipped ops (float64 `torch_ops`, torch autograd): a use's backward product W^T g against its CLT
size s^2 fan_out ms(g) (claims.LINEAR_BACKWARD_RANDOM) over ``SEEDS`` draws, tolerance ``SIGMAS`` standard errors.
Where a finite-width value is known it is the real Wishart moment E tr (G^T G)^k (G Gaussian, k <= 4), compared as a
ratio of seed means (delta-method standard error). The ordered program is certified (`chronology`, P51 Theorem 1A): its init reading is
discharged, its trained one stays stated; the out-of-order programs keep the init reading.
Null calibration of the SIGMAS band: a ratio of S seed means is normal to first order (delta method), so SIGMAS = 4
standard errors from S = SEEDS draws is two-sided about 6e-5 per check (Student-t at S - 1 degrees is looser).
"""
from __future__ import annotations

import math

import pytest
import torch

from tensor_engine import Assumptions, Graph, derive_for, torch_ops
from tensor_engine.assumptions import RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE
from tensor_engine.calculus import SGD

WIDTHS = (128, 256, 512)
SEEDS = 8
SIGMAS = 4
TIED_SEEDS = 64             # one shared input vector: few draws make a noisy standard error
INIT = Assumptions(gradient_scale="init")


def _mean_se(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1) / len(values))


def _ratio_of_means(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """mean(num) / mean(den) over the seeds and its delta-method standard error."""
    num, den = (sum(v) / len(pairs) for v in zip(*pairs))
    ratio = num / den
    return ratio, _mean_se([a - ratio * b for a, b in pairs])[1] / den


def _clt_terms(product: torch.Tensor, g: torch.Tensor, s: float) -> tuple[float, float]:
    """ms(W^T g) and its CLT size s^2 fan_out ms(g) (claims.LINEAR_BACKWARD_RANDOM, k = 1), summed over the batch."""
    return float(product.pow(2).sum() / product.shape[-1]), float(s ** 2 * g.pow(2).sum())


def _gaussian(rows: int, cols: int, gen: torch.Generator) -> torch.Tensor:
    return torch.randn(rows, cols, generator=gen, dtype=torch.float64) / math.sqrt(cols)


def _backward_terms(n: int, rho: int, act: str, seed: int, batch: int = 16) -> tuple[float, float]:
    """At W's use in E e -> W (rho n x n) -> act -> loss |.|^2 / 2, the input gradient W^T g and its CLT size."""
    gen = torch.Generator().manual_seed(seed)
    E, W = torch.randn(n, batch, generator=gen, dtype=torch.float64), _gaussian(rho * n, n, gen)
    x = torch_ops.linear(torch.eye(batch, dtype=torch.float64), E, 1, 1).requires_grad_()
    pre = torch_ops.linear(x, W, 1, 1)
    pre.retain_grad()
    torch_ops.act(pre, act).pow(2).sum().div(2).backward()
    return _clt_terms(x.grad, pre.grad, 1 / math.sqrt(n))


def _ordered_graph(act: str, rho: int) -> Graph:
    """The graph `_backward_terms` executes; its loss is `Graph.loss`'s, not the quadratic one."""
    g = Graph()
    vocab, n, m = g.dim("vocab"), g.dim("n", width=1), g.dim("m", width=1, base_size=rho)
    g.loss(g.act(g.linear(g.linear(g.input("tok", vocab), n, "E"), m, "W"), act, "h"))
    return g


@pytest.mark.parametrize("act, rho", [("identity", 2), ("tanh", 2), ("tanh", 1)])
def test_an_ordered_program_lies_in_the_sandwich(act, rho):
    """The ratio of seed means is in [1, 1 + rho] of the CLT size, the limit band (P39), up to the seed band. The
    identity case has the exact finite-width upper end 1 + rho + 1/n (E (G^T G)^2 = m (m + n + 1) I, G m x n) and the
    quadratic loss (g = W x) attains it as a ratio of expectations, so the band can fire; tanh has no derived finite-n
    value, only the limit check. The graph is certified: the init reading is discharged, the trained one stated."""
    for n in WIDTHS:
        ratio, se = _ratio_of_means([_backward_terms(n, rho, act, seed) for seed in range(SEEDS)])
        upper = 1 + rho + (1 / n if act == "identity" else 0)
        assert 1 - SIGMAS * se <= ratio <= upper + SIGMAS * se, (n, ratio, se)
        if act == "identity":
            assert abs(ratio - upper) <= SIGMAS * se, (n, ratio, se)
    # W^T g is the backward signal E's gradient reads (W's own gradient does not use it)
    assert RANDOM_BACKWARD_INDEPENDENCE not in derive_for(_ordered_graph(act, rho), SGD, INIT).param_stated["E"]
    assert TRAINED_RANDOM_BACKWARD_INDEPENDENCE in derive_for(_ordered_graph(act, rho), SGD).param_stated["E"]


def _alternation_terms(n: int, terms: int, seed: int) -> tuple[float, float]:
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
    return _clt_terms(torch_ops.linear(x, W, 1, 1, transpose=True), x, 1 / math.sqrt(n))


def _alternating() -> Graph:
    """P39's cancellation program on a graph: x = E e, W x, W^T (W x), W (W^T W x - 2 x), read out."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    x = g.linear(g.input("tok", vocab), n, "E")
    h1 = g.linear(g.linear(x, n, "W"), n, "Wt", shared="W", parameter_transpose=True)
    h2 = g.linear(g.add(h1, g.scale(x, g.dim("one").size, "cx", base_factor=-2.0), "d"), n, "W2", shared="W")
    g.loss(g.linear(h2, vocab, "U"))
    return g


def test_alternating_uses_cancel_below_the_ordered_lower_end_and_stay_stated():
    """Out of order the ratio of seed means falls below the ordered lower end 1, and further with more alternations
    (limit 2 / terms, P39; its finite-n value is not derived, so only the ordering against 1 and between the two
    lengths is checked, each by SIGMAS standard errors)."""
    for n in WIDTHS:
        (short, se_short), (long, se_long) = (
            _ratio_of_means([_alternation_terms(n, terms, seed) for seed in range(SEEDS)]) for terms in (4, 8))
        assert short + SIGMAS * se_short < 1, (n, short, se_short)
        assert long + SIGMAS * math.hypot(se_short, se_long) < short, (n, short, long, se_short, se_long)
    # W's backward products reach E's gradient, so E's coefficients carry the reading
    assert RANDOM_BACKWARD_INDEPENDENCE in derive_for(_alternating(), SGD, INIT).param_stated["E"]


def _wishart_moments(n: int) -> tuple[float, ...]:
    """E tr A^k / n, k = 1..4, A = T^T T with T square n x n of N(0, 1/n) entries (real Wishart moments; Catalan
    1, 2, 5, 14 in the limit)."""
    return 1.0, 2 + 1 / n, 5 + 6 / n + 4 / n ** 2, 14 + 29 / n + 42 / n ** 2 + 20 / n ** 3


def _tied_energies(n: int, seed: int) -> list[float]:
    """P51 6.1: a tied embedding T and unembedding T^T on x = 1, loss |T^T T x|^2 / 2; the forward T, T^T then reverse
    mode's T, T^T. Mean squares of the four products, x^T A^k x / n for k = 1..4: expectation `_wishart_moments` by
    rotation invariance."""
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
    """Chronology T, T^T, T, T^T: the backward products are 5/2 and 14/5 of their CLT sizes in the limit (ratios of the
    finite-width moments here), above the ordered upper end 1 + rho = 2 (a forward use after a transposed one)."""
    for n in WIDTHS:
        runs = [_tied_energies(n, seed) for seed in range(TIED_SEEDS)]
        moments = _wishart_moments(n)
        for i, expected in enumerate(moments):
            mean, se = _mean_se([r[i] for r in runs])
            assert abs(mean - expected) <= SIGMAS * se, (n, i, mean, se)
        for i in (2, 3):
            ratio, se = _ratio_of_means([(r[i], r[i - 1]) for r in runs])
            assert ratio - SIGMAS * se > 2, (n, i, ratio, se)
            assert abs(ratio - moments[i] / moments[i - 1]) <= SIGMAS * se, (n, i, ratio, se)
    # E is the tied matrix: its gradient reads the backward products T^T g
    assert RANDOM_BACKWARD_INDEPENDENCE in derive_for(_tied_graph(), SGD, INIT).param_stated["E"]
