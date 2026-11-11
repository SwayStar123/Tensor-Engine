"""The transposed-use bounds of the random backward reading (claims.TRANSPOSE_SANDWICH, TRANSPOSE_SANDWICH_LIMIT),
executed through the shipped ops (float64 `torch_ops`, torch autograd): a use's backward product W^T g against its CLT
size s^2 fan_out ms(g) (claims.LINEAR_BACKWARD_RANDOM), as a ratio of seed means against finite-width values (Wishart
moments, an exact conditional split) or derived finite-width bounds. No rule reads the bounds (no graph's loss end is
in the Lean class, docs/todo.md), so the assumption stays stated on every program here.
Calibration: a mean (or a delta-method ratio of means) over S seeds with its standard error estimated from the same S
seeds is Student t at S - 1 degrees to first order; each check uses that quantile at two-sided level ``ALPHA``.
"""
from __future__ import annotations

import math

import pytest
import torch
from scipy.stats import t as student_t

from tensor_engine import Assumptions, Graph, derive_for, torch_ops
from tensor_engine.assumptions import RANDOM_BACKWARD_INDEPENDENCE
from tensor_engine.calculus import SGD

WIDTHS = (128, 256, 512)
SEEDS = 8
ALPHA = 1e-3                # two-sided level per check
TIED_SEEDS = 64             # one shared input vector: few draws make a noisy standard error
INIT = Assumptions(gradient_scale="init")


def _mean_se(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1) / len(values))


def _band(seeds: int) -> float:
    """The Student t quantile at ``seeds`` - 1 degrees, two-sided level ALPHA."""
    return float(student_t.ppf(1 - ALPHA / 2, seeds - 1))


def _influence(pairs: list[tuple[float, float]]) -> tuple[float, list[float]]:
    """mean(num) / mean(den) over the seeds and each seed's delta-method influence on it."""
    num, den = (sum(v) / len(pairs) for v in zip(*pairs))
    ratio = num / den
    return ratio, [(a - ratio * b) / den for a, b in pairs]


def _ratio_of_means(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """mean(num) / mean(den) over the seeds and its delta-method standard error."""
    ratio, influence = _influence(pairs)
    return ratio, _mean_se(influence)[1]


def _paired_difference(first: list[tuple[float, float]], second: list[tuple[float, float]]) -> tuple[float, float]:
    """The difference of two ratios of means over the same seeds and its standard error (paired influences)."""
    (a, da), (b, db) = _influence(first), _influence(second)
    return a - b, _mean_se([x - y for x, y in zip(da, db)])[1]


def _clt_terms(product: torch.Tensor, g: torch.Tensor, s: float) -> tuple[float, float]:
    """ms(W^T g) and its CLT size s^2 fan_out ms(g) (claims.LINEAR_BACKWARD_RANDOM, k = 1), summed over the batch."""
    return float(product.pow(2).sum() / product.shape[-1]), float(s ** 2 * g.pow(2).sum())


def _gaussian(rows: int, cols: int, gen: torch.Generator) -> torch.Tensor:
    return torch.randn(rows, cols, generator=gen, dtype=torch.float64) / math.sqrt(cols)


BATCH = 16                  # the forward inputs: rank r = BATCH


def _backward_terms(n: int, rho: int, act: str, seed: int) -> dict[str, float]:
    """At W's use in E e -> W (rho n x n) -> act -> loss |.|^2 / 2: ms(W^T g) (``total``), its CLT size (``clt``), its
    parts outside and inside the span of the forward inputs X (``gaussian``, ``zdot``) and |W U|_op^2 (U an orthonormal
    basis of span X)."""
    gen = torch.Generator().manual_seed(seed)
    E, W = torch.randn(n, BATCH, generator=gen, dtype=torch.float64), _gaussian(rho * n, n, gen)
    x = torch_ops.linear(torch.eye(BATCH, dtype=torch.float64), E, 1, 1).requires_grad_()
    pre = torch_ops.linear(x, W, 1, 1)
    pre.retain_grad()
    torch_ops.act(pre, act).pow(2).sum().div(2).backward()
    total, clt = _clt_terms(x.grad, pre.grad, 1 / math.sqrt(n))
    U = torch.linalg.qr(E).Q                                    # n x r
    inside = x.grad @ U @ U.T
    return {"total": total, "clt": clt, "zdot": float(inside.pow(2).sum() / n),
            "gaussian": float((x.grad - inside).pow(2).sum() / n), "op": float(torch.linalg.matrix_norm(W @ U, 2) ** 2)}


def _ordered_graph(act: str, rho: int) -> Graph:
    """The graph `_backward_terms` executes; its loss is `Graph.loss`'s, not the quadratic one."""
    g = Graph()
    vocab, n, m = g.dim("vocab"), g.dim("n", width=1), g.dim("m", width=1, base_size=rho)
    g.loss(g.act(g.linear(g.linear(g.input("tok", vocab), n, "E"), m, "W"), act, "h"))
    return g


@pytest.mark.parametrize("act, rho", [("identity", 2), ("tanh", 2), ("tanh", 1)])
def test_an_ordered_program_lies_in_the_sandwich(act, rho):
    """Finite-width sandwich by exact conditioning on the forward outputs Y = W X (g depends on W through Y only):
    W^T g outside span X is (W P_X^perp)^T g with W P_X^perp independent of g, so its mean square is (n - r) / n of the
    CLT size in expectation; inside span X it is |U^T W^T g|^2 <= |W U|_op^2 |g|^2 per seed, and
    E |W U|_op^2 <= (rho^1/2 + (r / n)^1/2)^2 + 1/n (Gordon; Gaussian concentration, Lipschitz n^-1/2). So the ratio
    lies in [(n - r) / n, (n - r) / n + that], tending to P39's [1, 1 + rho]. The identity case's exact value
    1 + rho + 1/n (E (G^T G)^2 = m (m + n + 1) I, G m x n) makes the band fire. The graph's loss gradient is not
    given, so the engine states the reading."""
    for n in WIDTHS:
        runs = [_backward_terms(n, rho, act, seed) for seed in range(SEEDS)]
        band, floor = _band(SEEDS), (n - BATCH) / n
        for run in runs:        # the Z-dot part's deterministic bound, up to round-off
            assert run["zdot"] <= run["op"] * run["clt"] * (1 + 1e-12), (n, run)
        gaussian, se = _ratio_of_means([(r["gaussian"], r["clt"]) for r in runs])
        assert abs(gaussian - floor) <= band * se, (n, gaussian, se)
        ratio, se = _ratio_of_means([(r["total"], r["clt"]) for r in runs])
        upper = floor + (math.sqrt(rho) + math.sqrt(BATCH / n)) ** 2 + 1 / n
        assert floor - band * se <= ratio <= upper + band * se, (n, ratio, se)
        if act == "identity":
            assert abs(ratio - (1 + rho + 1 / n)) <= band * se, (n, ratio, se)
    # W^T g is the backward signal E's gradient reads (W's own gradient does not use it)
    assert RANDOM_BACKWARD_INDEPENDENCE in derive_for(_ordered_graph(act, rho), SGD, INIT).param_stated["E"]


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
    lengths is checked; both lengths use the same seeds, so their difference has the paired standard error)."""
    band = _band(SEEDS)
    for n in WIDTHS:
        short, long = ([_alternation_terms(n, terms, seed) for seed in range(SEEDS)] for terms in (4, 8))
        ratio, se = _ratio_of_means(short)
        assert ratio + band * se < 1, (n, ratio, se)
        drop, se = _paired_difference(short, long)
        assert drop - band * se > 0, (n, drop, se)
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
    band = _band(TIED_SEEDS)
    for n in WIDTHS:
        runs = [_tied_energies(n, seed) for seed in range(TIED_SEEDS)]
        moments = _wishart_moments(n)
        for i, expected in enumerate(moments):
            mean, se = _mean_se([r[i] for r in runs])
            assert abs(mean - expected) <= band * se, (n, i, mean, se)
        for i in (2, 3):
            ratio, se = _ratio_of_means([(r[i], r[i - 1]) for r in runs])
            assert ratio - band * se > 2, (n, i, ratio, se)
            assert abs(ratio - moments[i] / moments[i - 1]) <= band * se, (n, i, ratio, se)
    # E is the tied matrix: its gradient reads the backward products T^T g
    assert RANDOM_BACKWARD_INDEPENDENCE in derive_for(_tied_graph(), SGD, INIT).param_stated["E"]
