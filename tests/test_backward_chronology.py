"""The transposed-use bounds of the random backward reading (claims.TRANSPOSE_SANDWICH, TRANSPOSE_SANDWICH_LIMIT),
executed through the shipped ops (float64 `torch_ops`, torch autograd): a use's backward product W^T g against its CLT
size s^2 fan_out ms(g) (claims.LINEAR_BACKWARD_RANDOM). No rule reads the bounds (they bound each transposed vector, not
the sums every stored parameter gradient takes: task 129), so the assumption stays stated on every program here.
Calibration, each check at level ``ALPHA``: the ordered program uses exact chi^2 tests and a Laurent-Massart upper
tail under the Gaussian CLT null (weighted chi-squares, each covariance bounded by its trace). The
tied moments and ratios and the alternation's ratio and paired drop are studentized, (stat - truth) / se with se from
the same seeds; their critical values are upper confidence bounds (confidence 1 - ALPHA, an order statistic) on the
(1 - ALPHA) quantiles of that statistic over ``CALIBRATION`` seed batches of an exact reduced model, drawn from a
numpy stream disjoint from the test's torch seeds. Golub-Kahan bidiagonalization from the start vector turns T into
upper bidiagonal B with independent alpha_j ~ chi_{n-j+1} / n^1/2 on the diagonal
and beta_j ~ chi_{n-j} / n^1/2 above it (Dumitriu-Edelman), and every quantity here is B's leading block applied to the
start vector. Tied truths are the Wishart moments (the one-sided "> 2" uses the two-sided quantile); the
alternation's, unknown at finite n, are the model's ratios of means over all its draws, with their own standard
errors carried into the checks: "below 1" is one-sided, the paired drop two-sided against the model's and one-sided
above 0 where the model's is beyond its error.
"""
from __future__ import annotations

import math
from functools import cache

import numpy as np
import pytest
import torch
from scipy.stats import binom, chi2, norm

from tensor_engine import Assumptions, Graph, derive_for, torch_ops
from tensor_engine.assumptions import RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE
from tensor_engine.calculus import ADAM, SGD

WIDTHS = (128, 256, 512)
SEEDS = 8
ALPHA = 1e-3                # level per check
TIED_SEEDS = 64             # one shared input vector: few draws make a noisy standard error
CALIBRATION = 20000         # model seed batches per critical value (an order-statistic upper bound, `_upper_quantile`)
CALIBRATION_SEED = 2026     # the model's numpy stream
INIT = Assumptions(gradient_scale="init")


def _mean_se(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and standard error over the last dim (the seeds)."""
    return values.mean(-1), values.std(-1) / math.sqrt(values.shape[-1])


def _influence(num: torch.Tensor, den: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """mean(num) / mean(den) over the seeds (last dim) and each seed's delta-method influence on it."""
    ratio = num.mean(-1) / den.mean(-1)
    return ratio, (num - ratio[..., None] * den) / den.mean(-1, keepdim=True)


def _upper_quantile(values: torch.Tensor) -> torch.Tensor:
    """An upper confidence bound, at confidence 1 - ALPHA, on the (1 - ALPHA) quantile of ``values`` (last dim, N
    draws): the order statistic X_(k), k - 1 the binomial (1 - ALPHA) quantile of Bin(N, 1 - ALPHA)."""
    k = int(binom.ppf(1 - ALPHA, values.shape[-1], 1 - ALPHA))
    return values.sort(-1).values[..., k]


def _ratio_of_means(num: torch.Tensor, den: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """mean(num) / mean(den) over the seeds and its delta-method standard error."""
    ratio, influence = _influence(num, den)
    return ratio, _mean_se(influence)[1]


def _paired_difference(first: tuple[torch.Tensor, torch.Tensor],
                       second: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """The difference of two ratios of means over the same seeds and its standard error (paired influences)."""
    (a, da), (b, db) = _influence(*first), _influence(*second)
    return a - b, _mean_se(da - db)[1]


def _clt_terms(product: torch.Tensor, g: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """ms(W^T g) and its CLT size s^2 fan_out ms(g) (claims.LINEAR_BACKWARD_RANDOM, k = 1, s^2 = 1 / n), summed over
    the batch (the last two dims)."""
    return product.pow(2).sum((-2, -1)) / n, g.pow(2).sum((-2, -1)) / n


def _gaussian(rows: int, cols: int, gen: torch.Generator) -> torch.Tensor:
    return torch.randn(rows, cols, generator=gen, dtype=torch.float64) / math.sqrt(cols)


def _bidiagonal(n: int, size: int, draws: int, rng: np.random.Generator) -> torch.Tensor:
    """``draws`` leading size x size blocks of B, T = U B V^T (T n x n of N(0, 1/n) entries, V e1 the start
    direction): alpha_j ~ chi_{n-j+1} / n^1/2 on the diagonal, beta_j ~ chi_{n-j} / n^1/2 above it, all independent."""
    j = np.arange(1, size + 1)
    B = torch.zeros(draws, size, size, dtype=torch.float64)
    idx = torch.arange(size)
    B[:, idx, idx] = torch.from_numpy(np.sqrt(rng.chisquare(n - j + 1, (draws, size)) / n))
    B[:, idx[:-1], idx[1:]] = torch.from_numpy(np.sqrt(rng.chisquare(n - j[:-1], (draws, size - 1)) / n))
    return B


def _start(n: int, size: int, draws: int) -> torch.Tensor:
    """The all-ones start vector in B's coordinates: |1| e1."""
    start = torch.zeros(draws, 1, size, dtype=torch.float64)
    start[..., 0] = math.sqrt(n)
    return start


BATCH = 16                  # the forward inputs: rank r = BATCH
HEADS = {"identity": lambda pre: torch_ops.act(pre, "identity"), "tanh": lambda pre: torch_ops.act(pre, "tanh"),
         "y^65": lambda pre: pre.pow(65)}


def _backward_terms(n: int, rho: int, head: str, seed: int) -> dict[str, float]:
    """At W's use in E e -> W (rho n x n) -> head -> loss |.|^2 / 2: ms(W^T g) (``total``), its CLT size (``clt``), its
    parts outside and inside the span of the forward inputs X (``gaussian``, ``zdot``), |W U|_op^2 (U an orthonormal
    basis of span X), n |Q^T W P_X^perp|_F^2 (``white``, Q an orthonormal basis of g's row space) and the first input's
    n |W^T g_1|^2 / |g_1|^2 (``first``)."""
    gen = torch.Generator().manual_seed(seed)
    E, W = torch.randn(n, BATCH, generator=gen, dtype=torch.float64), _gaussian(rho * n, n, gen)
    x = torch_ops.linear(torch.eye(BATCH, dtype=torch.float64), E, 1, 1).requires_grad_()
    pre = torch_ops.linear(x, W, 1, 1)
    pre.retain_grad()
    HEADS[head](pre).pow(2).sum().div(2).backward()
    back, g = x.grad, pre.grad
    total, clt = _clt_terms(back, g, n)
    U = torch.linalg.qr(E).Q                                    # n x r
    inside = back @ U @ U.T
    R = torch.linalg.qr(g.T).R                                  # g = R^T Q^T
    white = torch.linalg.solve_triangular(R.T, back - inside, upper=False)     # Q^T W P_X^perp
    return {"total": float(total), "clt": float(clt), "zdot": float(inside.pow(2).sum() / n),
            "gaussian": float((back - inside).pow(2).sum() / n), "op": float(torch.linalg.matrix_norm(W @ U, 2) ** 2),
            "white": float(n * white.pow(2).sum()), "first": float(n * back[0].pow(2).sum() / g[0].pow(2).sum())}


def _chi2_holds(statistic: float, dof: int) -> bool:
    """Two-sided chi^2 test at level ALPHA."""
    return chi2.ppf(ALPHA / 2, dof) <= statistic <= chi2.ppf(1 - ALPHA / 2, dof)


def _check_ordered(n: int, rho: int, head: str) -> list[dict[str, float]]:
    """Per seed, exactly: total = gaussian + zdot, zdot <= |W U|_op^2 clt; over the seeds the exact chi^2 law of
    ``white`` (BATCH (n - r) degrees per seed)."""
    runs = [_backward_terms(n, rho, head, seed) for seed in range(SEEDS)]
    for run in runs:            # up to round-off
        assert run["total"] == pytest.approx(run["gaussian"] + run["zdot"], rel=1e-10), (n, run)
        assert run["gaussian"] <= run["total"] * (1 + 1e-12), (n, run)
        assert run["zdot"] <= run["op"] * run["clt"] * (1 + 1e-12), (n, run)
    white = sum(run["white"] for run in runs)
    assert _chi2_holds(white, SEEDS * BATCH * (n - BATCH)), (n, white)
    return runs


def _ordered_graph(act: str, rho: int) -> Graph:
    """The graph `_backward_terms` executes; its loss is `Graph.loss`'s, not the quadratic one."""
    g = Graph()
    vocab, n, m = g.dim("vocab"), g.dim("n", width=1), g.dim("m", width=1, base_size=rho)
    g.loss(g.act(g.linear(g.linear(g.input("tok", vocab), n, "E"), m, "W"), act, "h"))
    return g


@pytest.mark.parametrize("gradient_scale", ["init", "training"])
@pytest.mark.parametrize("optimizer", [ADAM, SGD])
def test_cross_scale_readers_state_both_backward_readings(gradient_scale, optimizer):
    """Damping reads INIT even under Adam; onset reads INIT at step one and TRAINING thereafter and at steady state."""
    from tensor_engine.onset import orders
    from tensor_engine.step_damping import damping

    d = derive_for(_ordered_graph("tanh", 2), optimizer, Assumptions(gradient_scale=gradient_scale))
    assert RANDOM_BACKWARD_INDEPENDENCE in damping(d, optimizer).derivation.stated
    stated = orders(d, optimizer).stated
    assert RANDOM_BACKWARD_INDEPENDENCE in stated
    assert TRAINED_RANDOM_BACKWARD_INDEPENDENCE in stated


@pytest.mark.parametrize("gradient_scale", ["init", "training"])
def test_peak_comparisons_state_the_other_backward_reading(gradient_scale):
    """SGD's peak comparison reads E's gradient at both scales and attributes both readings to E alone."""
    d = derive_for(_ordered_graph("tanh", 2), SGD, Assumptions(gradient_scale=gradient_scale))
    for regime in (RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE):
        assert regime in d.stated
        assert {name for name, stated in d.param_stated.items() if regime in stated} == {"E"}


@pytest.mark.parametrize("act, rho", [("identity", 2), ("tanh", 2), ("tanh", 1)])
def test_an_ordered_program_lies_in_the_sandwich(act, rho):
    """Exact conditioning on the forward outputs Y = W X (g depends on W through W U only): W P_X^perp is independent of
    g, so outside span X, Q^T W P_X^perp has iid N(0, 1/n) entries given g (Q an orthonormal basis of g's row space):
    n |.|_F^2 is chi^2 with BATCH (n - r) degrees per seed, the floor (n - r) / n of the ratio. Inside span X the Z-dot
    part is only checked against its per-seed bound |W U|_op^2 |g|^2; no finite-width upper band is derived, the upper
    end 1 + rho is the limit (P39). Identity: n |W^T W x|^2 / |W x|^2 is chi^2_{m + n - 1} exactly (W x / |x| and
    W P_x^perp independent), mean 1 + rho - 1/n: the upper end is attained. E's stored gradient sums these vectors, so
    the engine states the reading at init, and its trained reading at training scale."""
    for n in WIDTHS:
        runs = _check_ordered(n, rho, act)
        # Gaussian CLT null: weighted chi-squares with n columns; bound each seed's covariance by its trace.
        weights = np.array([run["clt"] for run in runs])
        ratio = sum(run["total"] for run in runs) / weights.sum()
        weights /= weights.sum()
        u = math.log(1 / ALPHA)
        clt_upper = 1 + 2 * math.sqrt(u * float(weights @ weights) / n) + 2 * u * weights.max() / n
        assert ratio > clt_upper, (n, rho, act, ratio, clt_upper)
        if act == "identity":
            first = sum(run["first"] for run in runs)
            assert _chi2_holds(first, SEEDS * (rho * n + n - 1)), (n, first)
    # W^T g is the backward signal E's gradient reads (W's own gradient does not use it)
    at_init = derive_for(_ordered_graph(act, rho), SGD, INIT).param_stated["E"]
    assert RANDOM_BACKWARD_INDEPENDENCE in at_init
    assert TRAINED_RANDOM_BACKWARD_INDEPENDENCE in derive_for(_ordered_graph(act, rho), SGD).param_stated["E"]


def test_the_gaussian_part_is_exact_whatever_the_loss_gradient():
    """h = y^65 under the quadratic loss (g = 65 y^129, m = n): the expected-energy ratio is 1 + 258/n (Stein, plus
    3e-37 at n = 128), so a band on E |W U|_op^2 does not bound it (3.016 against 2.715 at n = 128); the conditional
    chi^2 law outside span X, which only conditioning carries, still holds exactly."""
    for n in WIDTHS:
        _check_ordered(n, 1, "y^65")


def _alternation(forward, backward, start: torch.Tensor, terms: int) -> tuple[torch.Tensor, torch.Tensor]:
    """P39's alternating construction: xi_j = T eta_{j-1} - xi_{j-1}, eta_j = T^T xi_j - eta_{j-1} (eta_{-1} the start,
    xi_{-1} = 0), X = sum_j (-1)^j xi_j; returns T^T X and X."""
    xi, eta, x = torch.zeros_like(start), start, torch.zeros_like(start)
    for j in range(terms):
        xi = forward(eta) - xi
        eta = backward(xi) - eta
        x = x + (-1) ** j * xi
    return backward(x), x


def _alternation_terms(n: int, terms: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`_alternation` from the all-ones start through `torch_ops.linear`: T^T X against its CLT size (2 / terms in the
    limit)."""
    W = _gaussian(n, n, torch.Generator().manual_seed(seed))
    start = torch.ones(1, n, dtype=torch.float64)
    return _clt_terms(*_alternation(lambda v: torch_ops.linear(v, W, 1, 1),
                                    lambda v: torch_ops.linear(v, W, 1, 1, transpose=True), start, terms), n)


def _alternation_runs(n: int, terms: int, seeds: range) -> tuple[torch.Tensor, torch.Tensor]:
    return tuple(torch.stack(v) for v in zip(*(_alternation_terms(n, terms, seed) for seed in seeds)))


@cache
def _alternation_model(n: int) -> tuple[float, float, float, float]:
    """From CALIBRATION batches of SEEDS model draws (block size terms + 2 is all 8 terms reach): the paired drop 4 -> 8
    over all draws (the reference), its standard error, and upper confidence bounds (`_upper_quantile`) on the
    (1 - ALPHA) quantiles of (truth - ratio) / se at 4 terms and of |drop - truth| / se. The 4-term reference (its
    ratio of means over all draws) is raised by its own error band, so the "below 1" cutoff is not lowered by it."""
    B = _bidiagonal(n, 10, CALIBRATION * SEEDS, np.random.default_rng((CALIBRATION_SEED, n)))
    start = _start(n, 10, CALIBRATION * SEEDS)
    short, long = ([t.reshape(CALIBRATION, SEEDS) for t in _clt_terms(
        *_alternation(lambda v: v @ B.mT, lambda v: v @ B, start, terms), n)] for terms in (4, 8))
    z = norm.ppf(1 - ALPHA / 2)
    truth, truth_se = _ratio_of_means(*(t.flatten() for t in short))
    drop_truth, drop_truth_se = _paired_difference(*(tuple(t.flatten() for t in pair) for pair in (short, long)))
    ratio, se = _ratio_of_means(*short)
    drop, drop_se = _paired_difference(short, long)
    return (float(drop_truth), float(drop_truth_se), float(_upper_quantile((truth + z * truth_se - ratio) / se)),
            float(_upper_quantile(((drop - drop_truth).abs() + z * drop_truth_se) / drop_se)))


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
    """Out of order the ratio of seed means falls below the ordered lower end 1 (limit 2 / terms, P39; its finite-n
    value is not derived, so one-sided). Both lengths use the same seeds, so their difference has the paired standard
    error; it matches the exact model's at every width, and is asserted positive where the model's is (from n = 256
    here; at n = 128 eight alternations amplify the finite-width corrections above the 4-term ratio)."""
    for n in WIDTHS:
        short, long = (_alternation_runs(n, terms, range(SEEDS)) for terms in (4, 8))
        drop_truth, drop_truth_se, below, spread = _alternation_model(n)
        tolerance = norm.ppf(1 - ALPHA / 2) * drop_truth_se          # the reference's own error
        ratio, se = _ratio_of_means(*short)
        assert ratio + below * se < 1, (n, ratio, se, below)
        drop, se = _paired_difference(short, long)
        assert abs(drop - drop_truth) <= spread * se + tolerance, (n, drop, se, drop_truth, spread)
        if drop_truth - tolerance > 0:
            assert drop - spread * se > 0, (n, drop, se, spread)
    # W's backward products reach E's gradient, so E's coefficients carry the reading
    assert RANDOM_BACKWARD_INDEPENDENCE in derive_for(_alternating(), SGD, INIT).param_stated["E"]


def _wishart_moments(n: int) -> torch.Tensor:
    """E tr A^k / n, k = 1..4, A = T^T T with T square n x n of N(0, 1/n) entries (real Wishart moments; Catalan
    1, 2, 5, 14 in the limit)."""
    return torch.tensor([1.0, 2 + 1 / n, 5 + 6 / n + 4 / n ** 2, 14 + 29 / n + 42 / n ** 2 + 20 / n ** 3],
                        dtype=torch.float64)


def _tied_energies(n: int, seed: int) -> torch.Tensor:
    """P51 6.1: a tied embedding T and unembedding T^T on x = 1, loss |T^T T x|^2 / 2; the forward T, T^T then reverse
    mode's T, T^T. Mean squares of the four products, x^T A^k x / n for k = 1..4: expectation `_wishart_moments` by
    rotation invariance."""
    W = _gaussian(n, n, torch.Generator().manual_seed(seed))
    x = torch.ones(1, n, dtype=torch.float64, requires_grad=True)
    h = torch_ops.linear(x, W, 1, 1)
    h.retain_grad()
    out = torch_ops.linear(h, W, 1, 1, transpose=True)
    out.pow(2).sum().div(2).backward()      # out's gradient is out; h's is T out; x's is T^T (T out)
    return torch.stack([v.detach().pow(2).mean() for v in (h, out, h.grad, x.grad)])


def _tied_studentized(energies: torch.Tensor, n: int) -> torch.Tensor:
    """(stat - truth) / se over the seeds (last dim) of ``energies`` (4, ..., seeds): the four moment means, then the
    ratios of means k = 3 over 2 and 4 over 3."""
    moments = _wishart_moments(n)
    out = [(mean - expected) / se for (mean, se), expected in zip(map(_mean_se, energies), moments)]
    for i in (2, 3):
        ratio, se = _ratio_of_means(energies[i], energies[i - 1])
        out.append((ratio - moments[i] / moments[i - 1]) / se)
    return torch.stack(out)


@cache
def _tied_critical(n: int) -> torch.Tensor:
    """Upper confidence bounds on the (1 - ALPHA) quantiles of |`_tied_studentized`| over CALIBRATION batches of
    TIED_SEEDS model draws (x = |1| e1; the four products reach B's 3 x 3 block)."""
    B = _bidiagonal(n, 3, CALIBRATION * TIED_SEEDS, np.random.default_rng((CALIBRATION_SEED, n)))
    h = _start(n, 3, CALIBRATION * TIED_SEEDS) @ B.mT
    out = h @ B
    h_grad = out @ B.mT
    products = (h, out, h_grad, h_grad @ B)
    energies = torch.stack([v.pow(2).sum((-2, -1)).reshape(CALIBRATION, TIED_SEEDS) / n for v in products])
    return _upper_quantile(_tied_studentized(energies, n).abs())


def _tied_graph() -> Graph:
    g = Graph()
    vocab, n = g.dim("vocab", width=1), g.dim("n", width=1)
    g.loss(g.linear(g.linear(g.input("tok", vocab), n, "E"), vocab, "U", shared="E", parameter_transpose=True))
    return g


def test_a_tied_embedding_breaks_the_sandwich_and_stays_stated():
    """Chronology T, T^T, T, T^T: the backward products are 5/2 and 14/5 of their CLT sizes in the limit (ratios of the
    finite-width moments here), above the ordered upper end 1 + rho = 2 (a forward use after a transposed one)."""
    for n in WIDTHS:
        energies = torch.stack([_tied_energies(n, seed) for seed in range(TIED_SEEDS)]).T
        critical = _tied_critical(n)
        assert (_tied_studentized(energies, n).abs() <= critical).all(), (n, _tied_studentized(energies, n), critical)
        for i, c in zip((2, 3), critical[4:]):
            ratio, se = _ratio_of_means(energies[i], energies[i - 1])
            assert ratio - c * se > 2, (n, i, ratio, se, c)
    # E is the tied matrix: its gradient reads the backward products T^T g
    assert RANDOM_BACKWARD_INDEPENDENCE in derive_for(_tied_graph(), SGD, INIT).param_stated["E"]


def test_the_paired_standard_error_is_the_paired_influences():
    """Strongly correlated pairs: the paired SE is the SE of the per-seed difference of influences (taken here as the
    numerical derivative of the ratio of weighted means in each seed's weight), far below hypot of the two SEs."""
    gen = torch.Generator().manual_seed(0)
    level = torch.rand(32, generator=gen, dtype=torch.float64) * 10 + 1
    den = 1 + torch.rand(32, generator=gen, dtype=torch.float64)
    first = (level * den, den)
    second = (level * den + 0.01 * torch.randn(32, generator=gen, dtype=torch.float64), den)
    step = 1e-6

    def numerical(num, d):
        def ratio(weights):
            return (weights * num).sum() / (weights * d).sum()
        flat = torch.full((32,), 1 / 32, dtype=torch.float64)
        return torch.stack([(ratio(flat + step * (torch.eye(32, dtype=torch.float64)[i] - flat)) - ratio(flat)) / step
                            for i in range(32)])

    paired = numerical(*first) - numerical(*second)
    expected = paired.std() / math.sqrt(32)
    _, se = _paired_difference(first, second)
    assert float(se) == pytest.approx(float(expected), rel=1e-4)
    unpaired = math.hypot(float(_ratio_of_means(*first)[1]), float(_ratio_of_means(*second)[1]))
    assert float(se) < unpaired / 20, (float(se), unpaired)
