"""P48 6.4: the ordered transposed-use constants do not survive training reuse of a frozen random matrix."""
from fractions import Fraction

import numpy as np
import torch

from tensor_engine import SGD, Graph, derive_for
from tensor_engine import torch_ops as ops
from tensor_engine.assumptions import RANDOM_BACKWARD_INDEPENDENCE


def _energies(n: int) -> tuple[float, float, float]:
    """E ms(x_1), E ms(W x_1) and E ms(W 1) for W_ij ~ N(0, 1/n), x_1 one SGD step (lr 1/3) on |W x|^2 / 2 from
    x = 1, through the executed linear op and autograd. Exact up to rounding: every entry has degree <= 6, which the
    4-node Gauss-Hermite rule integrates exactly."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(4)
    weights = weights / weights.sum()
    grids = np.meshgrid(*[np.arange(4)] * (n * n), indexing="ij")
    index = np.stack([g.ravel() for g in grids], axis=1)
    entries = torch.tensor(nodes[index] / np.sqrt(n)).reshape(-1, n, n)
    mass = torch.tensor(np.prod(weights[index], axis=1))

    def one(w):
        x = torch.ones(n, dtype=torch.float64)
        loss = lambda v: (ops.linear(v, w, 1, 1) ** 2).sum() / 2
        x1 = x - torch.func.grad(loss)(x) / 3
        return (x1 ** 2).mean(), (ops.linear(x1, w, 1, 1) ** 2).mean(), (ops.linear(x, w, 1, 1) ** 2).mean()

    return tuple(float((mass * e).sum()) for e in torch.func.vmap(one)(entries))


def _pairings(items: tuple[int, ...]):
    if not items:
        yield ()
        return
    for i in range(1, len(items)):
        for rest in _pairings(items[1:i] + items[i + 1:]):
            yield ((items[0], items[i]),) + rest


def _wishart_exponents(k: int) -> list[int]:
    """The power of n each pairing of tr(B^k) / n contributes, B = W^T W, W_ij ~ N(0, 1/n) n x n, by Wick: tr B^k = sum W[a_t, b_t] W[a_t, b_{t+1}]
    over t < k; a pairing of the 2k entries identifies their row and column indices (union-find) and contributes
    n^(row classes + column classes - k - 1). No fitted coefficients."""
    exponents = []
    for pairing in _pairings(tuple(range(2 * k))):
        rows, cols = list(range(k)), list(range(k))

        def find(parent, i):
            while parent[i] != i:
                i = parent[i]
            return i

        for p, q in pairing:
            (ap, bp), (aq, bq) = (p // 2, (p // 2 + p % 2) % k), (q // 2, (q // 2 + q % 2) % k)
            rows[find(rows, ap)] = find(rows, aq)
            cols[find(cols, bp)] = find(cols, bq)
        classes = len({find(rows, i) for i in range(k)}) + len({find(cols, i) for i in range(k)})
        exponents.append(classes - k - 1)
    return exponents


def _wishart_moment(k: int, n: int) -> Fraction:
    return sum((Fraction(n) ** e for e in _wishart_exponents(k)), Fraction(0))


def _closed_forms(n: int) -> tuple[Fraction, Fraction, Fraction]:
    """E ms(x_1), E ms(W x_1), E ms(W 1) for x_1 = (I - B/3) 1: W's right-orthogonal invariance gives
    E 1^T B^k 1 / n = mu_k, so the energies are 1 - 2 mu_1 / 3 + mu_2 / 9, mu_1 - 2 mu_2 / 3 + mu_3 / 9 and mu_1."""
    mu = {k: _wishart_moment(k, n) for k in (1, 2, 3)}
    return 1 - Fraction(2, 3) * mu[1] + mu[2] / 9, mu[1] - Fraction(2, 3) * mu[2] + mu[3] / 9, mu[1]


def test_training_reuse_breaks_the_ordered_constant_the_engine_reads_through_random_backward_independence():
    """P48 6.4 through the shipped linear op: a fresh input keeps E ms(W x) = ms(x), but after one SGD step on the
    frozen W the ratio's limit is 2/5. The engine reads exactly this graph's backward W^T g with the stated random
    backward independence, whose statement scopes its proof to one unrolled pass at init."""
    assert [_wishart_moment(k, 2) for k in (1, 2, 3)] == [1, Fraction(5, 2), 9]    # 2 + 1/n, 5 + 6/n + 4/n^2 at n = 2
    for n in (1, 2, 3):
        for exact, value in zip(_closed_forms(n), _energies(n)):
            assert abs(float(exact) - value) < 1e-12
    trained, reused, fresh = _closed_forms(2)
    assert (trained, reused, fresh) == (Fraction(11, 18), Fraction(1, 3), 1)       # the referee's n = 2 check
    limit = [Fraction(sum(e == 0 for e in _wishart_exponents(k))) for k in (1, 2, 3)]   # leading counts 1, 2, 5
    assert limit == [1, 2, 5]
    assert all(e <= 0 for k in (1, 2, 3) for e in _wishart_exponents(k))
    mu1, mu2, mu3 = limit
    assert (1 - 2 * mu1 / 3 + mu2 / 9, mu1 - 2 * mu2 / 3 + mu3 / 9) == (Fraction(5, 9), Fraction(2, 9))
    assert Fraction(2, 9) / Fraction(5, 9) == Fraction(2, 5)

    g = Graph()
    x = g.linear(g.input("i", g.dim("one", width=0)), g.dim("n", width=1), "X")
    g.loss(g.linear(x, x.dims[-1], "W"))
    g.freeze("W")
    d = derive_for(g, SGD)
    assert {name for name, found in d.param_stated.items() if RANDOM_BACKWARD_INDEPENDENCE in found} == {"X"}
    assert "at most once forward, then at most once transposed" in RANDOM_BACKWARD_INDEPENDENCE.statement  # pin: P48 6.4 scope
