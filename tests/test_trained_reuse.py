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


def _in_inverse_width(values: dict[int, Fraction]) -> tuple[Fraction, ...]:
    """(a, b, c) with a + b/n + c/n^2 through the three points: each energy is a polynomial of degree <= 2 in 1/n (the
    Wishart moments E tr(B^k) / n, B = W W^T, of degree k - 1, k <= 3)."""
    rows = [[Fraction(1), Fraction(1, n), Fraction(1, n * n), values[n]] for n in sorted(values)]
    for i in range(3):
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for j in range(3):
            if j != i:
                rows[j] = [a - rows[j][i] * b for a, b in zip(rows[j], rows[i])]
    return tuple(row[3] for row in rows)


def test_training_reuse_breaks_the_ordered_constant_the_engine_reads_through_random_backward_independence():
    """P48 6.4 through the shipped linear op: a fresh input keeps E ms(W x) = ms(x), but after one SGD step on the
    frozen W the ratio's limit is 2/5. The engine reads exactly this graph's backward W^T g with the stated random
    backward independence, whose statement scopes its proof to one unrolled pass at init."""
    trained, reused, fresh = {}, {}, {}
    for n in (1, 2, 3):
        values = _energies(n)
        exact = [Fraction(v).limit_denominator(10 ** 4) for v in values]
        assert all(abs(float(e) - v) < 1e-12 for e, v in zip(exact, values))
        trained[n], reused[n], fresh[n] = exact
    assert (trained[2], reused[2]) == (Fraction(11, 18), Fraction(1, 3))       # the referee's n = 2 check
    assert _in_inverse_width(fresh) == (1, 0, 0)
    assert _in_inverse_width(trained) == (Fraction(5, 9), Fraction(1, 9), 0)
    assert _in_inverse_width(reused) == (Fraction(2, 9), 0, Fraction(4, 9))
    assert _in_inverse_width(reused)[0] / _in_inverse_width(trained)[0] == Fraction(2, 5)

    g = Graph()
    x = g.linear(g.input("i", g.dim("one", width=0)), g.dim("n", width=1), "X")
    g.loss(g.linear(x, x.dims[-1], "W"))
    g.freeze("W")
    d = derive_for(g, SGD)
    assert {name for name, found in d.param_stated.items() if RANDOM_BACKWARD_INDEPENDENCE in found} == {"X"}
    assert "the unrolled program uses the matrix at most once forward, then at most once transposed" in (
        RANDOM_BACKWARD_INDEPENDENCE.statement)
