"""`tp.kappa`'s nested Richardson over V/2, V, 2V (`_nested`, `_extrapolated`) and the nested draws it reads
(`LimitModel(drawn=)`, `gaussian.Draws`).

The toy is P126 §7's exact discrete-seed particle system (referee `persistent_particles.py` Part 1): V particles, each
an i.i.d. seed among K = 3 atoms of law w, carried through depth 3 of persistent nonlinear dynamics that read only the
empirical law; Q_V = U(empirical law), its expectation exact over the multinomial counts. Its particles are drawn as
`LimitModel` draws them (`Draws.leading` of one draw at 2V per replica), against independent draws per width.
"""
import math

import numpy as np
import pytest
import torch
from scipy import special

from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.tp import kappa
from tensor_engine.tp.gaussian import Draws
from tensor_engine.tp.program import GrownMatrix, LimitModel
from tensor_engine.tp.tape import Node

from .test_tp_kappa import MLP_BASE, mlp

Z = 4.0
ATOMS = 0.8 * np.array([[1.0, 0.7, -0.5, 0.4], [-0.8, 0.3, 0.9, -0.6], [0.5, -1.0, 0.2, 0.8]])
LAW = np.array([0.5, 0.3, 0.2])


def toy(w: np.ndarray) -> np.ndarray:
    """U(w) for empirical laws w (..., 3): P126 §7's persistent dynamics, analytic in w."""
    x = np.broadcast_to(ATOMS[:, 0], w.shape).astype(float)
    for layer in range(3):
        m0, m1 = (w * x).sum(-1, keepdims=True), (w * x * x).sum(-1, keepdims=True)
        x = x + 0.3 * np.tanh(x * m1 - m0) + 0.2 * ATOMS[:, layer + 1] * np.sqrt(1 + m1)
    m0, m1 = (w * x).sum(-1), (w * x * x).sum(-1)
    return np.log(1 + m1) + 0.5 * np.sin(2 * m0)


def exact(v: int) -> float:
    """E Q_v over the multinomial counts of v seeds."""
    a = np.arange(v + 1)
    c0, c1 = np.meshgrid(a, a, indexing="ij")
    keep = c0 + c1 <= v
    counts = np.stack([c0[keep], c1[keep], v - c0[keep] - c1[keep]], 1)
    log_p = special.gammaln(v + 1) - special.gammaln(counts + 1).sum(1) + (counts * np.log(LAW)).sum(1)
    return float((np.exp(log_p) * toy(counts / v)).sum())


def r3(q) -> float:
    return float(kappa._nested(lambda m, i: m[i])(torch.as_tensor(q, dtype=torch.float64)))


def replicas(v: int, count: int, nested: bool) -> np.ndarray:
    """(count, 3): Q at V/2, V, 2V per replica, the seeds' uniforms read through `Draws` (nested: each width the
    leading block of one draw at 2V, as `LimitModel` reads them; else an independent draw per width)."""
    cuts = np.cumsum(LAW)[:-1]
    out = np.empty((count, 3))
    for r in range(count):
        for i, n in enumerate((v // 2, v, 2 * v)):
            gen = torch.Generator().manual_seed(r if nested else 3 * r + i + 10 ** 6)
            u = Draws((n,), (2 * v,)).leading(lambda top: torch.rand(top, generator=gen, dtype=torch.float64))
            seeds = np.searchsorted(cuts, u.numpy())
            out[r, i] = toy(np.bincount(seeds, minlength=3) / n)
    return out


def test_nested_widths_keep_each_law_and_cut_the_extrapolations_variance():
    """At V = 16 (V/2 = 8 particles), 4000 replicas: nested and independent widths both give R3 unbiased for its exact
    expectation (each width exact in law), and nesting cuts R3's variance by more than half (P126 referee: x4-5.6)."""
    reference = r3([exact(n) for n in (8, 16, 32)])
    variances = []
    for nested in (True, False):
        values = np.array([r3(q) for q in replicas(16, 4000, nested)])
        se = values.std(ddof=1) / math.sqrt(len(values))
        assert abs(values.mean() - reference) <= Z * se, (nested, values.mean(), se, reference)
        variances.append(values.var(ddof=1))
    assert variances[0] < variances[1] / 2, variances


def test_the_nested_extrapolation_leaves_a_v3_bias_within_the_stated_remainder():
    """Exact expectations at V = 16, 32 (V/2 >= 8): R3's bias falls like V^-3 (ratio within 2^(3 +- 1/2)), far below
    the 2V value's, and within `_extrapolated`'s stated remainder |c2| / (4 V^2) (`KAPPA_PARTICLE_BIAS`); the
    limit U(w) is the toy's own."""
    limit = float(toy(LAW))
    biases, remainders, top = [], [], []
    for v in (16, 32):
        q = torch.tensor([[exact(n) for n in (v // 2, v, 2 * v)]] * 2, dtype=torch.float64)
        value, _, _, remainder = kappa._extrapolated(q, lambda m, i: m[i], Z)
        biases.append(value - limit)
        remainders.append(remainder)
        top.append(exact(2 * v) - limit)
    assert 2 ** 2.5 < biases[0] / biases[1] < 2 ** 3.5, biases
    assert all(abs(b) < abs(t) / 50 for b, t in zip(biases, top)), (biases, top)
    assert all(abs(b) <= r for b, r in zip(biases, remainders)), (biases, remainders)


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_a_run_reads_the_leading_block_of_the_draw_at_its_drawn_width(optimizer):
    """The MLP at virtual 4 drawn at 8 against the run at virtual 8: every explicit parameter's init is the leading
    block of the wider run's, every growing matrix's next noise draw is its leading rows (each side), and Adam's
    coordinate sample is the wider run's order restricted to its own particles."""
    graph = mlp()
    derivation = derive_for(graph, optimizer)
    rules = parameterize(derivation, optimizer)
    runs = [LimitModel(graph, derivation, rules, optimizer, dict(MLP_BASE), virtual=v, drawn=8, seed=5, sample=10 ** 6)
            for v in (4, 8)]
    small, wide = (run.params for run in runs)
    for key, node in small.items():
        if isinstance(node, Node) and node.value.terms:
            block = tuple(slice(0, s) for s in node.shape)
            for e, term in node.value.terms.items():
                assert torch.equal(term.coef, wide[key].value.terms[e].coef[block]), key
    matrices = [key for key, m in small.items() if isinstance(m, GrownMatrix)]
    assert matrices
    for key in matrices:
        for side in (0, 1):
            draws = [torch.Generator().set_state(p[key].gen.get_state()) for p in (small, wide)]
            noise = [p[key].draws[side].normal(3, gen, torch.float64) for p, gen in zip((small, wide), draws)]
            assert noise[0].shape[0] < noise[1].shape[0]
            assert torch.equal(noise[0], noise[1][:noise[0].shape[0]]), key
        if optimizer is ADAM:
            own = [p[key].own for p in (small, wide)]
            for side, n in (("cols", own[0].c_in), ("rows", own[0].c_out)):
                order = getattr(own[1], side)
                assert torch.equal(getattr(own[0], side), order[order < n]), (key, side)
