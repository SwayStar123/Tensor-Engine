"""Numerical check of the TP limit (LimitModel) on a rectangular NETSOR-transpose program, against Monte Carlo of
the finite-width GraphModel (engine init std and multipliers). Not a Lean proof.

Program: z0 = A x, z1 = B tanh(z0+1), z2 = Bᵀ tanh(z1), z3 = Aᵀ tanh(z2), z4 = A tanh(z3), with A: F->T, B: T->H,
base sizes F=2, T=3, H=1. Statistics: mean over coordinates of tanh(z_k), k=0..4.

Both sides have an O(1/size) bias, the finite network in its width n and the limit in its particles (in-sample
conditioning): the Richardson extrapolation 2 m(2s) - m(s) cancels it on each side, leaving O(1/s^2).
Tolerance (fixed before sampling), per statistic: Z * sqrt(se_limit² + se_finite²), the standard errors of the two
extrapolated means over independent seeds / draws, Z the two-sided normal quantile at false-failure rate 1e-4 per
statistic (Bonferroni over the five). The wrong-ratio limit (F, T swapped to 3, 2) must exceed the same tolerance on
z2, z3 and z4, the statistics read after the transposes (z0, z1 depend on the ratio only through the ratio-free A x0).
"""
from __future__ import annotations

from statistics import NormalDist

import pytest
import torch

from tensor_engine import Graph, SGD, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.program import LimitModel

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({"test_tp_limit_matches_finite_width_on_transpose_reuse"})

pytestmark = pytest.mark.usefixtures("one_thread")

N, DRAWS, SEEDS, VIRTUAL = 128, 600, 64, 200
Z = NormalDist().inv_cdf(1 - 1e-4 / 2)
BASE = {"F": 2, "T": 3, "H": 1, "scalar": 1, "classes": 2}
NAMES = ("A", "B", "Bt", "At", "A2")
TOKENS = torch.zeros(1, 1, dtype=torch.long)
INPUTS = {"x": 0.7 * torch.ones(1, 1, 1, dtype=torch.float64), "one": torch.ones(1, 1, 1, dtype=torch.float64)}


def _program():
    g = Graph()
    f, t, h = g.dim("F", width=1), g.dim("T", width=1), g.dim("H", width=1)
    scalar, classes = g.dim("scalar"), g.dim("classes")
    x0 = g.expand(g.input("x", scalar, encoding="dense"), (f,), "x0", new=())
    z0 = g.linear(x0, t, "A")
    pre = g.add(z0, g.expand(g.input("one", scalar, encoding="dense"), (t,), "oneT", new=()), "pre")
    z1 = g.linear(g.act(pre, "tanh", name="t0"), h, "B")
    z2 = g.linear(g.act(z1, "tanh", name="t1"), t, "Bt", shared="B")
    z3 = g.linear(g.act(z2, "tanh", name="t2"), f, "At", shared="A")
    z4 = g.linear(g.act(z3, "tanh", name="t3"), t, "A2", shared="A")
    g.loss(g.linear(z4, classes, "readout"))
    derivation = derive_for(g, SGD)
    return g, derivation, parameterize(derivation, SGD)


def _limit(program, base, virtual):
    graph, derivation, rules = program
    rows = []
    for seed in range(SEEDS):
        values = LimitModel(graph, derivation, rules, SGD, base, virtual=virtual, sample=16, seed=seed).forward(
            TOKENS, inputs=INPUTS)
        rows.append([torch.tanh(values[(k, 0)].value.coef(0)).mean().item() for k in NAMES])
    return torch.tensor(rows, dtype=torch.float64)


def _finite(program, n):
    graph, derivation, rules = program
    rows = []
    for seed in range(DRAWS):
        torch.manual_seed(seed)
        model = GraphModel(graph, derivation, rules, Shape(BASE, {"width": n}, {})).double()
        with torch.no_grad():
            _, recorded = model(TOKENS, inputs=INPUTS, record=True)
        rows.append([torch.tanh(recorded[k][0]).mean().item() for k in NAMES])
    return torch.tensor(rows, dtype=torch.float64)


def _extrapolated(run, size):
    """Per statistic: (2 m(2 size) - m(size), its variance), m the mean of `run`'s rows."""
    small, large = run(size), run(2 * size)
    return 2 * large.mean(0) - small.mean(0), 4 * large.var(0) / len(large) + small.var(0) / len(small)


def _tolerance(limit_var, finite_var):
    return Z * (limit_var + finite_var).sqrt()


def test_tp_limit_matches_finite_width_on_transpose_reuse():
    program = _program()
    finite, finite_var = _extrapolated(lambda n: _finite(program, n), N)
    limit, limit_var = _extrapolated(lambda v: _limit(program, BASE, v), VIRTUAL)
    tolerance = _tolerance(limit_var, finite_var)
    difference = (limit - finite).abs()
    assert (difference <= tolerance).all(), (difference, tolerance)

    wrong, wrong_var = _extrapolated(lambda v: _limit(program, {**BASE, "F": 3, "T": 2}, v), VIRTUAL)
    wrong_difference, wrong_tolerance = (wrong - finite).abs(), _tolerance(wrong_var, finite_var)
    assert (wrong_difference[2:] > wrong_tolerance[2:]).all(), (wrong_difference, wrong_tolerance)


def test_real_base_sizes_scale_out():
    """Halving every growing base and doubling virtual keeps the particles and the ratios, so the limit is the same
    draw: integer and real base sizes mixed (F = 1, T = 1.5, H = 0.5) against the integer run."""
    graph, derivation, rules = _program()

    def run(base, virtual):
        model = LimitModel(graph, derivation, rules, SGD, base, virtual=virtual, sample=16)
        values = model.forward(TOKENS, inputs=INPUTS)
        return [values[(k, 0)].value.coef(0) for k in NAMES]
    for a, b in zip(run(BASE, VIRTUAL), run({**BASE, "F": 1, "T": 1.5, "H": 0.5}, 2 * VIRTUAL)):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("base", [{"F": 0.0}, {"F": -1.0}, {"F": 1e-4}, {"scalar": 1.5}, {"scalar": 1.0},
                                  {"classes": True}])
def test_layout_rejects_base_sizes_without_particles_or_fractional_fixed_sizes(base):
    graph, derivation, rules = _program()
    with pytest.raises(ValueError, match="base size"):
        LimitModel(graph, derivation, rules, SGD, {**BASE, **base}, virtual=VIRTUAL)
