"""Numerical check of the TP limit (LimitModel) on a rectangular NETSOR-transpose program, against Monte Carlo of
the finite-width GraphModel (engine init std and multipliers). Not a Lean proof.

Program: z0 = A x, z1 = B tanh(z0+1), z2 = Bᵀ tanh(z1), z3 = Aᵀ tanh(z2), z4 = A tanh(z3), with A: F->T, B: T->H,
base sizes F=2, T=3, H=1. Statistics: mean over coordinates of tanh(z_k), k=0..4.

The finite-width mean has an O(1/n) bias; the Richardson extrapolation 2 m(2n) - m(n) cancels it, leaving O(1/n^2).
Tolerance (fixed before sampling), per statistic: Z * sqrt(se_limit² + se_extrapolated²), the standard errors of the
means over independent seeds / draws, Z the two-sided normal quantile at false-failure rate 1e-4 per statistic
(Bonferroni over the five). The wrong-ratio limit (F, T swapped to 3, 2) must exceed the same tolerance for z2.
"""
from __future__ import annotations

from statistics import NormalDist

import pytest
import torch

from tensor_engine import Graph, SGD, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.program import LimitModel

pytestmark = pytest.mark.usefixtures("one_thread")

N, DRAWS, SEEDS, VIRTUAL = 256, 600, 64, 200
Z = NormalDist().inv_cdf(1 - 1e-4 / 2)
BASE = {"F": 2, "T": 3, "H": 1, "scalar": 1, "classes": 2}
NAMES = ("A", "B", "Bt", "At", "A2")
TOKENS = torch.zeros(1, 1, dtype=torch.long)
INPUTS = {"x": 0.7 * torch.ones(1, 1, 1, dtype=torch.float64), "one": torch.ones(1, 1, 1, dtype=torch.float64)}


def _program():
    g = Graph()
    f, t, h = g.dim("F", width=1), g.dim("T", width=1), g.dim("H", width=1)
    scalar, classes = g.dim("scalar"), g.dim("classes")
    x0 = g.expand(g.input("x", scalar, encoding="dense"), (f,), "x0")
    z0 = g.linear(x0, t, "A")
    pre = g.add(z0, g.expand(g.input("one", scalar, encoding="dense"), (t,), "oneT"), "pre")
    z1 = g.linear(g.act(pre, "tanh", name="t0"), h, "B")
    z2 = g.linear(g.act(z1, "tanh", name="t1"), t, "Bt", shared="B")
    z3 = g.linear(g.act(z2, "tanh", name="t2"), f, "At", shared="A")
    z4 = g.linear(g.act(z3, "tanh", name="t3"), t, "A2", shared="A")
    g.loss(g.linear(z4, classes, "readout"))
    derivation = derive_for(g, SGD)
    return g, derivation, parameterize(derivation, SGD)


def _limit(program, base):
    graph, derivation, rules = program
    rows = []
    for seed in range(SEEDS):
        values = LimitModel(graph, derivation, rules, SGD, base, virtual=VIRTUAL, sample=16, seed=seed).forward(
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


def _extrapolated(program):
    """Per statistic: (2 m(2N) - m(N), its variance)."""
    small, large = _finite(program, N), _finite(program, 2 * N)
    return 2 * large.mean(0) - small.mean(0), (4 * large.var(0) + small.var(0)) / DRAWS


def _tolerance(limit, finite_var):
    return Z * (limit.var(0) / len(limit) + finite_var).sqrt()


def test_tp_limit_matches_finite_width_on_transpose_reuse():
    program = _program()
    finite, finite_var = _extrapolated(program)
    limit = _limit(program, BASE)
    tolerance = _tolerance(limit, finite_var)
    difference = (limit.mean(0) - finite).abs()
    assert (difference <= tolerance).all(), (difference, tolerance)

    wrong = _limit(program, {**BASE, "F": 3, "T": 2})
    wrong_difference = (wrong.mean(0) - finite).abs()
    assert wrong_difference[2] > _tolerance(wrong, finite_var)[2], (wrong_difference, tolerance)
