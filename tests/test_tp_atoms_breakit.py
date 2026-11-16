"""Break-it regressions for the sign-atom guard (`tp.atoms`, `tp.kernel._Atoms`): graphs the guard derives where the
executed first step (`kappa.executed`, `GraphModel` + `EngineOptimizer`) disagrees with the derived value. Each test
fails on the code it was written against and states the correct behaviour: a refusal, or the executed value."""
import math
from dataclasses import replace
from fractions import Fraction

import pytest
from scipy import stats

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import kappa
from tensor_engine.tp.kernel import first_order_gains
from tensor_engine.validate import _ratios_of

WIDTH, M, SEEDS = 16, 1024, 128
BASE = {"in": 1, "hidden": WIDTH, "out": 2}
PROBE = dict(betas=DEFAULT_BETAS, batch=2, seq_len=1, data=DataLaw(tokens=(1.0,), targets=(0.7, 0.3)))


def _mlp() -> Graph:
    """One token through W_in, then a Gaussian readout W_out (`test_tp_atoms`' known example)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.linear(g.input("x", d_in), n, "W_in"), d_out, "W_out"))
    return g


def _model(shift: Fraction, width: float = 1.0) -> GraphModel:
    """Adam with eps moved ``shift`` width orders from the derived rule's (the gradient's order)."""
    graph = _mlp()
    d = derive_for(graph, ADAM)
    rules = {h: replace(r, eps=r.eps + Mono.of(width=shift)) for h, r in parameterize(d, ADAM).items()}
    return GraphModel(graph, d, rules, Shape(BASE, _ratios_of({"width": width}), {}))


@pytest.mark.parametrize("shift", [Fraction(0), Fraction(-1, 4)])
def test_eps_between_the_atom_remainder_and_the_gradient_order_is_not_read_as_the_limits_zero(shift):
    """The known example (one token, K = 2, B = 2: a balanced batch, Pr 0.42, cancels W_out's leading gradient) with
    Adam's eps at the gradient's order (the derived rule) or a quarter order below it: above the atom's remainder
    (order - 1/2), so `AdamEntrywise.kernel_atoms` returns None and the kernel reads the atoms as the limit's 0, b
    0.378 lambda^2 mu^2, with no statement. The executed step at width 1024 (eps = DEFAULT_EPS = 1e-12 times the rule,
    nowhere near the remainder's m^-1/2 size) is the full sign step on the atoms: b 0.632 +- 0.002, the corrected
    value; its eps crossover lies near m ~ 1e24 (shift 0) or 1e48 (-1/4). Correct behaviour: b refused (the
    regime is decided by eps's coefficient against the remainder, not its exponent alone), or the executed value
    within the referee's band. Before #281 the -1/4 case was refused (`kernel_jump`)."""
    found = first_order_gains(_model(shift), ADAM, **PROBE, replicas=32, groups={"W_out"}, curvature=True)["W_out"]
    if isinstance(found.b, Undetermined):
        return
    run = kappa.executed(_model(shift, M / WIDTH), ADAM, "W_out", **PROBE, seeds=range(SEEDS))
    band = float(stats.t.ppf(1 - kappa.TAIL, SEEDS - 1)) * run.b_se + abs(found.b) / math.sqrt(M) + found.b_error
    assert abs(run.b - found.b) <= band, (found.b / WIDTH ** 2, run.b / WIDTH ** 2, band / WIDTH ** 2)
