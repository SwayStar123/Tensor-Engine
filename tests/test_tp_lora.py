"""LoRA in the Tensor Programs limit: a fixed-dimension CLT output (A x, rank fixed) is a random variable of the limit.

A's init makes A x an O(1) Gaussian fluctuation whose LLN limit is 0. Dropping it (the LLN-only limit, `fluctuations=False`)
freezes every adapter: B's first gradient and A's vanish. Keeping it (the default) makes the adapters train in the limit;
the sampled fluctuation is checked against explicit finite-width computations, and the engine's rules against the limit."""
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.tp.compare import compare
from tensor_engine.tp.finite import finite_trace, rms
from tensor_engine.tp.program import LimitModel

from .tp_models import lora_block, lora_stack

BASE = {"in": 8, "hidden": 16, "rank": 8, "out": 8}
TOKENS = torch.arange(8)[:, None]
TARGETS = torch.tensor([[1], [2], [4], [7], [0], [3], [5], [6]])


def _block():
    g = lora_block()
    d = derive_for(g, ADAM)
    return g, d, parameterize(d, ADAM)


def test_the_lln_only_limit_never_moves_the_adapters():
    g, d, rules = _block()
    trace = LimitModel(g, d, rules, ADAM, BASE, base_lr=0.02, base_eps=None, virtual=64, fluctuations=False) \
        .train(TOKENS, TARGETS, 3)
    assert all(v is None for step in trace.updates for v in step.values())
    assert trace.values[3][("B", 0)].is_zero


def test_the_adapters_move_in_the_limit():
    """A's CLT init n^-1/2 times the n-term sum is O(1); B's first step is Theta(1) (sign-like), A's first step is
    exactly zero (B = 0) and from the second step A moves by the engine's n^-1."""
    g, d, rules = _block()
    trace = LimitModel(g, d, rules, ADAM, BASE, base_lr=0.02, base_eps=None, virtual=64, sample=256) \
        .train(TOKENS, TARGETS, 3)
    assert trace.values[0][("A", 0)].lead == 0 and trace.values[1][("B", 0)].lead == 0
    assert trace.updates[0]["A__0"] is None and trace.updates[0]["B__0"][0] == 0
    assert trace.updates[1]["A__0"][0] == Fraction(-1) and trace.updates[1]["B__0"][0] == 0


@pytest.mark.slow
def test_scale_epsilon_exposes_zero_init_adapter_stack_eps_dominated_steps():
    """With scale-aware epsilon, B's first gradient and A's later gradient remain visible below the damping order."""
    g = lora_stack()
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    trace = LimitModel(g, d, rules, ADAM, {"vocab": 8, "d_model": 16, "rank": 2}, {"stream": 2},
                       base_lr=0.02, base_eps=1.0, virtual=64, sample=64).train(TOKENS[:4], TARGETS[:4], 2)
    for name in ("W_up", "W_down"):
        assert trace.updates[0][f"{name}_A__0"] is None
        assert trace.updates[0][f"{name}_B__0"][0] == Fraction(-1, 2)
        assert trace.updates[1][f"{name}_A__0"][0] == Fraction(-3, 2)


@pytest.fixture(scope="module")
def second_moments():
    """{(tensor, step): (limit's squares over seeds, finite width's)} of RMS^2: the limit with its sampled fixed-dimension
    Gaussian against explicit width-512 training."""
    g, d, rules = _block()
    steps, out = 3, {}
    for seed in range(20):
        trace = LimitModel(g, d, rules, ADAM, BASE, base_lr=0.02, base_eps=None, virtual=64, sample=256, seed=seed) \
            .train(TOKENS, TARGETS, steps)
        finite = finite_trace(g, d, rules, ADAM, BASE, {"width": 32.0}, TOKENS, TARGETS, steps, base_lr=0.02,
                              base_eps=None, seed=seed)
        for name in ("A", "B", "y"):
            for t in range(1, steps + 1):
                lim, fin = out.setdefault((name, t), ([], []))
                lim.append(trace.values[t][(name, 0)].value_rms(32) ** 2)
                fin.append(rms(finite["values"][t][(name, 0)]) ** 2)
    return {k: (np.array(a), np.array(b)) for k, (a, b) in out.items()}


@pytest.mark.parametrize("name", ["A", "B", "y"])
def test_the_sampled_fluctuation_matches_finite_width(second_moments, name):
    """Second moments of A's output, the adapter's output B(A x) and the block's output, averaged over seeds (a rank-8 x
    8-example Gaussian is shared by every coordinate, so the seeds are what average): within 4 standard errors."""
    for t in (1, 2, 3):
        a, b = second_moments[(name, t)]
        sem = (a.var() / len(a) + b.var() / len(b)) ** 0.5
        assert abs(a.mean() - b.mean()) < 4 * sem + 0.03 * b.mean(), (name, t, a.mean(), b.mean(), sem)


def test_engine_agrees_with_the_limit_on_a_lora_stack():
    """The engine's rules for adapters on a frozen base (every A at n^-1, B at lr 1) against the limit, over a stack whose
    later blocks read a stream the earlier adapters changed: every order agrees from the second step; the first step is
    degenerate (A x is n^-1/2, so the first adapter outputs change by n^-1/2), which the verdicts annotate."""
    g = lora_stack()
    d = derive_for(g, ADAM)
    assert d.issues == [] and d.params["W_up_A"].sigma.get("width") == -1
    base = {"vocab": 8, "d_model": 16, "rank": 2}
    rows = compare(g, d, parameterize(d, ADAM), ADAM, base, TOKENS[:4], TARGETS[:4], 4, base_depth={"stream": 2},
                   base_lr=0.02, base_eps=None, virtual=64, sample=256)
    bad = [r for r in rows if r.verdict != "agree" and r.name not in ("tokens", "stream")]
    assert [str(r) for r in bad if "from step 2" not in r.verdict] == []
    assert {r.step for r in bad} == {1}                 # only the first step is degenerate
