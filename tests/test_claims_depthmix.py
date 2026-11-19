"""Area DepthMix: the claims in tensor_engine/claims/depthmix.py (a learned softmax mixture over depth sources).

(a) the claims' exponent readings;
(b) the identities, numerically: exactly where they are algebraic (zero-query weights), by an exact finite law (the
    mean of pairwise-uncorrelated sources), and on random instances (the spread / perturbation bounds, the convex
    bound);
(c) the rules compute from the claims: patch a claim, the depth-mixing primitives' rules change with it (depthmix_mean
    is read by no rule: `depth_read.predict` computes its exact law numerically);
(d) the Lean templates fill without a missing placeholder.
"""
import itertools
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import Graph, Mono, rules
from tensor_engine.claims.depthmix import (AREA, CLAIMS, DEPTHMIX_CONVEX_BOUND, DEPTHMIX_MEAN, DEPTHMIX_SPREAD_WEIGHTS,
                                           DEPTHMIX_UNIFORM_WEIGHTS)
from tests.patching import patch_claim

F = Fraction
L = lambda p: Mono.of(depth=p)  # noqa: E731


# ---------------------------------------------------------------- (a) exponent readings

def test_area_and_claim_names():
    assert AREA == "DepthMix"
    assert [c.name for c in CLAIMS] == ["depthmix_uniform_weights", "depthmix_mean", "depthmix_spread_weights",
                                        "depthmix_convex_bound"]


def test_readings():
    n, x, p, dl = L(1), Mono.of(width=F(-1, 2)), Mono.of(width=-1), Mono.of(width=F(-1, 4))
    assert DEPTHMIX_UNIFORM_WEIGHTS.exponent(sources=n) == [L(-1)]
    assert DEPTHMIX_MEAN.exponent(x=x, sources=n, p=p) == [x + L(F(-1, 2)), p + L(-1)]
    assert DEPTHMIX_SPREAD_WEIGHTS.exponent(dl=dl, sources=n) == [dl + L(-1)]
    assert DEPTHMIX_CONVEX_BOUND.exponent(x=x) == [x]


# ---------------------------------------------------------------- (b) the identities

@pytest.mark.parametrize("n", [1, 2, 5])
def test_zero_query_weights_are_exactly_uniform(n):
    torch.manual_seed(n)
    u, v = torch.randn(n, 4, dtype=torch.float64), torch.randn(n, 3, dtype=torch.float64)
    alpha = torch.softmax(u @ torch.zeros(4, dtype=torch.float64), dim=0)
    assert torch.equal(alpha, torch.full((n,), 1 / n, dtype=torch.float64))
    assert torch.allclose(alpha @ v, v.mean(0))


def test_mean_of_uncorrelated_sources_exact():
    """A finite law with pairwise-uncorrelated but dependent sources (v_1 v_2 = v_3 in sign): E[mean^2] =
    sum E[v_s^2] / m^2 exactly."""
    outcomes = []                           # (v_1, v_2, v_3), equally likely: signs (a, b, a b) times fixed scales
    for a, b in itertools.product((1, -1), repeat=2):
        outcomes.append((F(1) * a, F(2) * b, F(3) * a * b))
    m = 3
    second = [sum(o[s] ** 2 for o in outcomes) / len(outcomes) for s in range(m)]
    for s, t in itertools.combinations(range(m), 2):
        assert sum(o[s] * o[t] for o in outcomes) == 0                  # pairwise uncorrelated
    assert sum(o[0] * o[1] * o[2] for o in outcomes) / len(outcomes) == 6  # not independent: E[v1 v2 v3] != 0
    mean_sq = sum((sum(o) / m) ** 2 for o in outcomes) / len(outcomes)
    assert mean_sq == sum(second) / m ** 2


@pytest.mark.parametrize("seed", range(5))
def test_spread_and_perturbation_bounds(seed):
    g = torch.Generator().manual_seed(seed)
    n, M = 7, 0.3 + seed * 0.4
    a = (torch.rand(n, generator=g, dtype=torch.float64) * 2 - 1) * M
    b = (torch.rand(n, generator=g, dtype=torch.float64) * 2 - 1) * M
    alpha = torch.softmax(a, 0)
    assert torch.all(alpha >= math.exp(-2 * M) / n - 1e-15) and torch.all(alpha <= math.exp(2 * M) / n + 1e-15)
    logits = torch.randn(n, generator=g, dtype=torch.float64) * 3          # any logits
    base, moved = torch.softmax(logits, 0), torch.softmax(logits + b, 0)
    assert torch.all((moved - base).abs() <= base * 2 * M * math.exp(2 * M) + 1e-15)


@pytest.mark.parametrize("seed", range(5))
def test_convex_bound(seed):
    g = torch.Generator().manual_seed(seed)
    n, d = 6, 4
    alpha = torch.rand(n, generator=g, dtype=torch.float64)
    alpha = alpha / alpha.sum() * (0.5 + 0.5 * torch.rand(1, generator=g, dtype=torch.float64))   # sum <= 1
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    combo = (alpha[:, None] * x).sum(0).pow(2).sum()
    assert combo <= (alpha * x.pow(2).sum(1)).sum() + 1e-12 <= x.pow(2).sum(1).max() + 1e-12


# ---------------------------------------------------------------- (c) the rules compute from the claims

class _Ctx:
    assumptions = rules.Assumptions()
    channel = "shared"

    def factor(self, op):
        return Mono()

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


def _graph():
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    s = g.depth_stack(x, "stack", depth=L(1))
    b = g.linear(x, d, "W")
    h = g.depth_read(s, "read", partial=b)
    push = g.depth_push(s, b, "push")
    return g, s.producer, h.producer, push.producer


def test_rules_compute_from_the_claims(monkeypatch):
    """A zero-query read's forward (the state and the partial over n), change (theirs over n) and backward (each source
    its weight) follow the uniform weight; the stack's own rules (a residual stream's) do not read it."""
    g, start, read, push = _graph()
    ctx, zero = _Ctx(), rules.ParamScales(None, Mono.of(width=-1), Mono.of(width=-1))
    frozen = rules.ParamScales(None, None)
    one = [Mono(), Mono()]

    def read_rules():
        return (rules.forward(read, one, zero, ctx), rules.delta(read, one, one, frozen, ctx),
                rules.backward(read, one, Mono(), zero, None, ctx.assumptions))

    def stack_rules():
        return rules.delta(push, one, [None, Mono()], None, ctx), rules.delta(start, [Mono()], [Mono()], None, ctx)

    assert read_rules() == ([L(-1)] * 2,) * 3
    stack = stack_rules()
    patch_claim(monkeypatch, rules, "DEPTHMIX_UNIFORM_WEIGHTS", _with_terms(
        DEPTHMIX_UNIFORM_WEIGHTS, ((("sources", F(-2)),),)))
    assert read_rules() == ([L(-2)] * 2,) * 3
    assert stack_rules() == stack


def test_weight_change_and_convex_bound_drive_the_read(monkeypatch):
    g, start, read, push = _graph()
    ctx = _Ctx()
    ctx.assumptions = rules.Assumptions(update_alignment="sign")
    mu = Mono.of(width=-1)
    scales = rules.ParamScales(None, mu, mu)
    before = rules.delta(read, [Mono(), Mono()], [None, None], scales, ctx)
    assert before == [L(-1), L(-1)]               # dalpha = dl / n times the stack's state, and times the partial
    patch_claim(monkeypatch, rules, "DEPTHMIX_SPREAD_WEIGHTS", _with_terms(
        DEPTHMIX_SPREAD_WEIGHTS, ((("dl", F(1)), ("sources", F(-2))),)))
    assert rules.delta(read, [Mono(), Mono()], [None, None], scales, ctx) == [L(-2), L(-2)]
    random = rules.ParamScales(Mono.of(width=F(-1, 2)), mu, mu)
    assert rules.forward(read, [Mono(), Mono.of(width=-1)], random, ctx) == [Mono(), Mono.of(width=-1)]
    patch_claim(monkeypatch, rules, "DEPTHMIX_CONVEX_BOUND", _with_terms(DEPTHMIX_CONVEX_BOUND, ((("x", F(2)),),)))
    assert rules.forward(read, [Mono(), Mono.of(width=-1)], random, ctx) == [Mono(), Mono.of(width=-2)]


# ---------------------------------------------------------------- (d) Lean templates

def test_lean_templates_fill():
    for c in CLAIMS:
        text = c.lean()
        assert f"def {c.name}_identity" in text and f"def {c.name}_scaling" in text      # (a missing value raises)
        assert "{c0_" not in text and "{k_" not in text
