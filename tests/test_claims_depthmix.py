"""Area DepthMix: the claims in tensor_engine/claims/depthmix.py (a learned softmax mixture over depth sources).

(a) the claims' exponent readings;
(b) the identities, numerically: exactly where they are algebraic (zero-query weights), and on random instances (the
    spread / perturbation bounds);
(c) the rules compute from the claims: patch a claim, the depth-mixing primitives' rules change with it;
(d) the Lean templates fill without a missing placeholder.
"""
import dataclasses
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import Graph, Mono, rules
from tensor_engine.claims.depthmix import AREA, CLAIMS, DEPTHMIX_SPREAD_WEIGHTS, DEPTHMIX_UNIFORM_WEIGHTS
from tests.patching import patch_claim

F = Fraction
L = lambda p: Mono.of(depth=p)  # noqa: E731


# ---------------------------------------------------------------- (a) exponent readings

def test_area_and_claim_names():
    assert AREA == "DepthMix"
    assert [c.name for c in CLAIMS] == ["depthmix_uniform_weights", "depthmix_spread_weights"]


def test_readings():
    n, dl = L(1), Mono.of(width=F(-1, 4))
    assert DEPTHMIX_UNIFORM_WEIGHTS.exponent(sources=n) == [L(-1)]
    assert DEPTHMIX_SPREAD_WEIGHTS.exponent(dl=dl, sources=n) == [dl + L(-1)]


# ---------------------------------------------------------------- (b) the identities

@pytest.mark.parametrize("n", [1, 2, 5])
def test_zero_query_weights_are_exactly_uniform(n):
    torch.manual_seed(n)
    u, v = torch.randn(n, 4, dtype=torch.float64), torch.randn(n, 3, dtype=torch.float64)
    alpha = torch.softmax(u @ torch.zeros(4, dtype=torch.float64), dim=0)
    assert torch.equal(alpha, torch.full((n,), 1 / n, dtype=torch.float64))
    assert torch.allclose(alpha @ v, v.mean(0))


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
    return dataclasses.replace(claim, terms=terms)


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
    """Only init reads at a zero query have uniform weights; bounded logits give the same exponent otherwise."""
    g, start, read, push = _graph()
    ctx, zero = _Ctx(), rules.ParamScales(None, Mono.of(width=-1), Mono.of(width=-1))
    random = rules.ParamScales(Mono.of(width=F(-1, 2)), Mono.of(width=-1), Mono.of(width=-1))
    frozen = rules.ParamScales(None, None)
    one = [Mono(), Mono()]

    init = rules.Assumptions(gradient_scale="init")
    at_init = _Ctx()
    at_init.assumptions = init

    def read_rules():
        uniform = (rules.forward(read, one, zero, ctx), rules.delta(read, one, one, frozen, ctx),
                   rules.delta(read, one, one, zero, at_init)[:2], rules.backward(read, one, Mono(), zero, None, init))
        # a trainable zero query has moved by the training scale; a frozen one has not
        spread = (rules.forward(read, one, random, ctx), rules.delta(read, one, one, random, ctx)[:2],
                  rules.delta(read, one, one, zero, ctx)[:2], rules.backward(read, one, Mono(), random, None, init),
                  rules.backward(read, one, Mono(), zero, None, ctx.assumptions))
        return uniform, spread, rules.param_activation(read, one, ctx.assumptions)

    def stack_rules():
        return rules.delta(push, one, [None, Mono()], None, ctx), rules.delta(start, [Mono()], [Mono()], None, ctx)

    gradient = Mono.of(width=1)
    assert read_rules() == (([L(-1)] * 2,) * 4, ([L(-1)] * 2,) * 5, gradient + L(-1))
    stack = stack_rules()
    patch_claim(monkeypatch, rules, "DEPTHMIX_UNIFORM_WEIGHTS", _with_terms(
        DEPTHMIX_UNIFORM_WEIGHTS, ((("sources", F(-2)),),)))
    # Random and training reads must follow the spread claim, not the zero-query identity.
    assert read_rules() == (([L(-2)] * 2,) * 4, ([L(-1)] * 2,) * 5, gradient + L(-1))
    patch_claim(monkeypatch, rules, "DEPTHMIX_SPREAD_WEIGHTS", _with_terms(
        DEPTHMIX_SPREAD_WEIGHTS, ((("dl", F(1)), ("sources", F(-3))),)))
    assert read_rules() == (([L(-2)] * 2,) * 4, ([L(-3)] * 2,) * 5, gradient + L(-3))
    assert stack_rules() == stack


def test_weight_change_drives_the_read(monkeypatch):
    """The query's update moves each weight by dl / n (claims.DEPTHMIX_SPREAD_WEIGHTS), which re-weights the state
    and the partial."""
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


# ---------------------------------------------------------------- (d) Lean templates

def test_lean_templates_fill():
    for c in CLAIMS:
        text = c.lean()
        assert f"def {c.name}_identity" in text and f"def {c.name}_scaling" in text      # (a missing value raises)
        assert "{c0_" not in text and "{k_" not in text
