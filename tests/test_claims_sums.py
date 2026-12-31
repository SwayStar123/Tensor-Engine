"""Area Sums: the engine's sum rules (`rules.sum_gains`, `rules._effective_count`, `rules.init_gain`) compute from the
claims in tensor_engine/claims/sums.py.

(a) tests pass today: the claims' readings equal what the rules compute, and the centring identity holds exactly on
    a small finite probability space (rational arithmetic; the other identities are Lean theorems).
(b) tests marked ``# needs rule integration`` fail until `rules.sum_gains` / `rules._effective_count` read
    ``rules.EQUICORRELATED_SUM`` (see the integration snippets in the worker report).
"""
import dataclasses
import itertools
from fractions import Fraction

import pytest

from tensor_engine import Mono, rules
from tensor_engine.claims import CENTRED_MEAN_SQUARE, EQUICORRELATED_SUM, SUM_OF_MEAN_PLUS_NOISE
from tests.patching import patch_claim, with_constants

F = Fraction
ONE = Mono()
SIZES = (Mono.of(width=1), Mono.of(depth=1), Mono.of(seq=1), Mono.of(width=1, depth=F(1, 2)))
EFFECTIVE = (ONE, Mono.of(seq=1), Mono.of(width=F(1, 2)))
HOWS = ("aligned", "independent", "1/2", "3/4", "0", "1")


def _with_terms(claim, terms):
    return dataclasses.replace(claim, terms=terms)


def _expect(outcomes, f):
    """Exact expectation of f over equally likely outcomes."""
    return sum((F(f(o)) for o in outcomes), F(0)) / len(outcomes)


# ---------------------------------------------------------------- (a) readings equal the rules

def test_equicorrelated_terms_are_the_coherence_reading():
    """One coherent term (size - effective/2) and one CLT term (size/2): the mean-plus-noise reading with
    mean = -effective/2 and unit noise."""
    assert len(EQUICORRELATED_SUM.terms) == 2
    assert EQUICORRELATED_SUM.coef(0, "size") == SUM_OF_MEAN_PLUS_NOISE.coef(0, "size") == 1
    assert EQUICORRELATED_SUM.coef(0, "effective") == F(-1, 2)
    assert EQUICORRELATED_SUM.coef(1, "size") == SUM_OF_MEAN_PLUS_NOISE.coef(1, "size") == F(1, 2)
    assert EQUICORRELATED_SUM.value("aligned_fraction") == 0
    assert EQUICORRELATED_SUM.value("independent_fraction") == 1
    for size, eff in itertools.product(SIZES, EFFECTIVE + SIZES):
        assert (EQUICORRELATED_SUM.exponent(size=size, effective=eff)
                == SUM_OF_MEAN_PLUS_NOISE.exponent(size=size, mean=-eff / 2, noise=ONE))


@pytest.mark.parametrize("size,how", list(itertools.product(SIZES, HOWS)))
def test_sum_gains_is_the_equicorrelated_reading(size, how):
    eff = rules._effective_count(size, how)
    named = {"aligned": size * EQUICORRELATED_SUM.value("aligned_fraction"),
             "independent": size * EQUICORRELATED_SUM.value("independent_fraction")}
    expected = named[how] if how in named else size * F(how)
    assert eff == expected
    assert rules.sum_gains(size, how) == rules._prune(EQUICORRELATED_SUM.exponent(size=size, effective=eff))


def test_aligned_and_independent_sums():
    for size in SIZES:
        assert rules.sum_gains(size, "aligned") == [size]
        assert rules.sum_gains(size, "independent") == [size / 2]
        assert rules.init_gain(size) == size / 2


# ---------------------------------------------------------------- (b) the rules compute from the claim

# needs rule integration
def test_sum_gains_comes_from_the_equicorrelated_claim(monkeypatch):
    size = Mono.of(depth=1)
    changed = _with_terms(EQUICORRELATED_SUM, ((("size", F(1)), ("effective", F(-1, 4))), (("size", F(1, 2)),)))
    patch_claim(monkeypatch, rules, "EQUICORRELATED_SUM", changed)
    assert rules.sum_gains(size, "1/2") == [size - size / 8]          # 1 - 1/8 against the CLT term's 1/2
    assert rules.sum_gains(size, "independent") == [size * F(3, 4)]


# needs rule integration
def test_effective_count_comes_from_the_claim_constants(monkeypatch):
    size = Mono.of(width=1)
    changed = with_constants(EQUICORRELATED_SUM, aligned_fraction=F(1, 2), independent_fraction=F(2))
    patch_claim(monkeypatch, rules, "EQUICORRELATED_SUM", changed)
    assert rules._effective_count(size, "aligned") == size / 2
    assert rules._effective_count(size, "independent") == size * 2


def test_centred_mean_square_needs_only_the_off_diagonal_sum():
    """`centred_mean_square`: centring removes exactly 1/n of the average second moment when the off-diagonal products
    sum to zero, here for correlated terms with unequal second moments (X = (Z, Z + S, 2T - Z, Z + U), independent
    signs: pair products 1, -1, 1, -1, 1, -1); an already centred input loses nothing more."""
    outcomes = list(itertools.product((-1, 1), repeat=4))
    X = [lambda o: o[0], lambda o: o[0] + o[1], lambda o: 2 * o[2] - o[0], lambda o: o[0] + o[3]]
    n = len(X)
    off = sum(_expect(outcomes, lambda o, i=i, j=j: X[i](o) * X[j](o)) for i in range(n) for j in range(n) if i != j)
    assert off == 0
    assert _expect(outcomes, lambda o: X[0](o) * X[1](o)) != 0               # not pairwise uncorrelated
    second = [_expect(outcomes, lambda o, j=j: X[j](o) ** 2) for j in range(n)]
    assert len(set(second)) > 1
    v = sum(second) / n

    def centred(terms):
        return lambda o: sum((x(o) - sum(y(o) for y in terms) / n) ** 2 for x in terms) / n
    assert _expect(outcomes, centred(X)) == (1 - F(1, n)) * v
    assert CENTRED_MEAN_SQUARE.evaluate(ms=float(v), n=n) == pytest.approx(float(_expect(outcomes, centred(X))))
    shifted = [lambda o, x=x: x(o) - sum(y(o) for y in X) / n for x in X]      # centred: off-diagonal sum < 0
    v_shifted = sum(_expect(outcomes, lambda o, x=x: x(o) ** 2) for x in shifted) / n
    assert _expect(outcomes, centred(shifted)) == v_shifted != (1 - F(1, n)) * v_shifted


def test_layer_norm_centring_comes_from_the_claim(monkeypatch):
    """LayerNorm's init prediction and first-step rule read their centring correction from `centred_mean_square`;
    `LAYER_NORM_UNCORRELATED` is among its `rests`."""
    from types import SimpleNamespace
    from tensor_engine import Graph
    from tensor_engine.assumptions import LAYER_NORM_UNCORRELATED
    from tensor_engine.primitives import norm as norm_module
    from tensor_engine.primitives.norm import Norm
    from tensor_engine.step_constants import Stat
    from tensor_engine.claims import CLAIMS
    assert LAYER_NORM_UNCORRELATED in CLAIMS["centred_mean_square"].rests
    graph = Graph()
    d = graph.dim("d", width=1)
    op = graph.norm(graph.input("x", d), "ln", kind="layer", gain=False, eps=1.0).producer
    ctx = SimpleNamespace(numel=lambda dims: 8, multiplier=lambda op: 1.0, init_scale=lambda op: 1.0,
                          attrs={}, eps=lambda op: 1.0)

    def readings():
        gain, _ = Norm().predict(op, [(2.0, 0.0)], ctx)
        sc = SimpleNamespace(ctx=ctx, state=lambda assumption: None)        # no row law: m read at its mean
        step = Norm().first_step(op, [Stat(2.0)], (1.0,), sc).backward(Stat(1.0))[0].rms
        return gain, step

    def closed_form(ms):        # (forward gain, backward rms) at n = 8, eps = 1, unit gains and gradient
        r = ms / (ms + 1.0)
        return pytest.approx(((r ** 0.5), ((1 - (1 + r * (2 - r)) / 8) / (ms + 1.0)) ** 0.5))
    assert readings() == closed_form(4 * (1 - 1 / 8))
    patch_claim(monkeypatch, norm_module, "CENTRED_MEAN_SQUARE",
                dataclasses.replace(CENTRED_MEAN_SQUARE, evaluator=lambda constants, *, ms, n: ms * (1 - 4 / n)))
    assert readings() == closed_form(4 * (1 - 4 / 8))
