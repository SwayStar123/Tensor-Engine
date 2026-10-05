"""Exact zeros of the limit's moments: parts of different parity, a CLT variable as a global constant, and the
null-calibrated resolution of a law-of-large-numbers sum (`tensor_engine.tp.series`, `tp.tape`).

A moment sum_i a_i b_i over the particles of a growing dim is base * mean (one power of r per dim); when the mean is
exactly zero (an integrand odd under an init source) the sampled mean is Monte Carlo noise of order N^-1/2 that the growth
factor r would turn into a spurious larger order. The limit keeps the exact zeros it can prove (parity), and what parity
cannot prove it resolves from zero only by a calibrated test.
"""
from fractions import Fraction

import pytest
import torch

from tensor_engine.provenance import source
from tensor_engine.tp.series import Series, Term, bilinear
from tensor_engine.tp.tape import NULL_Z, Layout, Tape


def particles(n: int, seed: int) -> torch.Tensor:
    return torch.randn(n, 1, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).mean(0, keepdim=True)


def test_parts_of_different_parity_stay_apart_and_each_moment_is_exactly_zero():
    """g = g_U + g_W, odd in U and in W respectively, against x even in both: E[g x] = E[g_U x] + E[g_W x] = 0. One merged
    parity (mixed in U and W) cannot say so and samples the mean (about N^-1/2 of the rms); kept apart, the moment is empty."""
    n = 64
    g_u, g_w, x = particles(n, 1), particles(n, 2), particles(n, 3)
    series = Series.of(g_u, 0, source("U")) + Series.of(g_w, 0, source("W"))
    term = series.terms[Fraction(0)]
    assert len(term.parts()) == 2 and torch.equal(term.coef, g_u + g_w)
    assert bilinear(inner, series, Series.of(x, 0), moment=True).is_zero
    merged = Series({Fraction(0): Term(g_u + g_w, {"U": 0, "W": 0})})           # what one merged parity would carry
    sampled = bilinear(inner, merged, Series.of(x, 0), moment=True)
    assert not sampled.is_zero and sampled.terms[Fraction(0)].coef.abs().item() > 0


def test_parts_survive_linear_maps_and_products():
    n = 16
    series = Series.of(particles(n, 1), 0, source("U")) + Series.of(particles(n, 2), 0, source("W"))
    doubled = (-series).scale(2.0).map(lambda c: c.reshape(1, n))
    assert len(doubled.terms[Fraction(0)].parts()) == 2
    product = bilinear(lambda a, b: a * b, series, Series.of(particles(n, 3), 0, source("V")))
    odd = sorted(sorted(k for k in p if not k.endswith("~")) for _, p in product.terms[Fraction(0)].parts())
    assert odd == [["U", "V"], ["V", "W"]]


def test_a_clt_fluctuation_is_a_global_constant_for_a_later_coordinatewise_moment():
    """G = sum_i a_i b_i (a odd in S) is one random variable of the limit, even for a later law of large numbers over other
    coordinates: sum_j G h_j = G sum_j h_j, zero exactly when h is odd under a source, whatever G depends on."""
    n = 128
    a, b, h = particles(n, 1), particles(n, 2), particles(n, 3)
    fluct = bilinear(lambda u, v: (u * v).sum(0, keepdim=True), Series.of(a, 0, source("S")), Series.of(b, 0), moment=True,
                     fluctuation=(Fraction(1, 2), 1.0))
    assert fluct.terms[Fraction(1, 2)].parity == {}
    later = bilinear(lambda g, x: g * x, fluct, Series.of(h, 0, source("T")))
    assert later.terms[Fraction(1, 2)].parity == source("T")
    assert bilinear(inner, later, Series.of(particles(n, 4), 0), moment=True).is_zero


def test_null_calibration_of_the_resolution():
    """The resolution test is calibrated against its null: a sum of V zero-mean terms exceeds NULL_Z standard errors
    (sqrt of the sum of squares) with probability ~ 2e-9 per entry (a run tests ~1e6 entries; at 4 standard errors, 6e-5, one in tens of thousands of tests fires and its growth factor makes it a spurious order); a real
    mean of one standard deviation per term is resolved at V = 100 (its sum is 10 standard errors, above NULL_Z = 6)."""
    gen = torch.Generator().manual_seed(0)
    terms = torch.randn(200, 20000, generator=gen, dtype=torch.float64)
    total, second = terms.sum(0), terms.pow(2).sum(0)
    false_alarm = (total.abs() >= NULL_Z * second.sqrt()).double().mean().item()
    assert false_alarm < 5e-4              # (the bound 2 exp(-NULL_Z^2 / 2) is 3e-8 for symmetric terms of any tails)
    shifted = terms[:100] + 1.0
    assert (shifted.sum(0).abs() >= NULL_Z * shifted.pow(2).sum(0).sqrt()).double().mean().item() > 0.97


def test_split_null_keeps_the_resolved_entries_as_the_law_of_large_numbers_and_the_rest_as_the_fluctuation():
    from tensor_engine.graph import Graph
    graph = Graph()
    d = graph.dim("d", width=1)
    tape = Tape(Layout(graph, {"d": 4}, 16))                     # n = 4 r, 64 particles: base / V = 1/16, one growing dim
    coef, power = tape.layout.sum_factor([d])
    array = torch.tensor([[14.0, 0.1]], dtype=torch.float64)    # a big sum and one within its noise
    second = torch.tensor([[4.0, 4.0]], dtype=torch.float64)    # standard error 2: the first entry is 7 se, the second 0.05
    out = Series()
    tape._split_null(out, Fraction(0), array, second, coef, power, {})
    assert out.terms[Fraction(1)].coef.tolist() == [[14.0 * coef, 0.0]]
    assert out.terms[Fraction(1, 2)].coef.tolist() == [[0.0, pytest.approx(0.1 * coef ** 0.5)]]
    assert tape.unresolved == 1 and tape.sums == 2
