"""Exact zeros of the limit's moments: parts of different parity, a CLT variable as a global constant, and the
algebraic resolution of a law-of-large-numbers sum (`tensor_engine.tp.series`, `tp.tape`).

A moment sum_i a_i b_i over the particles of a growing dim is base * mean (one power of r per dim); when the mean is
exactly zero (an integrand odd under an init source) the sampled mean is Monte Carlo noise of order N^-1/2 that the growth
factor r would turn into a spurious larger order. The limit keeps the exact zeros it can prove (parity), and what parity
cannot prove it retains the sampled LLN coefficient.
"""
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine.provenance import source
from tensor_engine.tp.series import Series, Term, bilinear
from tensor_engine.tp.nulltest import Resolution, resolution_floor, threshold
from tensor_engine.tp.tape import Layout, Tape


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


def test_the_resolution_threshold_follows_from_the_number_of_tests_and_the_false_alarm_rate():
    """z solves n 2 exp(-z^2 / 2) = alpha (the self-normalised statistic's tail for symmetric terms, any m), so it grows
    only like sqrt(2 ln(n / alpha)): 5.9 for the 1e6 entries of a run at alpha = 0.05 (the value 6 it replaces), 7.0 for 1e9; and the
    weakest mean a sum of m terms resolves, z / sqrt(m - z^2) standard deviations, is infinite while m <= z^2."""
    assert threshold(10 ** 6, 0.05) == pytest.approx(5.92, abs=0.01)
    assert threshold(10 ** 9, 0.05) == pytest.approx(6.99, abs=0.01)
    assert threshold(10 ** 6, 0.05) < threshold(10 ** 6, 0.005) < threshold(10 ** 9, 0.005)
    z = threshold(10 ** 6, 0.05)
    m = 100
    mu = resolution_floor(z, m)                    # terms all equal to mu with unit spread: the statistic is exactly z
    assert math.sqrt(m) * mu / math.sqrt(mu * mu + 1) == pytest.approx(z)
    assert resolution_floor(z, 30) == math.inf and resolution_floor(z, 1000) < resolution_floor(z, 100)


def test_null_calibration_of_the_resolution():
    """No zero-mean entry is told from zero at the derived threshold, at the family-wise false-alarm rate (alpha = 0.05: a run of
    these 20000 tests would see a false alarm one time in twenty; a fixed seed has none), for Gaussian terms and for a
    heavy-tailed product of two Gaussians (the product g x of a gradient and an activation), both symmetric as the bound
    needs. Skewed terms (a centred exponential) are outside the bound, and their largest statistic is within 5% of the
    threshold (a few percent of runs would fire); a real mean of one standard deviation per term over 100 terms (ten
    standard errors) is resolved."""
    gen = torch.Generator().manual_seed(0)
    z = threshold(20000, 0.05)
    gaussian = torch.randn(200, 20000, generator=gen, dtype=torch.float64)
    product = torch.randn(200, 20000, generator=gen, dtype=torch.float64) * torch.randn(200, 20000, generator=gen, dtype=torch.float64)
    skewed = -torch.log(torch.rand(200, 20000, generator=gen, dtype=torch.float64)) - 1.0
    statistic = lambda terms: (terms.sum(0).abs() / terms.pow(2).sum(0).sqrt())      # noqa: E731
    assert statistic(gaussian).max() < z and statistic(product).max() < z
    assert statistic(skewed).max() < z
    shifted = gaussian[:100] + 1.0
    assert (statistic(shifted) >= z).double().mean().item() > 0.99


def test_epochs_hold_the_false_alarm_rate_for_any_number_of_tests():
    """Epoch k tests at level alpha / 2^(k+1) over its budget FIRST_BUDGET GROWTH^k: the levels sum to alpha over any number of
    epochs, so the run's total need not be known; the threshold of a family is that of the epoch that holds it and grows slowly
    (5.9 to 6.6 around 1e6 tests), and a tensor's floor is that of its weakest family (fewest terms)."""
    resolution = Resolution()
    total, second = torch.zeros(1000, dtype=torch.float64), torch.ones(1000, dtype=torch.float64)
    resolution.resolved("a", total, second, 400)
    first = resolution.z_max
    for _ in range(99):
        resolution.resolved("b", total, second, 100)
    assert resolution.families == 100 and resolution.z_max > first and resolution.z_min == first
    assert resolution.epoch >= 1 and resolution.floors["a"] < resolution.floors["b"]
    assert resolution.unresolved == resolution.tested == 100 * 1000
    big = Resolution()
    big.level(10 ** 6)
    assert 5.9 < threshold(big.budget, big.alpha / 2 ** (big.epoch + 1)) < 6.7
    assert sum(0.05 / 2 ** (k + 1) for k in range(60)) <= 0.05


def test_an_unproved_small_broadcast_mean_remains_a_law_of_large_numbers():
    from tensor_engine.graph import Graph
    graph = Graph()
    d = graph.dim("d", width=1)
    tape = Tape(Layout(graph, {"d": 4}, 16))                     # n = 4 r, 64 particles: base / V = 1/16, one growing dim
    coef, power = tape.layout.sum_factor([d])
    array = torch.tensor([[14.0, 0.1]], dtype=torch.float64)    # a big sum and one within its noise
    second = torch.tensor([[4.0, 4.0]], dtype=torch.float64)    # standard error 2: the first entry is 7 se, the second 0.05
    out = Series()
    tape._split_null(out, Fraction(0), array, second, coef, power, {})
    assert out.terms[Fraction(1)].coef.tolist() == [[14.0 * coef, 0.1 * coef]]
    assert Fraction(1, 2) not in out.terms
    assert tape.resolution.tested == 0


def test_gaussian_matrix_gram_residue_stays_at_the_order_of_the_vector_it_acts_on():
    """The Gram sums inside `GaussianMatrix` are not tested against zero because a residue there cannot change an order: the
    columns are scaled to unit RMS first, so every Gram entry is bounded by Cauchy-Schwarz (|g_ij| <= 1) and a spurious
    correlation between independent vectors is of relative size n^-1/2 *of the vector acted on*, whatever the orders of the
    vectors it is conditioned on differ by. A vector 1e-6 times the other's comes out 1e-6 times the matrix's usual output."""
    from tensor_engine.tp.gaussian import GaussianMatrix
    n = 4096
    gen = torch.Generator().manual_seed(0)
    matrix = GaussianMatrix("W", n, n, 1.0, gen)
    big = torch.randn(n, 1, generator=gen, dtype=torch.float64)
    small = 1e-6 * torch.randn(n, 1, generator=gen, dtype=torch.float64)
    matrix.apply(big, {})
    out, _ = matrix.apply(small, {})
    ratio = out.pow(2).mean().sqrt() / small.pow(2).mean().sqrt()
    assert ratio == pytest.approx(1.0, abs=6 / n ** 0.5)


def test_an_input_against_itself_is_never_a_null_sum():
    """An update's inner product of an input with the factor it was built from is a sum of squares, positive whatever its
    standard error says; with 30 particles no entry can be resolved at the derived threshold (the statistic is at most
    sqrt(30)), and the squares must still be laws of large numbers while the cross terms are tested."""
    from tensor_engine.tp.nulltest import Resolution
    from tensor_engine.tp.updates import moment
    x = particles(30, 1).repeat(1, 3) * torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    x[:, 1:] = x[:, 1:] * torch.randn(30, 2, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    law, fluctuation = moment(x, x, 1.0, Resolution(), "x", squares=True)
    assert law.diagonal().min() > 0 and fluctuation is None
    assert law.diagonal().tolist() == pytest.approx(((x * x).sum(0) / 30).tolist())


def test_degree_zero_primitive_backward_is_orthogonal_to_its_input():
    from tensor_engine.graph import Graph
    from tensor_engine.tp.tape import Node
    graph = Graph()
    d = graph.dim("d", width=1)
    tape = Tape(Layout(graph, {"d": 4}, 8))
    x = particles(32, 7).reshape(1, 1, 32)
    values = Series.of(x) + Series.of(x * 0.2, -1)
    source_node = Node(values, ("B", "P", d), x.shape)
    node = tape.smooth(lambda a: a / a.square().mean(-1, keepdim=True).sqrt(), [source_node], [0],
                       ("B", "P", d), radial_dims=(2,))
    tape.backward([(node, Series.of(torch.randn_like(x)))])
    contraction = bilinear(inner, source_node.grad, values.leading(), moment=True)
    assert contraction.is_zero


def test_a_genuinely_nonzero_small_mean_is_not_an_exact_zero():
    from tensor_engine.tp.updates import moment
    a = torch.tensor([1.1, -0.9] * 32, dtype=torch.float64)[:, None]
    law, fluctuation = moment(a, torch.ones_like(a), 1.0, Resolution(), "small")
    expected = ((a.T @ torch.ones_like(a)) / a.shape[0]).item()
    assert law.item() == pytest.approx(expected, abs=0)
    assert fluctuation is None


def test_epsilon_norm_keeps_its_radial_derivative_at_fixed_scale_and_near_zero():
    from tensor_engine.graph import Graph
    from tensor_engine.tp.tape import Node
    for scale in (1.0, 1e-8):
        graph = Graph()
        d = graph.dim("d", width=1)
        tape = Tape(Layout(graph, {"d": 4}, 8))
        x = torch.full((1, 1, 32), scale, dtype=torch.float64)
        source_node = Node(Series.of(x), ("B", "P", d), x.shape)
        eps = 1e-12
        node = tape.smooth(lambda a: a * torch.rsqrt(a.square().mean(-1, keepdim=True) + eps),
                           [source_node], [None], ("B", "P", d))
        grad = tape.entries[-1].vjp(Series.of(torch.ones_like(x)))[0]
        radial = (grad.coef(0) * x).sum().item()
        expected = eps * x.sum().item() / (scale * scale + eps) ** 1.5
        assert radial == pytest.approx(expected, rel=1e-10)
