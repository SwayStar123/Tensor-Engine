"""Exact zeros of the limit's moments: parts of different parity, a CLT variable as a global constant, and the
null-calibrated resolution of a law-of-large-numbers sum (`tensor_engine.tp.series`, `tp.tape`).

A moment sum_i a_i b_i over the particles of a growing dim is base * mean (one power of r per dim); when the mean is
exactly zero (an integrand odd under an init source) the sampled mean is Monte Carlo noise of order N^-1/2 that the growth
factor r would turn into a spurious larger order. The limit keeps the exact zeros it can prove (parity), and what parity
cannot prove it resolves from zero only by a calibrated test.
"""
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine.provenance import source
from tensor_engine.graph import Graph
from tensor_engine.tp.series import Series, Term, bilinear
from tensor_engine.tp.nulltest import Resolution, resolution_floor, threshold
from tensor_engine.tp.tape import Layout, Node, Tape


def particles(n: int, seed: int) -> torch.Tensor:
    return torch.randn(n, 1, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).mean(0, keepdim=True)


def log_slope(widths: torch.Tensor, values: list[torch.Tensor]) -> float:
    y = torch.stack([value.square().mean().sqrt() for value in values]).log()
    x = widths.log()
    return ((x - x.mean()) @ (y - y.mean()) / (x - x.mean()).square().sum()).item()


def null_slopes(widths: torch.Tensor, samples: list[int], exponent: float, count: int, seed: int) -> torch.Tensor:
    """Log-RMS slopes for exact Gaussian scale r^exponent, independently simulated for calibration."""
    gen = torch.Generator().manual_seed(seed)
    rms = []
    for width, n in zip(widths, samples):
        chi2 = torch._standard_gamma(torch.full((count,), n / 2, dtype=torch.float64), generator=gen) * 2
        rms.append(width.pow(exponent) * (chi2 / n).sqrt())
    values = torch.stack(rms, dim=1).log()
    x = widths.log()
    return ((values - values.mean(1, keepdim=True)) @ (x - x.mean())
            / (x - x.mean()).square().sum())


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


def test_a_growing_outputs_each_keep_their_zero_mean_moment_fluctuation():
    """The moment rule is coordinatewise: growing the unsummed output does not turn off its CLT term."""
    graph = Graph()
    output = graph.dim("output", width=1)
    summed = graph.dim("summed", width=1)
    layout = Layout(graph, {"output": 2, "summed": 3}, virtual=8)
    layout.add_source("S", (output, summed))
    tape = Tape(layout, fluctuations=True)
    shape = (layout.vsize(output), layout.vsize(summed))
    a = torch.randn(shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    b = torch.randn(shape, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    left = Node(Series.of(a, 0, source("S"), {"S": {"output", "summed"}}), (output, summed), shape)
    right = Node(Series.of(b), (output, summed), shape)
    result = tape.bilinear(lambda x, y: (x * y).sum(-1), left, right, (output,), moment=(summed,))
    expected = (a * b).sum(-1) * math.sqrt(3 / layout.vsize(summed))
    assert result.value.lead == Fraction(1, 2)
    assert result.value.terms[Fraction(1, 2)].parity == source("S")
    torch.testing.assert_close(result.value.coef(Fraction(1, 2)), expected)
    without = Tape(layout, fluctuations=False).bilinear(
        lambda x, y: (x * y).sum(-1), left, right, (output,), moment=(summed,))
    assert without.value.is_zero


def test_growing_output_reduction_has_null_calibrated_finite_width_slopes():
    """Calibrated Gaussian nulls accept coordinate and reduction slopes and reject a shared-output fluctuation."""
    widths = torch.tensor([32.0, 64.0, 128.0, 256.0], dtype=torch.float64)
    coordinates = [[] for _ in widths]
    reductions = [[] for _ in widths]
    seeds = 32
    for seed in range(seeds):
        gen = torch.Generator().manual_seed(seed)
        for k, width in enumerate(widths.to(torch.int64)):
            n = int(width)
            y = torch.randn(n, n, generator=gen, dtype=torch.float64).sum(1)
            coordinates[k].append(y)
            reductions[k].append(y.sum().reshape(1))
    coordinate_values = [torch.cat(at_width) for at_width in coordinates]
    reduction_values = [torch.cat(at_width) for at_width in reductions]

    alpha = 0.01
    null_count = 4096
    laws = [(coordinate_values, [seeds * int(n) for n in widths], 0.5),
            (reduction_values, [seeds] * len(widths), 1.0)]
    thresholds = []
    for k, (values, samples, exponent) in enumerate(laws):
        calibration = null_slopes(widths, samples, exponent, null_count, 100 + k)
        threshold = (calibration - exponent).abs().quantile(1 - alpha).item()
        validation = null_slopes(widths, samples, exponent, null_count, 200 + k)
        false_alarm = ((validation - exponent).abs() > threshold).double().mean().item()
        assert 0.005 < false_alarm < 0.02
        assert abs(log_slope(widths, values) - exponent) <= threshold
        thresholds.append((threshold, validation, exponent))
    reduction_threshold, reduction_null, reduction_exponent = thresholds[1]
    planted_slopes = reduction_null + 1.5 - reduction_exponent
    rejection = ((planted_slopes - reduction_exponent).abs() > reduction_threshold).double().mean().item()
    assert rejection > 0.99

    graph = Graph()
    output = graph.dim("output", width=1)
    summed = graph.dim("summed", width=1)
    layout = Layout(graph, {"output": 1, "summed": 1}, virtual=32)
    layout.add_source("S", (output, summed))
    sample = torch.randn(32, 32, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
    left = Node(Series.of(sample, parity=source("S"), coords={"S": {"output", "summed"}}),
                (output, summed), sample.shape)
    right = Node(Series.of(torch.ones_like(sample)), (output, summed), sample.shape)
    tape = Tape(layout)
    first = tape.bilinear(lambda x, y: (x * y).sum(-1), left, right,
                          (output,), moment=(summed,))
    ones = Node(Series.of(torch.ones(32, dtype=torch.float64)), (output,), (32,))
    second = tape.bilinear(lambda x, y: (x * y).sum(), first, ones, (), moment=(output,))
    assert first.value.lead == Fraction(1, 2)
    assert second.value.lead == Fraction(1)


def test_chained_moments_follow_transformed_coordinate_provenance():
    graph = Graph()
    output = graph.dim("output", width=1)
    summed = graph.dim("summed", width=1)
    layout = Layout(graph, {"output": 1, "summed": 1}, virtual=32)
    layout.add_source("A", (summed,))
    layout.add_source("B", (output, summed))
    tape = Tape(layout)
    gen = torch.Generator().manual_seed(17)
    a = torch.randn(32, generator=gen, dtype=torch.float64)
    b = torch.randn(32, 32, generator=gen, dtype=torch.float64)
    a_node = Node(Series.of(a, parity=source("A"), coords={"A": {"summed"}}), (summed,), a.shape)
    b_node = Node(Series.of(b, parity=source("B"), coords={"B": {"output", "summed"}}),
                  (output, summed), b.shape)
    expanded = tape.linear_map(a_node, lambda x: x.expand(32, 32), (output, summed),
                               forward_map={"summed": "summed"},
                               transpose_map={"output": None, "summed": "summed"}, sums=(output,))
    centered = tape.smooth(lambda x: x.square() - 1, [b_node], [None], (output, summed))
    with pytest.raises(NotImplementedError, match="centered product.*output"):
        tape.bilinear(lambda x, y: (x * y).sum(-1), expanded, centered,
                      (output,), moment=(summed,), name="centered product")


@pytest.mark.parametrize("reverse_operands", [False, True])
def test_zero_lln_moment_rejects_mixed_surviving_dependence(reverse_operands):
    """U[j] B[i] has one shared fluctuation over i, which the per-coordinate representation cannot express."""
    graph = Graph()
    surviving = graph.dim("i", width=1)
    summed = graph.dim("j", width=1)
    layout = Layout(graph, {"i": 1, "j": 1}, virtual=32)
    layout.add_source("U", (summed,))
    tape = Tape(layout)
    gen = torch.Generator().manual_seed(18)
    u = torch.randn(32, generator=gen, dtype=torch.float64)[None, :].expand(32, 32)
    b = (torch.randn(32, generator=gen, dtype=torch.float64) + 1)[:, None].expand(32, 32)
    u_node = Node(Series.of(u, parity=source("U"), coords={"U": {"j"}}),
                  (surviving, summed), u.shape)
    b_node = Node(Series.of(b, coords={"B": {"i"}}), (surviving, summed), b.shape)
    left, right = (b_node, u_node) if reverse_operands else (u_node, b_node)

    with pytest.raises(NotImplementedError, match=r"U times B.*surviving axes \['i'\]"):
        tape.bilinear(lambda x, y: (x * y).sum(-1), left, right, (surviving,),
                      moment=(summed,), name="U times B")


def test_reduction_then_expansion_does_not_restore_coordinate_independence():
    graph = Graph()
    output = graph.dim("output", width=1)
    summed = graph.dim("summed", width=1)
    layout = Layout(graph, {"output": 1, "summed": 1}, virtual=32)
    layout.add_source("W", (output, summed))
    tape = Tape(layout)
    w = torch.randn(32, 32, generator=torch.Generator().manual_seed(23), dtype=torch.float64)
    w_node = Node(Series.of(w, parity=source("W"), coords={"W": {"output", "summed"}}),
                  (output, summed), w.shape)
    ones_matrix = Node(Series.of(torch.ones_like(w)), (output, summed), w.shape)
    scalar = tape.bilinear(lambda x, y: (x * y).sum(), w_node, ones_matrix, (), moment=(output, summed))
    expanded = tape.linear_map(scalar, lambda x: x.expand(32), (output,),
                               forward_map={}, transpose_map={"output": None}, sums=(output,))
    ones = Node(Series.of(torch.ones(32, dtype=torch.float64)), (output,), (32,))
    result = tape.bilinear(lambda x, y: (x * y).sum(), expanded, ones, (), moment=(output,))
    assert scalar.value.lead == 1
    assert scalar.value.terms[scalar.value.lead].coords == {}
    assert expanded.value.terms[expanded.value.lead].coords == {}
    assert result.value.lead == 2


def test_one_linear_map_reduction_then_copy_drops_independence():
    graph = Graph()
    axis = graph.dim("i", width=1)
    layout = Layout(graph, {"i": 1}, virtual=32)
    layout.add_source("W", (axis,))
    tape = Tape(layout)
    w = torch.randn(32, generator=torch.Generator().manual_seed(31), dtype=torch.float64)
    source_node = Node(Series.of(w, Fraction(1, 2), parity=source("W"), coords={"W": {"i"}}),
                       (axis,), w.shape)
    repeated = tape.linear_map(source_node, lambda x: x.sum().expand_as(x), (axis,),
                               forward_map={"i": None}, transpose_map={"i": None},
                               sums=(axis,), reduces=(axis,))
    ones = Node(Series.of(torch.ones_like(w)), (axis,), w.shape)
    result = tape.bilinear(lambda x, y: (x * y).sum(), repeated, ones, (), moment=(axis,))
    assert repeated.value.terms[repeated.value.lead].coords == {}
    assert result.value.lead == 2


def test_smooth_provenance_is_specific_to_each_taylor_order():
    graph = Graph()
    axis = graph.dim("i", width=1)
    layout = Layout(graph, {"i": 1}, virtual=32)
    layout.add_source("S", (axis,))
    tape = Tape(layout)
    leading = torch.randn(32, generator=torch.Generator().manual_seed(32), dtype=torch.float64)
    correction = torch.randn(32, generator=torch.Generator().manual_seed(33), dtype=torch.float64)
    value = Series({Fraction(0): Term(leading, source("S"), {"S": frozenset()}),
                    Fraction(-1, 2): Term(correction, source("S"), {"S": frozenset({"i"})})})
    node = Node(value, (axis,), leading.shape)
    mapped = tape.smooth(lambda x: x, [node], [1], (axis,), odd=True)
    assert mapped.value.terms[0].coords == {}
    assert mapped.value.terms[Fraction(-1, 2)].coords["S"] == {"i"}
    ones = Node(Series.of(torch.ones_like(leading)), (axis,), leading.shape)
    result = tape.bilinear(lambda x, y: (x * y).sum(), mapped, ones, (), moment=(axis,))
    assert result.value.lead == 1


def test_smooth_identity_gradient_sum_uses_only_cotangent_provenance():
    graph = Graph()
    axis = graph.dim("i", width=1)
    layout = Layout(graph, {"i": 1}, virtual=32)
    layout.add_source("S", (axis,))
    tape = Tape(layout)
    scalar = Node(Series.of(torch.tensor(0.0)), (), (), "parameter")
    values = torch.randn(32, generator=torch.Generator().manual_seed(34), dtype=torch.float64)
    varying = Node(Series.of(values, parity=source("S"), coords={"S": {"i"}}), (axis,), values.shape)
    expanded = tape.add(scalar, varying, (axis,))
    mapped = tape.smooth(lambda x: x, [expanded], [1], (axis,), odd=True)
    shared_seed = Series.of(torch.ones_like(values), parity=source("S"), coords={"S": set()})

    tape.backward([(mapped, shared_seed)])

    assert expanded.grad.terms[0].coords == {"S": frozenset()}
    assert scalar.grad.lead == 1
    assert scalar.grad.terms[1].coords == {"S": frozenset()}


def test_linear_map_transpose_preserves_reverse_only_coordinate_provenance():
    graph = Graph()
    axis = graph.dim("i", width=1)
    layout = Layout(graph, {"i": 1}, virtual=32)
    layout.add_source("S", (axis,))
    tape = Tape(layout)
    scalar = Node(Series.of(torch.tensor(0.0)), (), (), "parameter")
    zeros = Node(Series.of(torch.zeros(32, dtype=torch.float64)), (axis,), (32,))
    expanded = tape.add(scalar, zeros)
    mapped = tape.linear_map(expanded, lambda x: x, (axis,), "identity",
                             forward_map={"i": "i"}, transpose_map={"i": "i"})
    varying_seed = Series.of(torch.ones(32, dtype=torch.float64), parity=source("S"), coords={"S": {"i"}})

    tape.backward([(mapped, varying_seed)])

    assert expanded.grad.terms[0].coords == {"S": frozenset({"i"})}
    assert scalar.grad.lead == Fraction(1, 2)


def test_linear_map_requires_both_coordinate_actions_for_deterministic_values():
    tape = Tape(Layout(Graph(), {}, virtual=1))
    node = Node(Series.of(torch.zeros(2, dtype=torch.float64)), ("F",), (2,))
    with pytest.raises(NotImplementedError, match="map: forward and transpose coordinate actions must be declared"):
        tape.linear_map(node, lambda x: x, node.axes, "map")


def test_mixed_independent_and_coherent_axes_have_separate_sum_powers_forward_and_backward():
    graph = Graph()
    independent = graph.dim("independent", width=1)
    coherent = graph.dim("coherent", width=1)
    layout = Layout(graph, {"independent": 1, "coherent": 1}, virtual=32)
    layout.add_source("S", (independent,))
    tape = Tape(layout)
    values = torch.randn(32, generator=torch.Generator().manual_seed(35), dtype=torch.float64)
    vector = Node(Series.of(values, parity=source("S"), coords={"S": {"independent"}}),
                  (independent,), values.shape)
    matrix = tape.linear_map(vector, lambda x: x[:, None].expand(32, 32), (independent, coherent),
                             forward_map={"independent": "independent"},
                             transpose_map={"independent": "independent", "coherent": None},
                             sums=(coherent,))
    ones = Node(Series.of(torch.ones_like(matrix.value.coef(0))), matrix.axes, matrix.shape)
    reduced = tape.bilinear(lambda x, y: (x * y).sum(), matrix, ones, (),
                            moment=(independent, coherent))
    assert reduced.value.lead == Fraction(3, 2)

    scalar = Node(Series.of(torch.tensor(0.0)), (), (), "scalar")
    broadcast = tape.add(scalar, Node(Series.of(torch.zeros_like(matrix.value.coef(0))), matrix.axes, matrix.shape))
    tape.backward([(broadcast, Series.of(torch.ones_like(matrix.value.coef(0)), parity=source("S"),
                                         coords={"S": {"independent"}}))])
    assert scalar.grad.lead == Fraction(3, 2)


def test_linear_map_renames_growing_coordinate_provenance_in_both_directions():
    graph = Graph()
    source_axis = graph.dim("source_axis", width=1)
    target_axis = graph.dim("target_axis", width=1)
    layout = Layout(graph, {"source_axis": 1, "target_axis": 1}, virtual=32)
    layout.add_source("S", (source_axis,))
    tape = Tape(layout)
    values = torch.randn(32, generator=torch.Generator().manual_seed(36), dtype=torch.float64)
    node = Node(Series.of(values, parity=source("S"), coords={"S": {"source_axis"}}),
                (source_axis,), values.shape)
    renamed = tape.linear_map(node, lambda x: x, (target_axis,), "rename",
                              forward_map={"source_axis": "target_axis"},
                              transpose_map={"target_axis": "source_axis"})
    assert renamed.value.terms[0].coords == {"S": frozenset({"target_axis"})}
    ones = Node(Series.of(torch.ones_like(values)), (target_axis,), values.shape)
    reduced = tape.bilinear(lambda x, y: (x * y).sum(), renamed, ones, (), moment=(target_axis,))
    assert reduced.value.lead == Fraction(1, 2)

    tape.backward([(renamed, Series.of(torch.ones_like(values), parity=source("S"),
                                       coords={"S": {"target_axis"}}))])
    assert node.grad.terms[0].coords == {"S": frozenset({"source_axis"})}


def test_reshape_limit_renames_growing_coordinate_provenance_in_both_directions():
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.program import LimitModel

    graph = Graph()
    features = graph.dim("features")
    source_axis = graph.dim("source_axis", width=1)
    target_axis = graph.dim("target_axis", width=1)
    hidden = graph.linear(graph.input("x", features, encoding="dense"), source_axis, "W_in")
    renamed_tensor = graph.reshape(hidden, (target_axis,), "rename")
    graph.loss(renamed_tensor)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"features": 2, "source_axis": 2, "target_axis": 2},
                       virtual=4, sample=16, seed=0)
    values = model.forward(torch.zeros(1, 1, dtype=torch.long),
                           inputs={"x": torch.ones(1, 1, 2)})
    hidden_node = values[("W_in", 0)]
    renamed = values[("rename", 0)]
    assert renamed.value.terms[0].coords == {"W_in__0": frozenset({"target_axis"})}

    ones = Node(Series.of(torch.ones_like(renamed.value.coef(0))), renamed.axes, renamed.shape)
    reduced = model.tape.bilinear(
        lambda x, y: (x * y).sum(-1), renamed, ones, renamed.axes[:-1],
        moment=(target_axis,), name="reduce rename")
    assert reduced.value.lead == Fraction(1, 2)

    reverse = Series.of(torch.ones_like(renamed.value.coef(0)), parity=source("seed"),
                        coords={"seed": {"target_axis"}})
    model.tape.backward([(renamed, reverse)])
    assert hidden_node.grad.terms[0].coords == {"seed": frozenset({"source_axis"})}
    torch.testing.assert_close(hidden_node.grad.coef(0), reverse.coef(0))


def test_chained_provenance_laws_have_calibrated_finite_width_slopes():
    widths = torch.tensor([32.0, 64.0, 128.0, 256.0], dtype=torch.float64)
    independent = [[] for _ in widths]
    repeated = [[] for _ in widths]
    seeds = 128
    for seed in range(seeds):
        gen = torch.Generator().manual_seed(1000 + seed)
        for k, width in enumerate(widths.to(torch.int64)):
            n = int(width)
            a = torch.randn(n, generator=gen, dtype=torch.float64)
            b = torch.randn(n, n, generator=gen, dtype=torch.float64)
            independent[k].append((a * (b.square() - 1)).sum().reshape(1))
            w = torch.randn(n, n, generator=gen, dtype=torch.float64)
            repeated[k].append((w.sum() * n).reshape(1))
    values = [[torch.cat(at_width) for at_width in law] for law in (independent, repeated)]
    for index, (law, exponent) in enumerate(zip(values, (1.0, 2.0))):
        calibration = null_slopes(widths, [seeds] * len(widths), exponent, 4096, 300 + index)
        tolerance = (calibration - exponent).abs().quantile(0.99).item()
        validation = null_slopes(widths, [seeds] * len(widths), exponent, 4096, 400 + index)
        false_alarm = ((validation - exponent).abs() > tolerance).double().mean().item()
        assert 0.005 < false_alarm < 0.02
        assert abs(log_slope(widths, law) - exponent) <= tolerance
        competing = validation + 1.5 - exponent
        rejection = ((competing - exponent).abs() > tolerance).double().mean().item()
        assert rejection > 0.99


def test_a_map_even_in_one_input_keeps_the_parity_of_each_derivative():
    """fn(x, g) = x^2 g, even in x and linear in g (a normaliser's input gradient, `Tape.smooth`'s ``radial``): its value
    has g's parity (x's odd source drops out), a first-order term in a correction of x the parities of g, x and the
    correction multiplied (f' is odd in x), not a generic merge."""
    from tensor_engine.provenance import par_mul
    from tensor_engine.tp.series import smooth
    x = Series({Fraction(0): Term(particles(64, 0), source("U")), Fraction(-1, 2): Term(particles(64, 1), source("V"))})
    g = Series.of(particles(64, 2), 0, source("W"))
    out = smooth(lambda a, b: a * a * b, [x, g], [None, 1], linear=1, even=0)
    assert out.terms[Fraction(0)].parity == source("W")
    assert out.terms[Fraction(-1, 2)].parity == par_mul(par_mul(source("W"), source("U")), source("V"))
    torch.testing.assert_close(out.terms[Fraction(-1, 2)].coef, 2 * x.coef(0) * x.coef(Fraction(-1, 2)) * g.coef(0))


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
    assert (tape.resolution.unresolved, tape.resolution.tested) == (1, 2)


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
    assert law.diagonal().min() > 0 and fluctuation is not None
    assert fluctuation.diagonal().abs().max() == 0 and law.diagonal().tolist() == pytest.approx(((x * x).sum(0) / 30).tolist())
