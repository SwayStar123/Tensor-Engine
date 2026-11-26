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

from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.provenance import OWN, Parity, odd_product, par_mul, source
from tensor_engine.tp.series import UNDETERMINED, Families, Scalar, Series, Term, bilinear, par_merge
from tensor_engine.tp.nulltest import Resolution, resolution_floor, threshold
from tensor_engine.tp.tape import Exact, Layout, Node, Tape, Unknown, exact
from tensor_engine.errors import LimitRefusal
from tests import bands
from tests.tp_checks import assert_decided


def particles(n: int, seed: int) -> torch.Tensor:
    return torch.randn(n, 1, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).mean(0, keepdim=True)


def mean(parity) -> tuple:
    """`series.bilinear`'s moment reading of the particles' mean: the mean itself, a CLT sum (exactly zero) where odd."""
    return 1.0, Fraction(0), odd_product(parity, {})


def test_parts_of_different_parity_stay_apart_and_each_moment_is_exactly_zero():
    """g = g_U + g_W, odd in U and in W respectively, against x even in both: E[g x] = E[g_U x] + E[g_W x] = 0. One merged
    parity (mixed in U and W) cannot say so and samples the mean (about N^-1/2 of the rms); kept apart, the moment is empty."""
    n = 64
    g_u, g_w, x = particles(n, 1), particles(n, 2), particles(n, 3)
    series = Series.of(g_u, 0, source("U")) + Series.of(g_w, 0, source("W"))
    term = series.terms[Fraction(0)]
    assert len(term.parts()) == 2 and torch.equal(term.coef, g_u + g_w)
    assert bilinear(inner, series, Series.of(x, 0), moment=mean).is_zero
    merged = Series({Fraction(0): Term(g_u + g_w, {"U": 0, "W": 0})})           # what one merged parity would carry
    sampled = bilinear(inner, merged, Series.of(x, 0), moment=mean)
    assert not sampled.is_zero and sampled.terms[Fraction(0)].coef.abs().item() > 0


def test_a_weak_even_part_is_not_merged_into_an_odd_slice():
    """Seven slices of one init W (each odd under W and its own key, large) and one weak even part, bound six: the merge
    joins two slices (odd under W both, `series._lost`), so the even part stays apart and its mean against an even x is
    exactly the law-of-large-numbers term, the slices' odd moments dropped. Merging the weakest, as before, joined it to
    a slice: mixed, its mean sampled the slice's noise (a real r^-1 term of a centred mean read as noise, then CLT)."""
    n = 64
    slices = [(particles(n, k) * 10, par_mul(source("W"), source(f"W[{k}]")), Families()) for k in range(7)]
    weak, x = particles(n, 8) * 0.01 + 0.01, particles(n, 9).abs()
    term = Term.of(slices + [(weak, Parity(), Families())])
    assert len(term.parts()) == 6 and any(p == Parity() and torch.equal(c, weak) for c, p, _ in term.parts())
    lln = bilinear(inner, Series({Fraction(0): term}), Series.of(x, 0), moment=mean)
    torch.testing.assert_close(lln.coef(0), inner(weak, x))


def test_mark_init_keeps_the_inits_parts_and_leaves_the_value_unchanged():
    """An output after a step is its init's parts (each its own parity, here two slices) plus one change part of the
    merged parity (`program.mark_init`: bound len(init parts) + MAX_PARTS, so the single change part never merges); the
    series it was given is not mutated (an output's series may be shared)."""
    from tensor_engine.tp.program import mark_init
    a, b, c = particles(8, 1), particles(8, 2), particles(8, 3)
    init = Series({Fraction(0): Term.of([(a, par_mul(source("W"), source("W[0]")), Families()),
                                          (b, par_mul(source("W"), source("W[1]")), Families())])})
    value = Series.of(a + b + c, 0, source("W"))
    marked = mark_init(value, init)
    parts = marked.terms[Fraction(0)].parts()
    assert [p for _, p, _ in parts[:2]] == [p for _, p, _ in init.terms[Fraction(0)].parts()] and len(parts) == 3
    torch.testing.assert_close(parts[2][0], c)
    assert not value.terms[Fraction(0)].comps and torch.equal(marked.terms[Fraction(0)].coef, value.coef(0))


def test_parts_survive_linear_maps_and_products():
    n = 16
    series = Series.of(particles(n, 1), 0, source("U")) + Series.of(particles(n, 2), 0, source("W"))
    doubled = (-series).scale(2.0).map(lambda c: c.reshape(1, n))
    assert len(doubled.terms[Fraction(0)].parts()) == 2
    product = bilinear(lambda a, b: a * b, series, Series.of(particles(n, 3), 0, source("V")))
    odd = sorted(sorted(k for k in p if not k.endswith("~")) for _, p, _ in product.terms[Fraction(0)].parts())
    assert odd == [["U", "V"], ["V", "W"]]


def test_a_clt_fluctuation_is_a_global_constant_for_a_later_coordinatewise_moment():
    """G = sum_i a_i b_i (a odd in S) is one random variable of the limit, even for a later law of large numbers over other
    coordinates: sum_j G h_j = G sum_j h_j, zero exactly when h is odd under a source, whatever G depends on."""
    n = 128
    a, b, h = particles(n, 1), particles(n, 2), particles(n, 3)
    fluct = bilinear(lambda u, v: (u * v).sum(0, keepdim=True), Series.of(a, 0, source("S")), Series.of(b, 0),
                     moment=lambda parity: (1.0, Fraction(1, 2), odd_product(parity, {})), fluctuations=True)
    assert fluct.terms[Fraction(1, 2)].parity == {}
    later = bilinear(lambda g, x: g * x, fluct, Series.of(h, 0, source("T")))
    assert later.terms[Fraction(1, 2)].parity == source("T")
    assert bilinear(inner, later, Series.of(particles(n, 4), 0), moment=mean).is_zero


def _two_axes(virtual: int):
    """A tape over two growing dims i (kept) and j (summed) of base size 1, so a true size is n = r."""
    graph = Graph()
    i, j = graph.dim("i", width=1), graph.dim("j", width=1)
    return Tape(Layout(graph, {"i": 1, "j": 1}, virtual)), i, j


def _reduced(tape, i, j, left, right):
    """Y_i = sum_j left_ij right_ij (a growing output), then T = sum_i Y_i: the limit's series of both."""
    shape = left[0].shape
    nodes = [Node(Series.of(value, 0, parity), (i, j), shape) for value, parity in (left, right)]
    y = tape.bilinear(lambda a, b: (a * b).sum(-1), *nodes, (i,), moment=(j,))
    ones = Node(Series.of(torch.ones(shape[0], dtype=torch.float64)), (i,), (shape[0],))
    return y, tape.bilinear(lambda a, b: (a * b).sum(), y, ones, (), moment=(i,))


def _laws(n: int, gen: torch.Generator) -> dict:
    """Per law, the operands (each with its parity) at n coordinates: S_ij x_j (S fresh along both axes), U_j (1 + B_i)
    (U shared along i, B not a source) and U_j B_i (both sources); their sources are registered on the tape."""
    s, x, u, b = (torch.randn(*shape, generator=gen, dtype=torch.float64) for shape in ((n, n), (n,), (n,), (n,)))
    return {"fresh": (((s, source("S")), (x.expand(n, n), {})), {"S": "ij"}),
            "shared": (((u.expand(n, n), source("U")), ((1 + b)[:, None].expand(n, n), {})), {"U": "j"}),
            "both": (((u.expand(n, n), source("U")), (b[:, None].expand(n, n), source("B"))), {"U": "j", "B": "i"})}


def test_a_growing_output_keeps_its_zero_mean_moment_fluctuation_per_coordinate():
    """Y_i = sum_j S_ij x_j has LLN limit zero at every coordinate and is its CLT fluctuation, r^1/2 per coordinate; S
    stays a source of Y only along i (a derived source), so T = sum_i Y_i is a second CLT (r^1). A source shared along i
    (U_j (1 + B_i) = G (1 + B_i)) leaves Y a global constant times B: T is its law of large numbers (r^3/2), unless B is
    itself a source (U_j B_i: T = G sum_i B_i, r^1). The LLN-only limit drops Y."""
    leads = {"fresh": Fraction(1), "shared": Fraction(3, 2), "both": Fraction(1)}
    for law, lead in leads.items():
        tape, i, j = _two_axes(64)
        operands, dims = _laws(64, torch.Generator().manual_seed(0))[law]
        for key, axes in dims.items():
            tape.layout.add_source(key, [{"i": i, "j": j}[a] for a in axes])
        y, total = _reduced(tape, i, j, *operands)
        assert y.value.lead == Fraction(1, 2) and total.value.lead == lead, law
        assert tape.layout.sources.keys() == dims.keys()      # derived sources are kept apart (`Layout.derived`)
        assert tape.layout.derived == ({"S@i": ("S", frozenset("i"))} if law == "fresh" else {}), law
        (a, _), (b, _) = operands
        torch.testing.assert_close(y.value.coef(Fraction(1, 2)), (a * b).sum(-1) / 8)
    assert tape.layout.along(y.value.terms[Fraction(1, 2)].parity, (i,), ()) == source("B")
    tape.fluctuations = False
    assert _reduced(tape, i, j, *operands)[0].value.is_zero


def test_growing_output_fluctuation_laws_match_finite_width_sums():
    """E[T^2] / n^(2 lead) of the finite sums at n = 32 and 256 against the limit's E[coefficient^2] (V = 64), over
    1024 draws each: the difference of the two mean squares within the band of both. A wrong lead is off by n^1/2."""
    draws = 1024
    for law, lead in {"fresh": 1.0, "shared": 1.5, "both": 1.0}.items():
        gen = torch.Generator().manual_seed(1)
        limit = []
        for _ in range(draws):
            tape, i, j = _two_axes(64)
            operands, dims = _laws(64, gen)[law]
            for key, axes in dims.items():
                tape.layout.add_source(key, [{"i": i, "j": j}[a] for a in axes])
            total = _reduced(tape, i, j, *operands)[1].value
            limit.append(total.coef(Fraction(lead)).square())
        limit = torch.stack(limit)
        for n in (32, 256):
            finite = []
            for _ in range(draws):
                (a, _), (b, _) = _laws(n, gen)[law][0]
                finite.append((torch.dot(a.reshape(-1), b.reshape(-1)) / n ** lead).square())
            finite = torch.stack(finite)
            error = math.hypot(bands.mean(finite.numpy(), tests=6), bands.mean(limit.numpy(), tests=6))
            assert abs(finite.mean() - limit.mean()) <= error, (law, n, finite.mean(), limit.mean())


def test_a_sum_of_a_fluctuation_against_its_own_summands_is_refused():
    """T = sum_ij S_ij x_j Y_i = sum_i Y_i^2 for Y_i = sum_j S_ij x_j (lead 2): parity reads S times S@i as odd (a CLT,
    lead 3/2, coefficient growing like sqrt(V)); the correlation is not represented, so the sum raises. Summing over j
    alone is exact (Y_i^2, even in S@i: the particle sum contains the diagonal)."""
    tape, i, j = _two_axes(16)
    (s, ps), (x, px) = _laws(16, torch.Generator().manual_seed(2))["fresh"][0]
    tape.layout.add_source("S", (i, j))
    y, _ = _reduced(tape, i, j, (s, ps), (x, px))
    pair = Node(Series.of(s * x, 0, ps), (i, j), s.shape)
    copies = Node(y.value.map(lambda c: c[:, None].expand(16, 16)), (i, j), s.shape)
    with pytest.raises(LimitRefusal, match=r"\['S', 'S@i'\]"):
        tape.bilinear(lambda a, b: (a * b).sum(), pair, copies, (), moment=(i, j))
    square = tape.bilinear(lambda a, b: (a * b).sum(-1), pair, copies, (i,), moment=(j,)).value
    torch.testing.assert_close(square.coef(1), y.value.coef(Fraction(1, 2)).square())
    assert square.terms[Fraction(1)].parity == {}


def test_a_selected_coordinate_of_a_source_is_one_draw_not_summed_out():
    """h = W x along a growing d, coordinate 0 selected (a map dropping d, as `reshape`'s ``physical_index``), copied
    along a growing e and averaged over it: the same order-one W_0 x at every width. Only a reduction over d sums W out
    (`Layout._masks`); a selection leaves one draw shared by every particle of the later sum, so the mean is W_0 x."""
    graph = Graph()
    d, e = graph.dim("d", width=1), graph.dim("e", width=1)
    virtual = 64
    tape = Tape(Layout(graph, {"d": 1, "e": 1}, virtual))
    tape.layout.add_source("W", (d,))
    w = particles(virtual, 0).flatten()
    h = Node(Series.of(w, 0, source("W")), (d,), (virtual,), "h")
    picked = tape.linear_map(h, lambda c: c[0], (), "picked")
    copies = tape.linear_map(picked, lambda c: c.expand(virtual), (e,), "copies", sums=(e,))
    total = tape.reduce(copies, (0,), (), "total")
    torch.testing.assert_close(total.value.coef(1), w[0])
    assert tape.refusals == []


def _drop_tape(virtual: int = 16):
    """A tape over growing dims d, e of ``virtual`` particles and h = W x along (d, e), W a source along d."""
    graph = Graph()
    d, e = graph.dim("d", width=1), graph.dim("e", width=1)
    tape = Tape(Layout(graph, {"d": 1, "e": 1}, virtual))
    tape.layout.add_source("W", (d,))
    value = torch.randn(virtual, virtual, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    return tape, d, e, Node(Series.of(value, 0, source("W")), (d, e), (virtual, virtual), "h")


@pytest.mark.parametrize("fn", [lambda c: c.sum(0), lambda c: c[0] - c[1], lambda c: c[0] + 1e-20 * c[1],
                                lambda c: c[0] + 1e-17 * c[5]], ids=["sum", "difference", "absorbed", "absorbed_far"])
def test_a_map_dropping_a_growing_dim_without_selecting_a_coordinate_is_refused(fn):
    """A `linear_map` drop is read as a coordinate selection (one shared draw); a sum or difference over the dropped
    dim is not one, however small a coefficient, so it is refused, not read as the selected coordinate."""
    tape, d, e, h = _drop_tape()
    with pytest.raises(LimitRefusal, match="drops \\['d'\\] without selecting"):
        tape.linear_map(h, fn, (e,), "dropped")


@pytest.mark.parametrize("fn, axes", [(lambda c: c[3], "e"), (lambda c: c.flip(1)[5], "e"),
                                      (lambda c: c[:, 2], "d"), (lambda c: c.flip(0)[:, 7], "d"),
                                      (lambda c: c[::4, 3], "d"), (lambda c: torch.diagonal(c), "d")],
                         ids=["first", "reversed", "second", "flipped", "strided", "diagonal"])
def test_a_genuine_coordinate_selection_is_accepted(fn, axes):
    tape, d, e, h = _drop_tape()
    out = tape.linear_map(h, fn, ({"d": d, "e": e}[axes],), "selected")
    torch.testing.assert_close(out.value.coef(0), fn(h.value.coef(0)))


@pytest.mark.parametrize("fn, selects", [(torch.diagonal, True), (lambda c: c[:, 3], True),
                                         (lambda c: c.sum(1), False)], ids=["diagonal", "column", "row_sum"])
def test_a_map_dropping_one_copy_of_a_repeated_dim_must_select(fn, selects):
    """(d, d) onto (d) drops a d though the name stays: it is checked as a drop (`_selects`), counted per copy."""
    tape, d, e, h = _drop_tape()
    square = Node(Series.of(h.value.coef(0), 0, source("W")), (d, d), h.shape, "square")
    if selects:
        torch.testing.assert_close(tape.linear_map(square, fn, (d,), "kept").value.coef(0), fn(h.value.coef(0)))
    else:
        with pytest.raises(LimitRefusal, match="drops \\['d'\\] without selecting"):
            tape.linear_map(square, fn, (d,), "summed")


def test_a_selection_dropping_both_growing_dims_is_accepted():
    tape, d, e, h = _drop_tape()
    out = tape.linear_map(h, lambda c: c[2, 9], (), "selected")
    torch.testing.assert_close(out.value.coef(0), h.value.coef(0)[2, 9])


@pytest.mark.parametrize("dims, axes, keepdim", [((1,), "j", False), ((1,), "", False), ((), "i", False),
                                                  ((1, 1), "i", False), ((1, -1), "i", False), ((1,), "i", True)],
                         ids=["keeps_the_summed", "drops_the_kept", "sums_nothing", "twice", "twice_negative",
                              "keepdim_rank"])
def test_a_reduce_onto_axes_that_are_not_its_kept_dims_raises(dims, axes, keepdim):
    tape, i, j = _two_axes(8)
    x = Node(Series.of(torch.ones(8, 8, dtype=torch.float64)), (i, j), (8, 8), "x")
    with pytest.raises(ValueError, match="is not onto"):
        tape.reduce(x, dims, tuple({"i": i, "j": j}[a] for a in axes), "total", keepdim)


def test_a_reduce_sums_its_dims_and_derives_over_from_them():
    """The tape builds the sum from its array dims, so ``over`` (its growing ones) cannot disagree with it: a fixed dim
    is summed exactly, a growing one up to its true-sum factor, and a square's two copies of one dim are told apart by
    position."""
    graph = Graph()
    i, j, f, one = (graph.dim("i", width=1), graph.dim("j", width=1), graph.dim("f", width=0),
                    graph.dim("one", width=0))
    tape = Tape(Layout(graph, {"i": 1, "j": 1, "f": 3, "one": 1}, 8))
    value = torch.rand(8, 3, 8, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    x = Node(Series.of(value), (i, f, j), (8, 3, 8), "x")
    torch.testing.assert_close(tape.reduce(x, (1,), (i, j), "fixed").value.coef(0), value.sum(1))
    for node, dims, axes, keepdim in ((x, (1, 2), (i, one, one), True), (Node(Series.of(value[:, 0]), (i, i), (8, 8),
                                                                            "square"), (0,), (i,), False)):
        total = tape.reduce(node, dims, axes, node.name, keepdim)
        (term,) = total.value.terms.values()
        expected = node.value.coef(0).sum(dims, keepdim=keepdim)
        torch.testing.assert_close(term.coef / term.coef.flatten()[0], expected / expected.flatten()[0])
        assert total.shape == expected.shape


def test_derived_sources_belong_to_their_layout_and_an_unregistered_key_is_refused():
    """A derived key is registered on the layout whose sum made it: another layout neither knows it nor masks it, and
    collapsing an unregistered key raises (it is not silently dropped)."""
    tape, i, j = _two_axes(16)
    other, _, _ = _two_axes(16)
    tape.layout.add_source("S", (i, j))
    other.layout.add_source("S", (i, j))
    y, _ = _reduced(tape, i, j, *_laws(16, torch.Generator().manual_seed(4))["fresh"][0])
    assert {key.removesuffix(OWN) for key in y.value.terms[Fraction(1, 2)].parity} == {"S@i"}
    assert other.layout.derived == {} and other.layout.dims("S@i") is None
    assert other.layout.along(source("S@i"), (j,), ()) == source("S@i")         # unregistered: kept, as any such key
    with pytest.raises(ValueError, match="S@i"):
        other.layout.collapsed(source("S@i"), (i,))
    with pytest.raises(ValueError, match="T"):
        tape.layout.collapsed(source("T"), (i,))


def test_a_map_renaming_a_fluctuations_axes_is_refused():
    tape, i, j = _two_axes(8)
    (s, ps), (x, px) = _laws(8, torch.Generator().manual_seed(3))["fresh"][0]
    tape.layout.add_source("S", (i, j))
    y, _ = _reduced(tape, i, j, (s, ps), (x, px))
    with pytest.raises(LimitRefusal, match="S@i"):
        tape.linear_map(y, lambda c: c, (j,), "rename")


def test_a_map_even_in_one_input_keeps_the_parity_of_each_derivative():
    """fn(x, g) = x^2 g, even in x and linear in g (a normaliser's input gradient, `Tape.smooth`'s ``radial``): its value
    has g's parity (x's odd source drops out), a first-order term in a correction of x the parities of g, x and the
    correction multiplied (f' is odd in x), not a generic merge."""
    from tensor_engine.provenance import par_mul
    from tensor_engine.tp.series import smooth
    x = Series({Fraction(0): Term(particles(64, 0), source("U")), Fraction(-1, 2): Term(particles(64, 1), source("V"))})
    g = Series.of(particles(64, 2), 0, source("W"))
    out = smooth(lambda a, b: a * a * b, [x, g], [None, 1], roles=["even", "linear"])
    assert out.terms[Fraction(0)].parity == source("W")
    assert out.terms[Fraction(-1, 2)].parity == par_mul(par_mul(source("W"), source("U")), source("V"))
    torch.testing.assert_close(out.terms[Fraction(-1, 2)].coef, 2 * x.coef(0) * x.coef(Fraction(-1, 2)) * g.coef(0))


def test_a_linear_maps_vjps_derive_the_original_operands_roles():
    """For f(x,z)=x sigmoid(z), dx is independent of x while dz remains linear in x."""
    from tensor_engine.graph import Graph
    from tensor_engine.provenance import par_generic, par_mul
    from tensor_engine.tp.tape import Node
    graph = Graph()
    d = graph.dim("d")
    tape = Tape(Layout(graph, {"d": 4}, 1))
    shape, axes = (8, 4), ("B", d)
    x = Node(Series.of(particles(32, 10).reshape(shape), parity=source("A")), axes, shape, "x")
    z = Node(Series.of(particles(32, 11).reshape(shape), parity=source("B")), axes, shape, "z")
    g = Series.of(particles(32, 12).reshape(shape), parity=source("C"))
    tape.smooth(lambda a, b: a * torch.sigmoid(b), [x, z], [1, None], axes, linear=0)
    gx, gz = tape.entries[-1].vjp(g)
    dx_parity = par_mul(source("C"), par_generic(source("B")))
    assert gx.terms[Fraction(0)].parity == dx_parity
    assert gz.terms[Fraction(0)].parity == par_mul(source("A"), dx_parity)


def test_pool_vjps_preserve_the_declared_values_linearity():
    """Pooling's values VJP is independent of values; its logits and bias VJPs remain linear in them."""
    from tensor_engine.graph import Graph
    from tensor_engine.primitives.pool import pool
    from tensor_engine.tp.tape import Node
    graph = Graph()
    d = graph.dim("d")
    tape = Tape(Layout(graph, {"d": 3}, 1))
    inputs = [
        Node(Series.of(particles(24, 20).reshape(2, 4, 3), parity=source("V")), ("B", "P", d), (2, 4, 3), "v"),
        Node(Series.of(particles(24, 21).reshape(2, 4, 3), parity=source("Z")), ("B", "P", d), (2, 4, 3), "z"),
        Node(Series.of(particles(6, 22).reshape(2, 3), parity=source("Q")), ("K", d), (2, 3), "bias"),
    ]
    tape.smooth(lambda v, z, b: pool(v, z, 2, b), inputs, [1, None, None], ("B", "P", d), linear=0)
    grads = tape.entries[-1].vjp(Series.of(particles(12, 23).reshape(2, 2, 3), parity=source("G")))
    assert "V" not in grads[0].terms[Fraction(0)].parity
    assert grads[1].terms[Fraction(0)].parity["V"] == -1
    assert grads[2].terms[Fraction(0)].parity["V"] == -1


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
    resolution.resolved("tensor", "a", total, second, 400, Fraction(0))
    first = resolution.z_max
    for _ in range(99):
        resolution.resolved("tensor", "b", total, second, 100, Fraction(0))
    assert resolution.families == 100 and resolution.z_max > first and resolution.z_min == first
    assert resolution.epoch >= 1 and resolution.floors["tensor", "a", 0] < resolution.floors["tensor", "b", 0]
    assert resolution.unresolved == resolution.tested == 100 * 1000 and resolution.told == {}     # no mean detected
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


def test_a_repeated_pre_transpose_input_has_no_zdot_but_a_changed_input_keeps_it():
    """Only structurally independent repeated inputs omit Z-dot."""
    from tensor_engine.tp.gaussian import GaussianMatrix
    n = 64
    gen = torch.Generator().manual_seed(7)
    matrix = GaussianMatrix("W", n, n, 1.0, gen)
    x = particles(n, 8)
    y, y_parity = matrix.apply(x, {})
    matrix.apply_t(y, y_parity)
    for seed in range(12):
        matrix.apply(particles(n, seed + 20), {})
    original = matrix._zdot
    matrix._zdot = lambda *args: (_ for _ in ()).throw(AssertionError("independent input reached Z-dot"))
    repeated = matrix.parts(x.clone(), {}, dependencies=frozenset())
    assert repeated.dot is None
    called = False

    def sentinel(*args):
        nonlocal called
        called = True
        return torch.ones_like(x), {}, frozenset()

    matrix._zdot = sentinel
    kept = matrix.parts(x.clone(), {}, dependencies={matrix.family(True)})
    matrix._zdot = original
    assert called
    assert kept.dot is not None


def test_zdot_inherits_fed_dependencies_before_reuse_by_another_matrix():
    """A fed vector's family dependence follows a Z-dot through a second matrix application."""
    from tensor_engine.tp.gaussian import GaussianMatrix
    n = 64
    gen = torch.Generator().manual_seed(31)
    a = GaussianMatrix("A", n, n, 1.0, gen)
    b = GaussianMatrix("B", n, n, 1.0, gen)
    seed = particles(n, 32)
    a_leaf = a.parts(particles(n, 34), {}, transpose=True, dependencies=frozenset()).hat
    b_leaf = b.parts(seed, {}, transpose=True, dependencies=frozenset()).hat
    a.parts(b_leaf[0], b_leaf[1], transpose=True, dependencies=b_leaf[2])
    a_parts = a.parts(a_leaf[0] + 0.1 * particles(n, 33), a_leaf[1], dependencies=a_leaf[2])
    zdot, zdot_parity, zdot_dependencies = a_parts.dot
    assert b.family(True) in zdot_dependencies

    reused = zdot + 0.1 * b_leaf[0]
    reused_parity = par_merge(zdot_parity, b_leaf[1])
    first = b.parts(reused, reused_parity, dependencies=zdot_dependencies)
    kept = b.parts(reused.clone(), reused_parity, dependencies=zdot_dependencies)
    assert first.dot is not None and kept.dot is not None


def test_zdot_raw_moment_sems_match_repeated_monte_carlo_variation():
    from tensor_engine.tp.gaussian import GaussianMatrix
    estimates, errors = [], []
    for seed in range(48):
        gen = torch.Generator().manual_seed(seed)
        matrix = GaussianMatrix("W", 512, 512, 1.0, gen, independent_coordinate_samples=True)
        x0 = torch.randn(512, 1, generator=gen, dtype=torch.float64)
        y = torch.randn(512, 1, generator=gen, dtype=torch.float64)
        leaf, parity = matrix.apply_t(y, {})
        matrix.parts(x0 + 0.01 * leaf, parity, dependencies={matrix.family(True)})
        record = matrix.zdot_raw_moment_standard_errors[-1]
        assert (record.direction, record.application) == ("forward", 0)
        estimates.append(float(record.estimates[0, 0]))
        errors.append(float(record.standard_errors[0, 0]))
    empirical = torch.tensor(estimates).std()
    reported = torch.tensor(errors).square().mean().sqrt()
    assert float(empirical / reported) == pytest.approx(1.0, abs=0.3)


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


def _dict_mul(p, q):
    return {s: p.get(s, 1) * q.get(s, 1) for s in p.keys() | q.keys() if p.get(s, 1) * q.get(s, 1) != 1}


def _dict_merge(p, q):
    out = {s: p.get(s, 1) if p.get(s, 1) == q.get(s, 1) else 0 for s in p.keys() | q.keys()}
    return {s: v for s, v in out.items() if v != 1}


def test_bit_mask_parities_and_families_follow_the_dict_and_set_algebra():
    """`Parity` and `Families` are bit masks; every operation agrees with the plain dict / frozenset definitions on
    random parities over sources and their own-values keys (absent: even, -1: odd, 0: mixed)."""
    from tensor_engine.provenance import (OWN, Parity, odd_product, odd_sources, par_even, par_generic, par_mul,
                                          shared_sources, without_own)
    from tensor_engine.tp.series import Families
    names = [f"S{i}" for i in range(7)] + [f"S{i}{OWN}" for i in range(7)]
    gen = torch.Generator().manual_seed(0)

    def draw():
        values = torch.randint(0, 3, (len(names),), generator=gen).tolist()
        return {s: v - 1 for s, v in zip(names, values) if v != 2}
    for _ in range(200):
        p, q = draw(), draw()
        assert dict(Parity.of(p)) == p and len(Parity.of(p)) == len(p)
        assert dict(par_mul(p, q)) == _dict_mul(p, q) and dict(par_merge(p, q)) == _dict_merge(p, q)
        assert dict(par_generic(p, q)) == {s: 0 for s in p.keys() | q.keys()}
        assert dict(par_even(p)) == {s: v for s, v in p.items() if v == 0}
        assert dict(without_own(p)) == {s: v for s, v in p.items() if not s.endswith(OWN)}
        odd = sorted(s for s in p.keys() | q.keys() if p.get(s, 1) * q.get(s, 1) == -1)
        assert odd_sources(p, q) == odd and odd_product(p, q) == bool(odd)
        assert shared_sources(p, q) == sorted(p.keys() & q.keys())
        a, b = frozenset((s, True) for s in p), frozenset((s, False) for s in q)
        assert frozenset(Families.of(a) | b) == a | b and frozenset(Families().union(a, b)) == a | b
        assert all((s, True) in Families.of(a) for s in p) and ("absent", True) not in Families.of(a)
    for bad in ({"S0": 1}, {"S0": False}, {("S0", True): -1}):
        with pytest.raises(ValueError):
            Parity.of(bad)


def test_bit_masks_compare_and_hash_by_content():
    """Equal entries built in any order are equal and hash alike. A parity equals any mapping of its entries (a dict is
    unhashable, so no hashed key mixes the two); a family set never equals a frozenset, whose hash differs, so the two
    stay apart as keys."""
    from tensor_engine.provenance import Parity
    from tensor_engine.tp.gaussian import _Basis
    from tensor_engine.tp.series import Families
    p, q = Parity.of({"A": -1, "B": 0}), Parity.of({"B": 0, "A": -1})
    assert p == q and hash(p) == hash(q)
    assert p == {"A": -1, "B": 0} and {"A": -1, "B": 0} == p and p != {"A": -1} and p != {"A": -1, "B": -1}
    f = Families.of([("A", True), ("B", False)])
    assert f == Families.of([("B", False), ("A", True)]) and f != frozenset(f)
    assert len({p: 1, q: 2, f: 3, frozenset(f): 4}) == 3
    basis = _Basis(4, torch.float64, zero_odd=True)      # a dict and its Parity share one parity slot
    assert basis._parity_index({"A": -1}) == basis._parity_index(Parity.of({"A": -1})) == 0 and len(basis.parities) == 1
    assert basis._parity_index(None) == 1 and basis._parity_index({}) == 2 and basis.parities[2] == Parity()


_PICKLE_SCRIPT = """
import pickle, sys
from tensor_engine.provenance import Parity, par_mul
from tensor_engine.tp.series import Families
if sys.argv[1] == "dump":
    Parity.of({"pad": -1})
    sys.stdout.buffer.write(pickle.dumps((Parity.of({"A": -1, "B~": 0}), Families.of([("A", True)]))))
else:
    Parity.of({"B~": -1, "Z": 0, "A": 0})            # another registration order in this process
    Families.of([("Z", False)])
    parity, families = pickle.loads(sys.stdin.buffer.read())
    assert dict(parity) == {"A": -1, "B~": 0}, dict(parity)
    assert frozenset(families) == {("A", True)}, frozenset(families)
    assert dict(par_mul(parity, {"A": -1})) == {"B~": 0}
"""


def test_bit_masks_pickle_by_entries_across_processes():
    """A raw mask means something only in the registry that made it: a pickle written by one process is read
    correctly by another that registered the names in a different order."""
    import subprocess
    import sys
    dumped = subprocess.run([sys.executable, "-c", _PICKLE_SCRIPT, "dump"], capture_output=True, check=True).stdout
    subprocess.run([sys.executable, "-c", _PICKLE_SCRIPT, "load"], input=dumped, capture_output=True, check=True)


def _shared_pair(shared: bool):
    """x = W u, y = W2 v with u = E1 c, v = E2 c independent init vectors, W2 = W or independent; s = x . y / sqrt(d)."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.exponents import ONE
    g = Graph()
    s, d, c = g.dim("scalar"), g.dim("d", width=1), g.dim("classes")
    x = g.input("x", s, encoding="dense")
    a = g.linear(g.linear(x, d, "E1"), d, "W")
    b = g.linear(g.linear(x, d, "E2"), d, "W2", **({"shared": "W"} if shared else {}))
    g.contract(a, b, over=d, name="score", scale=ONE)
    g.loss(g.linear(g.add(a, b, "ab"), c, "head"), CROSS_ENTROPY)
    der = derive_for(g, SGD)
    return g, der, parameterize(der, SGD), SGD


@pytest.mark.parametrize("shared", [False, True])
def test_one_matrix_applied_to_two_independent_vectors_has_no_lln_term_and_its_clt_is_reported(shared):
    """W_ij iid N(0, 1/d), u, v independent N(0, I_d). Given u, v, row i contributes (W u)_i (W v)_i, a product of jointly
    Gaussian entries of covariance u.v / d, so x . y has mean u.v and variance ((u.u)(v.v) + (u.v)^2) / d; unconditionally
    d^-1/2 x . y has mean 0 and variance (d^2 + d) / d^2 + Var(u.v) / d = 2 + 1/d (with independent W2: 1). The limit has
    no law-of-large-numbers term (x . y is odd under E1's flip, which W sums out) and a CLT term of variance 2, whose
    between-row part the particle contraction (variance 1) lacks: it is the score's floor, so the score is undetermined
    and refused (`series.UNDETERMINED`), with no sampled mean. With an independent W2 the particle contraction is the CLT term, at the derived order of x and y times
    a zero-mean sum over d (`claim_bridge.sum_power`). The second moment is the claim
    SHARED_MATRIX_READOUT_SECOND_MOMENT (`claims/clt.py`): E F^2 = 1 + (d_out + 1) / d_in shared, 1 independent."""
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.claim_bridge import sum_power
    g, der, rules, sgd = _shared_pair(shared)
    clt = der.forward["W"].get("width") + der.forward["W2"].get("width") + sum_power(1, zero_mean=True)
    for seed in range(3):
        model = LimitModel(g, der, rules, sgd, {"scalar": 1, "d": 1, "classes": 2}, virtual=64, sample=16, seed=seed)
        score = model.forward(torch.zeros(1, 1, dtype=torch.long),
                              inputs={"x": torch.ones(1, 1, 1, dtype=torch.float64)})[("score", 0)].value
        refused = [i for i in model.refusals if i == f"score@0: {UNDETERMINED}"]
        assert (score.undetermined, bool(refused)) == (shared, shared)
        assert set(score.terms) == (set() if shared else {clt})
        if shared:
            assert score.floor.order == clt


@pytest.mark.parametrize("shared", [False, True])
def test_a_refusal_opens_only_the_rows_reading_it(shared):
    """The shared-matrix pair's CLT is refused (undetermined: its floor, against a true variance of 2) at ``score``, which
    no row reads (it has no claim): `compare` states it and opens no row. After the step the head's pair CLT is its
    floor, below the order its change is read at: decided, as every row is, as in the independent-matrix control."""
    from tensor_engine.tp.compare import OPEN_KINDS, compare
    g, der, rules, sgd = _shared_pair(shared)
    labels = torch.zeros(1, 1, dtype=torch.long)
    rows = compare(g, der, rules, sgd, {"scalar": 1, "d": 1, "classes": 2}, labels, labels, 1, base_lr=0.02, virtual=64,
                   sample=16, inputs={"x": torch.ones(1, 1, 1, dtype=torch.float64)})
    refused = {(r.quantity, r.name, r.step) for r in rows if r.kind == "refused" and r.quantity != "limit"}
    assert "refused" in OPEN_KINDS
    assert refused == set()
    assert [r.verdict.split(":")[1] for r in rows if r.name == "refusal"] == ([" score@0"] if shared else [])
    assert all(UNDETERMINED in r.verdict for r in rows if r.name == "refusal")
    assert_decided([r for r in rows if (r.quantity, r.name, r.step) not in refused and r.quantity != "limit"])


def test_a_smooth_map_onto_other_growing_dims_that_loses_a_source_is_refused():
    """`Tape._keeps_axes`: the same refusal for a smooth map, and an unregistered source key raises."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.program import LimitModel
    graph = Graph()
    scalar, d, e = graph.dim("scalar"), graph.dim("d", width=1), graph.dim("e", width=1)
    graph.loss(graph.linear(graph.input("x", scalar, encoding="dense"), d, "W"), CROSS_ENTROPY)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, {"scalar": 1, "d": 1, "e": 1}, virtual=64)
    u = model.forward(torch.zeros(1, 1, dtype=torch.long), inputs={"x": torch.ones(1, 1, 1, dtype=torch.float64)})[
        ("W", 0)]
    with pytest.raises(LimitRefusal, match="loses"):
        model.tape.smooth(torch.tanh, [u], [None], (*u.axes[:2], e), name="renamed")
    with pytest.raises(ValueError, match="not a registered source"):
        model.layout.keeps_unmapped_axes(Series.of(torch.ones(1), 0, {"nowhere": -1}), frozenset({"d"}), "x")


def test_a_drop_that_is_no_sum_is_refused_and_a_sum_or_a_kept_axis_is_not():
    """A smooth map or bilinear that loses a growing dim a source varies along, outside its `moment`, would be read as
    summed out (`Layout._masks`): refused (without `_keeps_axes` the first call returns). The same ops keeping the axes,
    or summing the dim in their `moment`, are not (the depth_read keys / mix bilinears run in `test_attnres_limit`)."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.program import LimitModel
    graph = Graph()
    scalar, d = graph.dim("scalar"), graph.dim("d", width=1)
    graph.loss(graph.linear(graph.input("x", scalar, encoding="dense"), d, "W"), CROSS_ENTROPY)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, {"scalar": 1, "d": 1}, virtual=64)
    u = model.forward(torch.zeros(1, 1, dtype=torch.long), inputs={"x": torch.ones(1, 1, 1, dtype=torch.float64)})[
        ("W", 0)]
    with pytest.raises(LimitRefusal, match="without summing"):
        model.tape.smooth(lambda a: a.sum(-1), [u], [None], u.axes[:2], name="dropped")
    with pytest.raises(LimitRefusal, match="without summing"):
        model.tape.bilinear(lambda a, b: (a * b).sum(-1), u, u, u.axes[:2], name="dropped bilinear")
    model.tape.smooth(torch.tanh, [u], [None], u.axes, name="kept")
    model.tape.bilinear(lambda a, b: (a * b).sum(-1), u, u, u.axes[:2], moment=(d,), shift=-1, name="summed")


def test_a_map_onto_other_growing_dims_that_loses_a_source_is_refused():
    """A rename of a dim a source varies along leaves the source's key on axes it no longer has, which `_masks` would
    read as summed out; only a sum drops a source's dims (a fused projection's slice is such a map)."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.program import LimitModel
    graph = Graph()
    scalar, d, e = graph.dim("scalar"), graph.dim("d", width=1), graph.dim("e", width=1)
    graph.loss(graph.linear(graph.input("x", scalar, encoding="dense"), d, "W"), CROSS_ENTROPY)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, {"scalar": 1, "d": 1, "e": 1}, virtual=64)
    u = model.forward(torch.zeros(1, 1, dtype=torch.long), inputs={"x": torch.ones(1, 1, 1, dtype=torch.float64)})[
        ("W", 0)]
    with pytest.raises(LimitRefusal, match="loses"):
        model.tape.linear_map(u, lambda c: c.clone(), (*u.axes[:2], e), "renamed")


@pytest.mark.parametrize("rows", [4, 64])
def test_an_unseen_tokens_logits_after_a_step_have_no_sampled_mean(rows):
    """Train one SGD step on token 0, read the logits of token 1. Each embedding row is its own source
    (`LimitModel._slices`, whatever their count: the law is invariant under flipping any one row), so token 1's
    features are odd under row 1's flip and every update's features (token 0's) are even under it: each moment between
    them, through W or summed out before the head, has an exactly zero LLN term (with one source per embedding the head
    update's moment sampled a mean of order V^-1/2 at r^0)."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.program import LimitModel
    g = Graph()
    vocab, d, c = g.dim("vocab"), g.dim("d", width=1), g.dim("classes")
    h = g.act(g.linear(g.input("tok", vocab), d, "E"), "tanh", name="h0")
    h = g.act(g.linear(h, d, "W"), "tanh", name="h1")
    g.loss(g.linear(h, c, "head"), CROSS_ENTROPY)
    der = derive_for(g, SGD)
    rules = parameterize(der, SGD)
    for seed in range(3):
        model = LimitModel(g, der, rules, SGD, {"vocab": rows, "d": 1, "classes": 2}, base_lr=0.5, virtual=64,
                           seed=seed)
        model.train(torch.tensor([[0]]), torch.tensor([[1]]), 1)
        logits = model.forward(torch.tensor([[1]]), step=1)[("head", 0)]
        # the head update's moment with token 1's features is summed out (no LLN term); its CLT is not represented and
        # lands at r^-1/2 too, so that order is the floor: undetermined (master kept r^-1/2 and refused it alike)
        assert logits.value.undetermined and logits.value.floor.order == Fraction(-1, 2)
        assert logits.refused == {f"head@0: {UNDETERMINED}"}
        assert f"E__0[{rows - 1}]" in model.layout.sources


def _moe_trace():
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.primitives.route import moe_block
    from tensor_engine.tp.program import LimitModel
    g = moe_block("sigmoid", shared_act="softplus")
    base = {"vocab": 16, "d_model": 16, "ff": 16, "experts": 8, "topk": 2, "shared_ff": 16}
    gen = torch.Generator().manual_seed(0)
    tokens, targets = torch.randint(0, 16, (1, 2), generator=gen), torch.randint(0, 16, (1, 2), generator=gen)
    der = derive_for(g, SGD, init_independent_of=("depth",))
    return LimitModel(g, der, parameterize(der, SGD), SGD, base, base_lr=0.5, virtual=32, sample=256).train(
        tokens, targets, 2)


def _self_scores(via: str) -> Graph:
    """Scores h_i . h_j of a width-n linear h of dense inputs, a top-2 over keys selected by them directly, through an
    add, a fixed offset (an exact constant: `Node.leaf`), or a softmax over the keys."""
    g = Graph()
    feats, d = g.dim("feats"), g.dim("d", width=1)
    h = g.linear(g.input("x", feats, encoding="dense"), d, "W")
    s = g.contract(h, h, over=d, name="s")
    selector = {"direct": s, "add": g.add(s, s, "sum"), "offset": g.offset(s, "shifted", value=1.0),
                "softmax": g.softmax(s, "p", mask="none")}[via]
    g.loss(g.keymask(s, "kept", "topk", selector=selector, count=2), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("via", ["direct", "add", "offset", "softmax"])
def test_a_selection_decided_by_monte_carlo_noise_is_reported(via):
    """Self scores sample even LLN moments without a coordinate covariance certificate. A larger particle count or
    orthogonal inputs do not supply one; every selector reports unknown noise, including through add and offset."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.select import UNTRACKED
    g = _self_scores(via)
    der = derive_for(g, SGD)
    overlapping = torch.tensor([[[1., 0, 0, 0], [.9, .4, 0, 0], [.5, .3, .8, 0], [.1, .2, .3, .9]]], dtype=torch.float64)
    orthogonal = torch.eye(4, dtype=torch.float64)[None]
    expected = f"kept: {UNTRACKED} s@0: sampled_contraction_covariance"     # the root, through every map
    cases = {"overlapping, 64 particles": (overlapping, 64),
             "overlapping, 16384 particles": (overlapping, 16384),
             "orthogonal, 64 particles": (orthogonal, 64)}
    for case, (x, virtual) in cases.items():
        model = LimitModel(g, der, parameterize(der, SGD), SGD, {"feats": 4, "d": 1}, virtual=virtual)
        model.forward(torch.zeros(1, 4, dtype=torch.long), inputs={"x": x})
        assert [i.startswith(expected) for i in model.refusals] == [True], (case, model.refusals)


def test_a_selection_tied_in_every_kept_order_is_refused():
    """Identical rows give identical scores, tied in every order: `select.TIED` is a refusal (were it a stated issue
    again, `model.refusals` would lack it)."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.select import TIED
    g = _self_scores("direct")
    der = derive_for(g, SGD)
    x = torch.tensor([[[1., 0, 0, 0]] * 4], dtype=torch.float64)
    model = LimitModel(g, der, parameterize(der, SGD), SGD, {"feats": 4, "d": 1}, virtual=64)
    model.forward(torch.zeros(1, 4, dtype=torch.long), inputs={"x": x})
    assert any(TIED in i for i in model.refusals), model.refusals


def test_an_untracked_selector_refuses_the_rows_reading_the_selection():
    """`compare` on a run whose selection reads sampled scores (`select.UNTRACKED`): the selection's forward, every
    gradient (the loss reads it), hence every update and change, are refused; the forward rows before it are decided."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.compare import compare
    from tensor_engine.tp.select import UNTRACKED
    g = _self_scores("direct")
    der = derive_for(g, SGD)
    x = torch.tensor([[[1., 0, 0, 0], [.9, .4, 0, 0], [.5, .3, .8, 0], [.1, .2, .3, .9]]], dtype=torch.float64)
    tokens = torch.zeros(1, 4, dtype=torch.long)
    rows = compare(g, der, parameterize(der, SGD), SGD, {"feats": 4, "d": 1}, tokens, tokens, 1, base_lr=0.02,
                   virtual=64, sample=16, inputs={"x": x})
    refused = {(r.quantity, r.name, r.step) for r in rows if r.kind == "refused" and r.quantity != "limit"}
    decided = {(r.quantity, r.name, r.step) for r in rows if r.kind != "refused"}
    assert {key for key in refused if key[0] == "forward"} == {("forward", "kept", 0)}
    assert {"grad", "update", "delta"} <= {q for q, _, _ in refused} and not {"grad", "update", "delta"} & {
        q for q, _, _ in decided}
    assert {("forward", name, 0) for name in ("W", "s")} <= decided
    assert any(r.quantity == "limit" and UNTRACKED in r.verdict for r in rows)


@pytest.mark.parametrize("virtual", [64, pytest.param(16384, marks=pytest.mark.slow)])
def test_a_trained_runs_selection_reports_unproved_coordinate_covariance(virtual):
    """Frozen selector ancestors after one SGD step still have no coordinate covariance certificate."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.select import UNTRACKED
    g = Graph()
    feats, d, out = g.dim("feats"), g.dim("d", width=1), g.dim("out")
    h = g.linear(g.input("x", feats, encoding="dense"), d, "W")
    s = g.contract(h, h, over=d, name="s")
    g.loss(g.keymask(s, "kept", "topk", selector=s, count=2), CROSS_ENTROPY)
    g.loss(g.linear(g.act(h, "tanh", name="a"), out, "head"), CROSS_ENTROPY)
    g.freeze("W")
    der = derive_for(g, SGD)
    x = torch.tensor([[[1., 0, 0, 0], [.9, .4, 0, 0], [.5, .3, .8, 0], [.1, .2, .3, .9]]], dtype=torch.float64)
    tokens = torch.zeros(1, 4, dtype=torch.long)
    model = LimitModel(g, der, parameterize(der, SGD), SGD, {"feats": 4, "d": 1, "out": 2}, virtual=virtual)
    trace = model.train(tokens, tokens, 1, inputs={"x": x})
    assert trace.updates[0]["head__0"] is not None and trace.updates[0]["W__0"] is None
    model.refusals.clear()
    model.forward(tokens, step=1, inputs={"x": x})
    assert [i.startswith(f"kept: {UNTRACKED} s@0: sampled_contraction_covariance") for i in model.refusals] == [True]


@pytest.mark.parametrize("uncertain", [False, True])
def test_fixed_maps_and_products_preserve_uncertainty_states(uncertain):
    tape = Tape(Layout(Graph(), {}, 1))
    x = Node.leaf(Series.of(torch.ones(64, dtype=torch.float64)), ("F",), (64,), "x")
    if uncertain:
        x.set_noise(lambda: Unknown("sampled_contraction_covariance"))
    selected = tape.linear_map(x, lambda c: c[:1] - 0.5 * c[12:13], ("F",), "difference")
    product = tape.bilinear(torch.mul, selected, selected, ("F",))
    for node in (selected, product):
        assert isinstance(node.noise(), Unknown if uncertain else Exact)
        if uncertain:
            assert node.noise().where == "sampled_contraction_covariance"


def test_a_shared_graphs_noise_is_computed_once_per_node():
    tape = Tape(Layout(Graph(), {}, 1))
    s = Node(Series.of(torch.ones(1, dtype=torch.float64)), ("F",), (1,), "s")
    reads = []
    s.set_noise(lambda: reads.append(1) or Unknown("sampled_contraction_covariance"))
    for i in range(40):
        s = tape.add(s, s, f"s{i}")
    assert s.noise() == Unknown("sampled_contraction_covariance")
    assert len(reads) == 1


@pytest.mark.parametrize("fn, degree, x", [(torch.tanh, None, [10.0, 11.0]), (torch.sigmoid, None, [10.0, 11.0]),
                                         (torch.relu, 1, [3.0, -0.5]),
                                         (torch.nn.functional.softplus, None, [20 - 1e-12, 20 + 1e-12])])
@pytest.mark.parametrize("uncertain", [False, True])
def test_entrywise_maps_keep_unknown_inputs_unproved(fn, degree, x, uncertain):
    tape = Tape(Layout(Graph(), {}, 1))
    node = Node.leaf(Series.of(torch.tensor([x], dtype=torch.float64)), ("B", "F"), (1, 2), "x")
    if uncertain:
        node.set_noise(lambda: Unknown("sampled_contraction_covariance"))
    y = tape.smooth(fn, [node], [degree], node.axes, name="f")
    assert isinstance(y.noise(), Unknown if uncertain else Exact)
    if uncertain:
        assert y.noise().where == "sampled_contraction_covariance"


def test_identical_sampled_contributions_require_a_coordinate_covariance_certificate():
    """Repeated moments of h = (1 + r^-1/2 + r^-1) u cannot claim independent samples from axis counts."""
    from tensor_engine.tp.tape import Unknown
    graph = Graph()
    d = graph.dim("d", width=1)
    virtual = 4096
    tape = Tape(Layout(graph, {"d": 1}, virtual))
    u = particles(virtual, 0).flatten()
    value = sum((Series.of(u, Fraction(e, 2)) for e in (0, -1, -2)), Series())
    h = Node(value, (d,), (virtual,), "h")
    h.set_noise(exact)
    dot = tape.bilinear(lambda a, b: (a * b).sum(0, keepdim=True), h, h, ("B",), moment=(d,), name="dot")
    error = dot.noise()
    assert isinstance(error, Unknown)
    assert "sampled_contraction_covariance" in error.where


def test_expanded_coordinates_do_not_count_as_independent_contraction_samples():
    """h_de = u_d: mean_de h^2 is mean_d u^2, with sd sqrt(2/V), rather than O(1/V)."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.select import refuse_untracked
    from tensor_engine.tp.tape import Unknown
    graph = Graph()
    scalar, d, e = graph.dim("scalar"), graph.dim("d", width=1), graph.dim("e", width=1)
    h = graph.linear(graph.input("x", scalar, encoding="dense"), d, "W")
    graph.loss(h, CROSS_ENTROPY)
    derivation = derive_for(graph, SGD)
    virtual = 64
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"scalar": 1, "d": 1, "e": 1}, virtual=virtual)
    values = model.forward(torch.zeros(1, 1, dtype=torch.long),
                           inputs={"x": torch.ones(1, 1, 1, dtype=torch.float64)})
    u = values[("W", 0)]
    copies = model.tape.linear_map(u, lambda c: c.unsqueeze(-1).expand(1, 1, virtual, virtual),
                                   (*u.axes, e), "copies", sums=(e,))
    q = model.tape.bilinear(lambda a, b: (a * b).sum((-1, -2)), copies, copies, u.axes[:2],
                            moment=(d, e), shift=-2, name="Q")
    torch.testing.assert_close(q.value.coef(2 * u.value.lead), u.value.coef(u.value.lead).square().mean(-1))
    noise = q.noise()
    assert isinstance(noise, Unknown)
    assert "sampled_contraction_covariance" in noise.where
    refused = []
    refuse_untracked(q, refused.append, "Q")
    assert len(refused) == 1 and "sampled_contraction_covariance" in refused[0]


def test_a_noisy_tie_above_the_deciding_order_is_refused():
    """sin(q +- r^-1/2) of one sampled mean q copied into two scores: order 0 ties (sin q), the deciding order -1/2 is
    +-cos q, whose sign the unknown coefficient q decides (cos 1.5 > 0 > cos 1.7). The unknown state survives the map."""
    from tensor_engine.tp.select import refuse_untracked
    half = Fraction(-1, 2)
    tape = Tape(Layout(Graph(), {}, 1))
    q = Node(Series.of(torch.full((1, 2), 1.5, dtype=torch.float64)) + Series.of(
        torch.tensor([[1.0, -1.0]], dtype=torch.float64), half), ("B", "F"), (1, 2), "q")
    q.set_noise(lambda: Unknown("sampled_contraction_covariance"))
    y = tape.smooth(torch.sin, [q], [None], ("B", "F"), name="sin")
    refused = []
    refuse_untracked(y, refused.append, "y")
    assert len(refused) == 1


def test_cancelled_common_coefficients_keep_unknown_uncertainty_in_selection():
    """sin(q + r^-1/2 [1,-1]) - sin(q): a noisy q can reverse the remaining cos(q) gap."""
    from tensor_engine.tp.select import refuse_untracked, topk_mask
    from tensor_engine.tp.series import Scalar
    half = Fraction(-1, 2)
    tape = Tape(Layout(Graph(), {}, 1))

    def scores(mean, error):
        q = Node(Series.of(torch.full((1, 2), mean, dtype=torch.float64)), ("B", "F"), (1, 2), "q")
        q.set_noise(lambda: Unknown("sampled_contraction_covariance") if error else exact())
        delta = Node.leaf(Series.of(torch.tensor([[1.0, -1.0]], dtype=torch.float64), half), q.axes, q.shape)

        def sine(x):
            return tape.smooth(torch.sin, [x], [None], q.axes)

        return tape.add(sine(tape.add(q, delta)), tape.scale(sine(q), Scalar(-1.0)))

    sampled, true = scores(1.5, 0.2), scores(1.7, 0.0)
    assert Fraction(0) not in sampled.value.terms and isinstance(sampled.noise(), Unknown)
    refused, quiet = [], []
    refuse_untracked(sampled, refused.append, "sampled")
    refuse_untracked(true, quiet.append, "true")
    assert len(refused) == 1 and quiet == []
    assert topk_mask(sampled.value, 1, -1, (1, 2))[0].tolist() == [[True, False]]
    assert topk_mask(true.value, 1, -1, (1, 2))[0].tolist() == [[False, True]]


def test_entries_equal_up_to_rounding_tie_in_a_selection():
    """Two scores one rounding apart (relative 1e-14, `series.ROUNDING`) tie for the top-1, counted as a tie, and their
    gap is not read as a decided one."""
    from tensor_engine.tp.select import topk_mask
    value = Series.of(torch.tensor([[1.0, 1.0 + 1e-14, 0.5]], dtype=torch.float64))
    assert topk_mask(value, 1, -1, (1, 3))[1] == 1


def test_a_selection_its_rounding_decides_is_a_tie():
    """Two entries tie to rounding at order 0 and the first is larger at r^-1/2; the exact sort ranks the second first
    (its rounding up): the selection rests on rounding, so it is counted as a tie, not read as decided at r^-1/2."""
    from tensor_engine.tp.select import topk_mask
    value = Series({Fraction(0): Term(torch.tensor([[1.0, 1.0 + 1e-14, 0.5]], dtype=torch.float64), {}),
                    Fraction(-1, 2): Term(torch.tensor([[0.2, 0.1, 0.0]], dtype=torch.float64), {})})
    chosen, ties = topk_mask(value, 1, -1, (1, 3))
    assert chosen.tolist() == [[False, True, False]] and ties == 1


def test_a_router_row_never_selected_has_no_order_0_score_and_ranks_by_its_fresh_readout():
    """moe_block, 8 experts, two SGD steps in the limit. A router row the limit never selected has zero score gradient,
    so it stays at its init, and every feature the stream holds is even under its flip (`LimitModel._slices`): its logit
    has no order-0 term, and within the order-0 tie the lexicographic top-k (`select.topk_mask`) ranks such rows by their
    r^-1/2 fresh-readout coefficients (with one source per router, its order 0 was a sampled mean of order V^-1/2 that
    ranked them)."""
    from tensor_engine.tp.select import topk_mask
    experts, k = 8, 2
    trace = _moe_trace()
    logits = [trace.values[t][("W_router", 0)] for t in range(3)]
    shape = tuple(logits[2].terms[logits[2].lead].coef.shape)
    used = torch.zeros(experts, dtype=torch.bool)
    for value in logits[:2]:
        used |= topk_mask(value, k, -1, shape)[0].reshape(-1, experts).any(0)
    unused = (~used).nonzero().flatten()
    assert len(unused) > 1

    def order(e):
        t = logits[2].terms.get(Fraction(e))
        return torch.zeros(shape, dtype=torch.float64) if t is None else t.coef.expand(shape).reshape(-1, experts)
    assert not bool(order(0)[:, unused].any()) and bool(order(Fraction(-1, 2))[:, unused].all())
    chosen = topk_mask(logits[2], k, -1, shape)[0].reshape(-1, experts)
    fresh = order(Fraction(-1, 2))
    compared = 0
    for row in range(chosen.shape[0]):
        picked, passed = unused[chosen[row, unused]], unused[~chosen[row, unused]]
        if len(picked) and len(passed):
            assert fresh[row, picked].min() > fresh[row, passed].max()
            compared += 1
    assert compared        # some position selects a never-selected row over another


def _scores_refused(g):
    """A refused score (the shared-matrix pair's unrepresented CLT: undetermined) of dense inputs over d."""
    feats, d = g.dim("feats"), g.dim("d", width=1)
    x = g.input("x", feats, encoding="dense")
    a = g.linear(g.linear(x, d, "E1"), d, "V")
    b = g.linear(g.linear(x, d, "E2"), d, "V2", shared="V")
    return x, d, g.contract(a, b, over=d, name="sel")


_FOUR = torch.tensor([[[1., 0, 0, 0], [.9, .4, 0, 0], [.5, .3, .8, 0], [.1, .2, .3, .9]]], dtype=torch.float64)


def test_an_exactly_zero_gradient_through_a_refused_factor_is_refused():
    """loss = sel * c with sel refused (its zero is no limit value): c's gradient, exactly zero, and W's are refused,
    not "TP smaller (exactly zero)"."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.compare import compare
    g = Graph()
    x, d, sel = _scores_refused(g)
    h = g.linear(x, d, "W")
    g.loss(g.mul(sel, g.contract(h, h, over=d, name="c"), "prod"), CROSS_ENTROPY)
    der = derive_for(g, SGD)
    tok = torch.zeros(1, 4, dtype=torch.long)
    rows = compare(g, der, parameterize(der, SGD), SGD, {"feats": 4, "d": 1}, tok, tok, 1, base_lr=0.02, virtual=64,
                   sample=16, inputs={"x": _FOUR})
    kinds = {(r.quantity, r.name, r.step): r.kind for r in rows}
    assert kinds[("grad", "c", 0)] == kinds[("grad", "W", 0)] == kinds[("update", "W", 1)] == "refused"


def test_a_matrix_applied_to_a_refused_vector_conditions_its_later_products_on_it():
    """W u with u refused, then W w with w clean in the same pass: W w is sampled conditionally on W u
    (`GaussianMatrix`), so it reads u's refusal (`GrownMatrix.applied`)."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.program import LimitModel
    g = Graph()
    x, d, sel = _scores_refused(g)
    u = g.attend(g.add(sel, g.contract(x, x, over=x.dims[0], name="e"), "sc"), g.linear(x, d, "Vv"), "u")
    y1 = g.linear(u, d, "Wt")
    y2 = g.linear(g.linear(x, d, "Vc"), d, "Wt2", shared="Wt")
    g.loss(g.linear(g.add(y1, y2, "sum"), g.dim("classes"), "head"), CROSS_ENTROPY)
    der = derive_for(g, SGD)
    model = LimitModel(g, der, parameterize(der, SGD), SGD, {"feats": 4, "d": 1, "classes": 2}, virtual=64)
    values = model.forward(torch.zeros(1, 4, dtype=torch.long), inputs={"x": _FOUR})
    assert values[("u", 0)].refused and values[("Wt2", 0)].refused >= values[("u", 0)].refused
    assert not values[("Vc", 0)].refused


def test_an_unrepresented_clt_at_order_zero_is_refused():
    """An unrepresented CLT's floor (`Tape._add_sum`) keeps a CLT order of exactly 0 (a falsy Fraction): r^-1/2 summed over one growing dim."""
    from tensor_engine.tp.claim_bridge import sum_power
    graph = Graph()
    i, k = graph.dim("i", width=1), graph.dim("k", width=1)
    tape = Tape(Layout(graph, {"i": 1, "k": 1}, 64))
    tape.layout.add_source("E", (k,))       # varies along k only: summed out before a sum over i
    x = Node(Series.of(torch.randn(64, dtype=torch.float64), -sum_power(1, zero_mean=True), source("E")), (i,), (64,),
             "x")
    x.set_noise(exact)
    out = tape.reduce(x, (0,), (), "total")
    assert out.refused and [r.split(":")[0] for r in tape.refusals] == ["total"]


def test_a_top_k_reads_its_selectors_refusals():
    """A keymask selection reads its selector, not only its scores: a selector refused upstream refuses the selection
    (`LimitModel._run` unions every input's refusals)."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.program import LimitModel
    g = Graph()
    x, d, sel = _scores_refused(g)
    h = g.linear(x, d, "W")
    g.loss(g.keymask(g.contract(h, h, over=d, name="s"), "kept", "topk",
                     selector=g.add(sel, g.contract(x, x, over=x.dims[0], name="e"), "chosen"), count=2), CROSS_ENTROPY)
    der = derive_for(g, SGD)
    model = LimitModel(g, der, parameterize(der, SGD), SGD, {"feats": 4, "d": 1}, virtual=64)
    values = model.forward(torch.zeros(1, 4, dtype=torch.long), inputs={"x": _FOUR})
    assert values[("chosen", 0)].refused and values[("kept", 0)].refused >= values[("chosen", 0)].refused


def test_many_slices_of_a_dense_inputs_weight_are_sources_and_merge_conservatively():
    """1024 fixed input features: 1024 slice sources (`LimitModel._slices`); a product's parts merge per order
    (`series._merge_uniform`, cheap where the greedy pair merge took minutes) into at most `MAX_PARTS`, keeping the
    init's key odd and every merged slice key mixed (a cross-slice moment is then sampled, never read as zero)."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.model_zoo.models import dropout_mlp
    from tensor_engine.provenance import OWN
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import MAX_PARTS
    g = dropout_mlp(depth=1, dropout=False)
    der = derive_for(g, SGD)
    model = LimitModel(g, der, parameterize(der, SGD), SGD, {"in": 1024, "hidden": 1, "out": 4}, virtual=16)
    values = model.forward(torch.zeros(1, 2, dtype=torch.long), inputs={"x": torch.randn(1, 2, 1024, dtype=torch.float64)})
    assert "W_in__0[1023]" in model.layout.sources
    (term,) = values[("W_in", 0)].value.terms.values()
    parts = term.parts()
    assert 1 < len(parts) <= MAX_PARTS and all(p["W_in__0"] == -1 for _, p, _ in parts)
    slices = [k for _, p, _ in parts for k in p if k.startswith("W_in__0[") and not k.endswith(OWN)]
    assert len(set(slices)) == 1024 and any(p.get(k) == 0 for _, p, _ in parts for k in slices)


def _views(rows: int, cols: int, dims: tuple = (), seed: int = 0):
    """The slice parts of a random (rows, cols) init sliced along its rows, and the same parts as masked copies."""
    from tensor_engine.tp.slices import Slices
    value = torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    index = torch.arange(rows).reshape(rows, 1)
    parities = [par_mul(source("W"), source(f"W[{i}]")) for i in range(rows)]
    views = Slices(value, index, rows, dims).views()
    copies = [value * (index == i).to(value.dtype) for i in range(rows)]
    return value, list(zip(views, parities)), list(zip(copies, parities))


def _same_term(a: Term, b: Term) -> None:
    assert torch.equal(a.coef, b.coef) and a.parity == b.parity and len(a.parts()) == len(b.parts())
    for (ca, pa, da), (cb, pb, db) in zip(a.parts(), b.parts()):
        assert torch.equal(ca, cb) and pa == pb and da == db


def test_slice_parts_share_the_init_and_merge_as_their_masked_copies():
    """A sliced init's parts are views of one weight (`slices.SliceView`: no array of their own), equal to its masked
    copies; a term of them and a weak dense part, past `MAX_PARTS`, merges exactly as the copies do (the same parts,
    parities and coefficients), and the unmerged slices stay views."""
    from tensor_engine.tp.series import MAX_PARTS
    from tensor_engine.tp.slices import SliceView
    value, views, copies = _views(9, 5)
    assert all(isinstance(c, SliceView) and c.slices.value is value for c, _ in views)
    assert all(torch.equal(v + 0, c) for (v, _), (c, _) in zip(views, copies))
    weak = (torch.full((9, 5), 1e-3, dtype=torch.float64), Parity(), Families())
    leaves = [Term.of(parts, bound=len(parts)) for parts in ([(c, p, Families()) for c, p in views],
                                                             [(c, p, Families()) for c, p in copies])]
    assert all(torch.equal(leaf.coef, value) for leaf in leaves)
    assert leaves[0].coef is value      # the views' total is the init itself (coefficients are never written in place)
    made = [Term.of([(c, p, Families()) for c, p in parts] + [weak]) for parts in (views, copies)]
    _same_term(*made)
    assert len(made[0].parts()) == MAX_PARTS and any(isinstance(c, SliceView) for c, _, _ in made[0].parts())


def test_views_of_one_slices_under_one_key_merge_as_their_masked_copies():
    """Runs of views of one `Slices` under the same parity key (a dense part between two runs, then a union reaching every
    id) merge into one sum per key, equal to the masked copies' (the same part and bytes); all ids is the shared init."""
    value, views, copies = _views(9, 5)
    key = par_mul(source("W"), source("W[*]"))
    weak = (torch.full((9, 5), 1e-3, dtype=torch.float64), Parity(), Families())
    order = ([0, 1, 2], [7], [3, 4, 5, 6, 8])

    def parts(items, dense):
        runs = [[(items[i][0], key, Families()) for i in run] for run in order]
        return runs[0] + [dense] + runs[1] + runs[2]

    for items in (views, copies):
        assert len(Term.of(parts(items, weak), bound=20).parts()) == 2
    made = [Term.of(parts(items, weak), bound=20) for items in (views, copies)]
    _same_term(*made)
    only = [Term.of([(c, key, Families()) for c, _ in items], bound=20) for items in (views, copies)]
    _same_term(*only)
    assert torch.equal(only[1].coef, value) and only[0].coef is value
    from tensor_engine.tp.slices import SliceView
    union = SliceView(views[0][0].slices, tuple(range(9)))
    assert union.dense() is value


@pytest.mark.parametrize("reduce", ["sum", "amax"])
@pytest.mark.parametrize("shape", [(4, 3, 5), (1, 3, 5), (4, 1, 5)])
def test_per_slice_with_a_broadcast_index_equals_the_index_at_full_size(reduce, shape):
    """`Slices.per_slice` reduces along the index's broadcast dims first; equal to scattering the index expanded to the
    value's shape (the integer sum and the max are exact)."""
    from tensor_engine.tp.slices import Slices
    x = torch.randint(-9, 9, (4, 3, 5), generator=torch.Generator().manual_seed(1))
    coords = torch.arange(int(torch.Size(shape).numel())).reshape(shape) % 6
    slices = Slices(x, coords, 6, ())
    expected = torch.zeros(6, dtype=x.dtype).scatter_reduce(0, coords.expand(x.shape).reshape(-1), x.reshape(-1), reduce)
    assert torch.equal(slices.per_slice(x, reduce), expected)


def test_a_fold_equals_the_walk_of_every_key():
    """`Layout._fold` walks only the view keys and their sources; equal to grouping every key by (root, suffix) on
    random parities over sources, views, derived keys and an unregistered key."""
    import random

    def layout() -> Layout:
        g = Graph()
        a, b = g.dim("a", width=1), g.dim("b", width=1)
        lay = Layout(g, {"a": 4, "b": 3}, 2)
        for name, dims in (("S1", (a, b)), ("S2", (a,)), ("S3", (b,)), ("S4", ())):
            lay.add_source(name, dims)
        return lay

    def reference(lay: Layout, parity: Parity) -> Parity:
        out, groups = Parity(), {}
        for key, value in parity.items():
            base = key.removesuffix(OWN)
            if base in lay.derived or lay.dims(base) is None:
                out = par_mul(out, {key: value})
            else:
                groups.setdefault((lay.root(base), key[len(base):]), []).append((base, value))
        for (src, suffix), members in groups.items():
            flip = Parity()
            for _, value in members:
                flip = par_mul(flip, {src: value})
            if flip:
                dims = frozenset().union(*(lay.dims(base) for base, _ in members))
                out = par_mul(out, {lay._view(src, dims) + suffix: flip[src]})
        return out

    probe = layout()
    keys = ["S1", "S2", "S3", "S4", "Z", probe._view("S1", frozenset({"a"})), probe._view("S2", frozenset()),
            probe._derive("S1", frozenset({"b"})), probe._derive("S3", frozenset())]
    keys += [k + OWN for k in keys]
    rng = random.Random(0)
    for _ in range(300):
        parity = Parity.of({k: rng.choice((-1, 0)) for k in keys if rng.random() < 0.4})
        fast, slow = layout(), layout()
        for lay in (fast, slow):
            lay._derive("S1", frozenset({"b"}))
            lay._derive("S3", frozenset())
            lay._view("S1", frozenset({"a"}))
            lay._view("S2", frozenset())
        assert fast._fold(parity) == reference(slow, parity)


def _sliced_leaf(layout: Layout, value: torch.Tensor, vocab, d) -> Node:
    """A (vocab, d) init whose rows are slices (`slices.SliceView`), each a parity source of ``layout``."""
    from tensor_engine.tp.slices import Slices
    rows = value.shape[0]
    for key in ["W"] + [f"W[{i}]" for i in range(rows)]:
        layout.add_source(key, (vocab, d))
    views = Slices(value, torch.arange(rows).reshape(rows, 1), rows, (vocab,)).views()
    parts = [(c, par_mul(source("W"), source(f"W[{i}]")), Families()) for i, c in enumerate(views)]
    return Node.leaf(Series({Fraction(0): Term.of(parts, bound=rows)}), (vocab, d), tuple(value.shape))


@pytest.mark.parametrize("shift", [0, 1], ids=["aligned", "rolled"])
def test_a_slice_the_other_operand_is_zero_on_is_skipped_only_when_certified(shift):
    """`Tape._unread` skips the embedding rows no token reads: fn(row, x) is exactly zero for them. A product that reads
    the vocabulary shifted (``rolled``) makes that guess wrong; the probe certifies it nonzero, so every row is
    evaluated. Either way the product equals the one evaluating every slice."""
    from tensor_engine.tp.series import bilinear as series_bilinear
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    tape = Tape(Layout(g, {"vocab": 6, "d": 1}, 4))
    w = _sliced_leaf(tape.layout, _views(6, 4)[0], vocab, d)
    tokens = [1, 3]
    x = Node.leaf(Series.of(torch.nn.functional.one_hot(torch.tensor([tokens]), 6).double()), ("B", "P", vocab),
                  (1, 2, 6))

    def fn(ww, xx):
        return xx.roll(shift, -1) @ ww
    sliced = tape._sliced(fn, w, x, ("B", "P", d))
    parts = w.value.terms[0].parts()
    skipped = [i for i, (c, _, _) in enumerate(parts) if sliced(c, x.value.terms[0].coef, False) is not None]
    assert skipped == ([i for i in range(6) if i not in tokens] if shift == 0 else [])
    out = tape.bilinear(fn, w, x, ("B", "P", d))
    _same_term(out.value.terms[Fraction(0)], series_bilinear(fn, w.value, x.value).terms[Fraction(0)])


def _orthogonal_rows_product():
    """Rows of one orthogonal matrix (a Hadamard matrix / 2: exact entries) and an operand built from them, read with
    alternating signs: (the init's slices, the operand's coefficient, fn, the product)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    tape = Tape(Layout(g, {"vocab": 4, "d": 1}, 4))
    h = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.float64) / 2
    assert torch.equal(h @ h.T, torch.eye(4, dtype=torch.float64))
    w = _sliced_leaf(tape.layout, h, vocab, d)
    y = Node.leaf(Series.of(torch.cat([torch.zeros(2, 4, dtype=torch.float64), h[:2]])), (vocab, d), (4, 4))
    signs = torch.tensor([1, -1, 1, -1], dtype=torch.float64).reshape(4, 1)

    def fn(u, v):
        return (signs * u * v.roll(-2, 0)).sum()
    return tape, w, y, fn, tape.bilinear(fn, w, y, (), moment=(d,))


def test_an_orthogonal_inits_cancellation_certifies_no_skip(monkeypatch):
    """The union of the rows the operand is zero at gives W_0 . W_0 - W_1 . W_1 = 0 exactly (W W^T = I), and so do its
    squares, though rows 0 and 1 give 1 and -1. `Tape._unread` certifies with a probe independent of the init, so no
    row is skipped and the product is the one evaluating every slice."""
    tape, w, y, fn, out = _orthogonal_rows_product()
    h, coef = w.value.terms[0].coef, y.value.terms[0].coef
    union = h * torch.tensor([1, 1, 0, 0], dtype=torch.float64).reshape(4, 1)
    assert fn(union, coef) == 0 and fn(union * union, coef * coef) == 0
    assert [float(fn(c.dense(), coef)) for c, _, _ in w.value.terms[0].parts()] == [1, -1, 0, 0]
    sliced = tape._sliced(fn, w, y, ())
    assert all(sliced(c, coef, False) is None for c, _, _ in w.value.terms[0].parts())
    monkeypatch.setattr(Tape, "_sliced", lambda *args: None)
    every = _orthogonal_rows_product()[-1]
    assert out.value.terms.keys() == every.value.terms.keys()
    for e in out.value.terms:
        _same_term(out.value.terms[e], every.value.terms[e])


def _readout_and_gather(shift: int):
    """A readout x . W_v (keeping the vocabulary) and a gather tok @ W (its VJP into tok keeps it), the readout's
    vocabulary rolled by ``shift``: values and every cotangent."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    tape = Tape(Layout(g, {"vocab": 6, "d": 1}, 4))
    gen = torch.Generator().manual_seed(1)
    w = _sliced_leaf(tape.layout, _views(6, 4)[0], vocab, d)
    x = Node.leaf(Series.of(torch.randn(1, 2, 4, generator=gen, dtype=torch.float64)), ("B", "P", d), (1, 2, 4))
    tok = Node.leaf(Series.of(torch.nn.functional.one_hot(torch.tensor([[1, 3]]), 6).double()), ("B", "P", vocab),
                    (1, 2, 6))
    logits = tape.bilinear(lambda ww, xx: (xx @ ww.T).roll(shift, -1), w, x, ("B", "P", vocab), moment=(d,))
    h = tape.bilinear(lambda ww, tt: tt @ ww, w, tok, ("B", "P", d))
    seeds = [(n, Series.of(torch.randn(n.shape, generator=gen, dtype=torch.float64))) for n in (logits, h)]
    tape.backward(seeds)
    return [logits.value, h.value] + [n.cotangent() for n in (w, x, tok)]


@pytest.mark.parametrize("shift", [0, 1], ids=["aligned", "rolled"])
def test_a_product_keeping_the_slices_dims_is_one_product_split_per_slice(shift, monkeypatch):
    """A readout keeping the vocabulary (forward) and a gather's VJP into the one-hot tokens (backward) are each one
    product at the whole init, split per slice by its coordinates (`Tape._split`: the parts are views of one result);
    rolling the readout's vocabulary fails the certificate and evaluates per slice. Values and cotangents equal the
    per-slice evaluation exactly."""
    certified, split = [], Tape._split

    def spy(*args):
        out = split(*args)
        certified.append(out is not None)
        return out
    monkeypatch.setattr(Tape, "_split", spy)
    values = _readout_and_gather(shift)
    assert certified.count(True) == (4 if shift == 0 else 2)
    monkeypatch.setattr(Tape, "_split", lambda *args: None)
    for a, b in zip(values, _readout_and_gather(shift)):
        assert a.terms.keys() == b.terms.keys() and a.floor == b.floor
        for e in a.terms:
            _same_term(a.terms[e], b.terms[e])


def _tied_transformer_trace():
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.model_zoo.models import deep_transformer
    from tensor_engine.tp.program import LimitModel
    g = deep_transformer(tied=True)
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    gen = torch.Generator().manual_seed(0)
    tokens, targets = torch.randint(0, 16, (1, 2), generator=gen), torch.randint(0, 16, (1, 2), generator=gen)
    der = derive_for(g, SGD, init_independent_of=("depth",))
    return LimitModel(g, der, parameterize(der, SGD), SGD, base, {"stream": 1}, {"depth": 2.0}, base_lr=0.5, virtual=32,
                      sample=32).train(tokens, targets, 1)


def _same_series(a: Series, b: Series) -> None:
    assert a.terms.keys() == b.terms.keys() and a.floor == b.floor and a.undetermined == b.undetermined
    for e in a.terms:
        _same_term(a.terms[e], b.terms[e])


@pytest.mark.parametrize("gathered", [True, False], ids=["gathered", "one-hot"])
@pytest.mark.parametrize("trace", [_tied_transformer_trace, _moe_trace], ids=["tied transformer", "moe"])
def test_a_trace_is_identical_with_and_without_the_sliced_products(trace, gathered, monkeypatch):
    """A tied transformer and a MoE trained in the limit, their lookups gathers or (one-hot) products: with `Tape._split`
    and `Tape._sliced` disabled (every product evaluated per slice) every value, gradient, update, fluctuation, issue and
    refusal equals the shared-weight run's exactly, which certified (and, for one-hot lookups, skipped) some product."""
    from tensor_engine.tp.program import LimitModel
    if not gathered:
        monkeypatch.setattr(LimitModel, "_gathered", lambda self, t: False)
    certified, skipped, split, unread = [], [], Tape._split, Tape._unread

    def spy(*args):
        out = split(*args)
        certified.append(out is not None)
        return out

    def spy_unread(*args):
        out = unread(*args)
        skipped.append(bool(out))
        return out
    with monkeypatch.context() as patch:
        patch.setattr(Tape, "_split", spy)
        patch.setattr(Tape, "_unread", spy_unread)
        shared = trace()
    assert any(certified) and any(skipped) != gathered
    monkeypatch.setattr(Tape, "_split", lambda *args: None)
    monkeypatch.setattr(Tape, "_sliced", lambda *args: None)
    per_slice = trace()
    for steps in ("values", "grads"):
        for x, y in zip(getattr(shared, steps), getattr(per_slice, steps)):
            assert x.keys() == y.keys()
            for key in x:
                _same_series(x[key], y[key])
    assert shared.updates == per_slice.updates and shared.fluctuations == per_slice.fluctuations
    assert (shared.stated, shared.refusals, shared.refused) == (per_slice.stated, per_slice.refusals, per_slice.refused)


def test_a_zero_preserving_pointwise_map_of_slice_views_stays_a_view():
    """A pointwise map that is zero at zero, of views of the same slices, is a view of the map of the whole value
    (computed once per map); one that is not (x + 1), or of different slices, runs on the masked copies. An integer
    sum reads per-slice totals; equal scalars of different types (2, 2.0, True) key apart. Each equals the op on the masked copies."""
    from tensor_engine.tp.slices import SliceView
    _, views, copies = _views(5, 3)
    (v, _), (u, _), (c, _), (cu, _) = views[2], views[3], copies[2], copies[3]
    for op in (lambda t: t * 2.0, lambda t: t.abs().sqrt(), lambda t: t > 0, lambda t: t.clamp_min(0)):
        out = op(v)
        assert isinstance(out, SliceView) and torch.equal(out.dense(), op(c))
    assert op(v).slices is op(views[4][0]).slices
    for out, want in ((v + 1, c + 1), (v * u, c * cu)):
        assert not isinstance(out, SliceView) and torch.equal(out, want)
    assert int((v > 0).sum()) == int((c > 0).sum())
    for scalar in (2, 2.0, True):       # equal scalars, different results: separate cache entries
        out, want = (v > 0) * scalar, (c > 0) * scalar
        assert out.dtype == want.dtype and torch.equal(out.dense(), want)


def test_a_per_class_scale_of_slice_views_stays_a_view_mapped_once():
    """A tensor broadcasting into the slices' value (a per-row scale, `tp.kappa`'s reduced classes) maps the whole value
    once, keyed by its entries: every row's product is a view of it, equal to the op on the masked copy. One that is not
    zero at zero (+ t) or widens the value's shape runs on the masked copies."""
    from tensor_engine.tp.slices import SliceView
    _, views, copies = _views(5, 3)
    scale = torch.arange(1.0, 6.0, dtype=torch.float64).reshape(5, 1)
    outs = [v * scale.clone() for v, _ in views]
    assert all(isinstance(out, SliceView) and torch.equal(out.dense(), c * scale) for out, (c, _) in zip(outs, copies))
    assert len({id(out.slices) for out in outs}) == 1
    v, c = views[2][0], copies[2][0]
    for out, want in ((v + scale, c + scale), (v * scale.reshape(5, 1, 1), c * scale.reshape(5, 1, 1))):
        assert not isinstance(out, SliceView) and torch.equal(out, want)


def test_a_slice_view_under_jvp_has_the_dense_tangent_and_a_tangent_operand_is_not_densified_silently():
    """The tangent of a jvp over a view with a per-class scale equals the dense computation's; a pointwise map of a view
    and a tensor carrying a tangent or grad raises instead of making a masked copy per slice."""
    _, views, copies = _views(5, 3)
    v, c = views[2][0], copies[2][0]
    scale = torch.arange(1.0, 6.0, dtype=torch.float64).reshape(5, 1)
    tangent = torch.randn(5, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    out, tan = torch.func.jvp(lambda x: x * scale, (v,), (tangent,))
    want, want_tan = torch.func.jvp(lambda x: x * scale, (c,), (tangent,))
    assert torch.equal(out, want) and torch.equal(tan, want_tan)
    with pytest.raises(TypeError, match="densify the view first"):
        torch.mul(v, scale.clone().requires_grad_())


def test_parities_of_many_slices_hash_apart():
    """One source's bit is 2^i, which an int hashes mod 2^61 - 1: slice parities would share 61 hashes and a term of
    K slices cost O(K^2) lookups (`Parity.__hash__` hashes the bits instead)."""
    parities = [par_mul(source("H"), source(f"H[{i}]")) for i in range(610)]
    assert len({hash(p) for p in parities}) == 610


_VOCABULARY_SCRIPT = """
import os, sys, torch
from tensor_engine import CROSS_ENTROPY, Graph, SGD, derive_for, parameterize
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.slices import SliceView
torch.set_num_threads(1)        # small ops: thread wake-ups dominate
rows = int(sys.argv[1])
g = Graph()
vocab, d, c = g.dim("vocab"), g.dim("d", width=1), g.dim("classes")
g.loss(g.linear(g.act(g.linear(g.input("tok", vocab), d, "E"), "tanh", name="h"), c, "head"), CROSS_ENTROPY)
der = derive_for(g, SGD)
model = LimitModel(g, der, parameterize(der, SGD), SGD, {"vocab": rows, "d": 1, "classes": 2})
trace = model.train(torch.tensor([[0, rows - 1]]), torch.tensor([[1, 0]]), 1)

def parts(series):
    for v in series:
        for t in v.terms.values():
            yield from t.parts()

init_count, weight = 0, None
for c, _, _ in parts((model.param_init["E__0"],)):
    assert isinstance(c, SliceView)
    if weight is None:
        weight = c.slices.value
    assert c.slices.value is weight and c.data_ptr() == 0
    init_count += 1
assert init_count == rows
series = [v for step in trace.values + trace.grads for v in step.values()] + [model.params["E__0"].value]
view_count, mask_bytes = 0, 0
seen = set()
for c, p, _ in parts(series):
    if isinstance(c, SliceView):
        assert c.data_ptr() == 0
        view_count += 1
    if id(p) not in seen:
        seen.add(id(p))
        mask_bytes += sys.getsizeof(p.odd) + sys.getsizeof(p.mixed)
assert view_count >= rows
assert trace.values[1][("h", 0)].lead == 0 and ("update", 1, "E__0") not in trace.refused
hwm = [int(line.split()[1]) * 1024 for line in open("/proc/self/status") if line.startswith("VmHWM:")] if os.path.exists("/proc/self/status") else [0]
print(mask_bytes, hwm[0])
"""


@pytest.mark.slow
def test_a_gpt2_vocabulary_embedding_trains_a_step_without_a_weight_per_row():
    """One SGD step of GPT-2's 50257-row embedding at the default virtual width: one source per row, every row's init
    part a view of one weight (`slices.SliceView`, no storage of its own), the step's products split per row from one
    product (`Tape._split`). Beyond the parity masks the run holds (counted; O(K) bits each, O(K^2) in all), its peak
    RSS over the 64-row run grows linearly in the rows: per row at most 1.25 times what it is at 8192 and 16384 rows (RSS
    slack). One weight copy per row would add K weights (1.3 TB); quadratic memory beyond the masks fails the ratio.
    The peak is the child's own `VmHWM` (`ru_maxrss` of a child counts the pytest worker that forked it); without
    /proc only the memory assertion is skipped."""
    import os
    import subprocess
    import sys

    def run(rows):
        out = subprocess.run([sys.executable, "-c", _VOCABULARY_SCRIPT, str(rows)], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr[-2000:]
        return [int(x) for x in out.stdout.split()[-2:]]
    if not os.path.exists("/proc/self/status"):
        run(64)
        pytest.skip("the peak RSS assertion reads VmHWM from /proc: this platform has none")
    base = run(64)[1]

    def per_row(rows):
        masks, peak = run(rows)
        return (peak - base - masks) / rows
    small = max(per_row(8192), per_row(16384))
    assert 0 < per_row(50257) <= 1.25 * small


def test_a_momentum_no_transform_takes_is_refused():
    """`LimitModel(momentum=...)` under SGD (its heavy ball runs betas[0]) set nothing: refused, not ignored."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.program import LimitModel
    g = Graph()
    g.loss(g.linear(g.input("x", g.dim("feats"), encoding="dense"), g.dim("out"), "W"), CROSS_ENTROPY)
    der = derive_for(g, SGD)
    with pytest.raises(ValueError, match="no trained parameter's transform takes it"):
        LimitModel(g, der, parameterize(der, SGD), SGD, {"feats": 2, "out": 2}, momentum=0.0)


def test_a_maps_gradient_reads_the_data_it_was_built_from_and_not_the_forwards_own_refusals():
    """A fixed map built from data (a selection's mask, `Tape.linear_map`'s ``data``) passes the data's refusals to its
    input's gradient; a refusal raised by the forward alone (a scale here) reaches the value, not the gradient."""
    tape = Tape(Layout(Graph(), {}, 1))
    x = Node.leaf(Series.of(torch.ones(2, dtype=torch.float64)), ("F",), (2,), "x")
    scores = Node.leaf(Series.of(torch.tensor([1.0, 0.0], dtype=torch.float64)), ("F",), (2,), "scores")
    scores.refused = frozenset({"scores refused"})
    keep = scores.value.coef(0) > 0
    masked = tape.linear_map(x, lambda a: a * keep, ("F",), "masked", data=(scores,))
    tape.refuse("forward only")
    out = tape.scale(masked, Scalar(2.0), "out")
    assert out.refused == {"scores refused", "forward only"}
    tape.backward([(out, Series.of(torch.ones(2, dtype=torch.float64)))])
    assert x.grad_refused == {"scores refused"}
