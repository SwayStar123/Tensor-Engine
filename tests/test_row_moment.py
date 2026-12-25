"""The second-moment route of a floored divisor's init certificate (`row_moment.floors`, decided by the verified core:
`Core/RowMoment.lean`, `Proofs/Core/RowMoment.lean` `sound`): boundary cases only, the bound's logic is proved. Each
refusal is a construction whose executed moments break the sum law (the 2026-12-25 break-it pass, findings)."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, core, derive_for, measurable
from tensor_engine.assumptions import Decision, floor_attained
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY

pytestmark = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")
EPS = 1e-6
GAUSS = Fraction(7, 4)


def _derived(build, **norm):
    """tokens -> embed -> ``build(g, x, n, vocab)`` -> norm "ln" -> unembed."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=64), g.dim("d", base_size=32, width=1)
    x = build(g, g.linear(g.input("tokens", vocab), n, "embed"), n, vocab)
    g.loss(g.linear(g.norm(x, "ln", eps=EPS, **norm), vocab, "unembed"), CROSS_ENTROPY)
    return derive_for(g, ADAM)


def _bounds(build, **norm) -> dict:
    """Each norm's bound (`Derivation.row_moments`) by name, None where not derived."""
    d = _derived(build, **norm)
    return {op.output.name: d.row_moments.get(op.output.name) for op in d.graph.ops if op.kind == "norm"}


def _write(g, x, n, name: str, **options):
    return g.linear(g.norm(x, f"pre_{name}", eps=EPS), n, name, **options)


def test_a_lookup_a_fresh_map_and_a_fresh_write_compose_their_constants():
    """A Gaussian row 7/4, through a norm unchanged, a fresh map 7/4 more, a sum max(carried, 3 * write)."""
    found = _bounds(lambda g, x, n, vocab: g.add(x, _write(g, x, n, "W"), "sum"))
    assert found == {"pre_W": GAUSS, "ln": 3 * GAUSS * GAUSS}


def test_an_exactly_zero_write_leaves_the_carried_rows_bound():
    found = _bounds(lambda g, x, n, vocab: g.add(x, _write(g, x, n, "W", zero_init=True), "sum"))
    assert found == {"pre_W": GAUSS, "ln": GAUSS}


def test_a_write_through_a_weight_the_carried_row_read_is_refused():
    """W reused by the second write (x1 depends on it), and a write through the weight that produced the row."""
    def reused(g, x, n, vocab):
        x1 = g.add(x, _write(g, x, n, "W"), "x1")
        return g.add(x1, _write(g, x1, n, "again", shared="W"), "x2")
    assert _bounds(reused) == {"pre_W": GAUSS, "pre_again": 3 * GAUSS * GAUSS, "ln": None}

    def tied(g, x, n, vocab):
        h = g.linear(x, n, "W")
        return g.add(h, _write(g, h, n, "back", shared="W"), "sum")
    found = _bounds(tied)
    assert found["pre_back"] == GAUSS * GAUSS and found["ln"] is None


def test_one_table_looked_up_twice_is_refused():
    """e_a + e_b of one table: 4 E m at a = b, no flip of the table negates one term alone."""
    def twice(g, x, n, vocab):
        return g.add(x, g.linear(g.input("other", vocab), n, "second", shared="embed"), "sum")
    assert _bounds(twice) == {"ln": None}


def test_a_stream_block_is_refused_at_every_depth_and_tie():
    """A stream has no row kind (one block's constants do not bound a repeated block's rows): depth-tied or fresh,
    fixed or growing."""
    def stream(depth, tied):
        def build(g, x, n, vocab):
            x = g.stream(x, "stream", depth=depth)
            x = g.residual(x, _write(g, x, n, "W_block"), "res")
            if tied:
                g.tie_depth("W_block")
            return x
        return _bounds(build)
    for depth in (ONE, Mono.of(depth=1)):
        for tied in (False, True):
            assert set(stream(depth, tied).values()) == {None}, (depth, tied)


def test_a_centred_statistic_and_a_parameter_free_write_are_refused():
    """A LayerNorm's m is the centred moment, not the row's; -x / rms(x) cancels the row it is added to."""
    assert _bounds(lambda g, x, n, vocab: x, kind="layer") == {"ln": None}
    found = _bounds(lambda g, x, n, vocab: g.add(x, g.scale(g.norm(x, "inner", eps=EPS), ONE, "minus",
                                                            base_factor=-1.0), "sum"))
    assert found == {"inner": GAUSS, "ln": None}


def test_a_carried_row_below_its_fresh_write_is_derived_where_the_row_floors_refuse():
    """width^-1 x + W x: no term is a carried row of the sum's scale for `measurable.Rows`; the write's own second
    moment bounds the sum, and the init statement leaves `stated` with the bound as its reason."""
    d = _derived(lambda g, x, n, vocab: g.add(g.scale(x, Mono.of(width=-1), "small"), g.linear(x, n, "W"), "sum"))
    init = floor_attained("output", "ln")
    assert measurable.rows(d).of(d.graph.tensors["ln"], d.graph.tensors["ln"].dims[-1:]) is None
    assert init not in d.stated and init.remainder in d.stated
    (reason,) = [part for decided in d.decided if decided.name == init.name and decided.outcome is Decision.DERIVED
                 for part in decided.reason.split("; ") if part.startswith("ln: ")]
    assert d.row_moments["ln"] == 3 * GAUSS * GAUSS and "E s^2 <= 100 (E s)^2" in reason


def test_a_norm_whose_gain_is_unknown_passes_no_bound():
    """A pretrained gain is one unknown value per coordinate: the output row is no scalar multiple of the input's,
    whose K it need not keep. Its own read (the statistic's row) stays bounded."""
    def pretrained(g, x, n, vocab):
        y = g.norm(x, "inner", eps=EPS)
        g.freeze("inner", pretrained=True)
        return y
    assert _bounds(pretrained) == {"inner": GAUSS, "ln": None}
