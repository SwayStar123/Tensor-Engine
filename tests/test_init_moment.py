"""Defn-to-core boundary for stochastic reads, effective starts and row events."""
import pytest

from tensor_engine import ADAM, Graph, core, derive_for, measurable, provenance
from tensor_engine.defn import memo
from tensor_engine.primitives import of
from tensor_engine.primitives.base import EXACT, above_floor, declared_base, floor_bound


def _product(g, a, b):
    g.loss(g.linear(g.mul(a, b, "product"), g.dim("out", base_size=2), "head"))
    return {s for c in provenance.correlated_operands(g)[0] if c.op == "product" for s in c.sources}


@pytest.mark.parametrize("native", [False, True])
def test_unmatched_physical_order_does_not_erase_a_shared_draw(monkeypatch, native):
    if not native:
        monkeypatch.setattr(core, "_LIB", None)

    def shared(tie):
        g = Graph()
        dims = tuple(g.dim(k, base_size=3) for k in "ab")
        d = g.dim("d", width=1, base_size=16)
        x, y = [g.reshape(g.input(k, dims, encoding="dense"), dims, k+"t", order=(0, 1, 3, 2)) for k in "xy"]
        return _product(g, g.linear(x, d, "W"), g.linear(y, d, "V", shared="W" if tie else None))
    assert shared(True) == {"W"}
    assert not shared(False)


def test_a_repeated_fan_has_no_conditional_concentration_witness():
    def shared(copied):
        g = Graph()
        d = g.dim("d", base_size=16, width=1)
        x = g.input("x", g.dim("f", base_size=1) if copied else d, encoding="dense")
        if copied:
            x = g.expand(x, (d, *x.dims), "copies", new=(0,))
        return _product(g, *(g.norm(g.linear(x, d, "W"+k), k, gain=False, eps=1.) for k in "ab"))
    assert shared(True) == {"x"}
    assert not shared(False)


def test_two_input_scales_are_not_one_common_radial_factor():
    g = Graph()
    d, k, f = g.dim("d", width=1, base_size=16), g.dim("k", base_size=2), g.dim("f", base_size=1)
    x = g.input("x", (k, f), encoding="dense")
    assert _product(g, *(g.norm(g.linear(x, d, "W"+s, over=(f,)), s, gain=False, eps=0.) for s in "ab")) == {"x"}


def _grouped(eps):
    g = Graph()
    f, k, d = g.dim("f", base_size=5), g.dim("k", base_size=3), g.dim("d", width=1, base_size=16)
    y = g.grouped(g.input("x", f, encoding="dense"), k, d, "y")
    z = g.norm(y, "norm", gain=False, eps=eps)
    g.loss(g.linear(z, g.dim("out", base_size=2), "head"))
    return g, y, z.producer


def test_draw_evidence_tracks_the_active_zero_set_inside_one_term_scope():
    from tensor_engine.exponents import ONE
    g, y, op = _grouped(.5)
    with memo.scope():
        for init in ({}, {"y": "zero"}, {}):
            with provenance.scoped(init):
                base = declared_base(y, g)
                assert above_floor(of(op).eps_moment(op, [ONE], [base])) == (not init)
                if init:
                    assert base is None
                else:
                    assert base.side == EXACT
    d = derive_for(g, ADAM, init={"y": "zero"})
    assert d.params["y"].sigma is None


def test_no_native_floor_promotion_even_with_warm_evidence(monkeypatch):
    g, y, op = _grouped(2.)
    with memo.scope(), provenance.memoized({}):
        assert floor_bound(op)
        monkeypatch.setattr(core, "_LIB", None)
        assert not floor_bound(op)
        assert declared_base(y) is None


def test_conditional_and_marginal_event_wire():
    a, b = measurable.EVERY, measurable.SOME
    assert measurable.weakest(a, b, b) == b
    assert measurable.jointly(b, b) is None
    assert measurable.jointly(a, a) == a


def test_unavailable_core_does_not_invent_transpose_reads(monkeypatch):
    monkeypatch.setattr(core, "_LIB", None)
    g = Graph()
    d = g.dim("d", width=1, base_size=16)
    a, b = [g.linear(g.input(s, d, encoding="dense"), d, "W"+s) for s in "xy"]
    assert not _product(g, a, b)


def test_separated_fan_law_is_explicit_and_unproved_axes_stay_shared():
    g, _, _ = _grouped(.5)
    assert "conditional projection moments" in {s.name for s in derive_for(g, ADAM).stated}
    # One stored axis, one unsupported output, one uncorrelated carried axis.
    axes = "3 0 0 1 1 1 0 2 1 0"
    assert core.ask(f"init.moment projection 0 0 0 0 1 1 0 0 1 0 1 2 {axes}") == "nested:11:101"
    assert core.ask(f"init.moment projection 0 0 0 0 1 1 0 1 0 1 0 1 2 {axes}") == "all:01:101"


def test_repeated_sum_is_analysed_once_per_tensor(monkeypatch):
    from tensor_engine.defn import writes
    g = Graph()
    d = g.dim("d", width=1, base_size=4)
    x, z = [g.input(s, d, encoding="dense") for s in "xz"]
    visited = set()
    original = writes._node

    def once(t, visit):
        assert t not in visited
        visited.add(t)
        return original(t, visit)

    for i in range(12):
        z = g.add(z, z, f"z{i}")
    monkeypatch.setattr(writes, "_node", once)
    assert writes.witness(z, x).kind == "_" and z in visited


def test_row_witness_requires_independent_output_slots_and_a_live_draw():
    # The same two reported slices, but only one independent output slot.
    header = "init.moment row 2 0 1 2 0 1 "
    assert core.ask(header + "1 1 0 1 0 0 0 1 1") == "_"
    assert core.ask(header + "2 0 1 1 1 0 0 0 1 1") == "_"
    assert core.ask(header + "2 0 1 0 1 0 0 0 1 1") == "1"
    assert core.ask(header + "2 0 1 0 1 0 0 0 0 1") == "+"


def test_a_premised_share_must_cover_the_same_axis_and_the_entire_prefix():
    from tensor_engine.defn.retention import largest_bound
    assert core.ask("init.moment spread 0 1 2 share 1 share 2") == "0"
    assert core.ask("init.moment spread 0 1 2 share 1 share 1") == "1"
    assert largest_bound((lambda _: .5,), 2) is None
    assert largest_bound((lambda h: .5 if h <= 1 else None,), 1) == 1


def test_parity_and_conditioning_require_an_unshared_flip():
    # Flip 7 is odd on the left. An even right side is clean; a mixed right side blocks separation.
    assert core.ask("init.moment opposite 1 7 1 7 0 0") == "1"
    assert core.ask("init.moment opposite 1 7 1 7 0 1 7") == "0"
    assert core.ask("init.moment uncorrelated 0 1 7 1 7 0") == "1"
    assert core.ask("init.moment uncorrelated 0 1 7 1 7 1 7") == "0"
    assert core.ask("init.moment given o 1 7 1 8") == "o"
    assert core.ask("init.moment given o 1 7 1 7") == "_"


def test_fixed_statistic_retains_every_piece():
    # The four incoming couplings in lineage.Coupling order, with/without mean subtraction.
    for centred, expected in [(0, "1 1 2 3"), (1, "3 3 3 3")]:
        assert core.ask(f"init.moment radial 1 1 0 {centred} 1 0 1 0 0 0 0 0 1 0 1 0") == expected


def test_fixed_gain_passes_the_flip_but_a_nonzero_shift_does_not():
    from tensor_engine.primitives.base import centred_write
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    z = g.linear(x, d, "W")
    scaled = g.gain(z, "scale", ())
    assert centred_write(scaled, x) == {d}
    assert centred_write(g.bias(scaled, "bias", zero_init=False), x) is None
