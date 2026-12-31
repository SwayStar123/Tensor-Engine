"""Coordinate algebra for sources permuted, copied over new feature axes or read at fixed rows of a table."""
from fractions import Fraction

from tensor_engine import lineage


def _piece(read):
    (piece,) = read["b"]
    return piece


def _broadcast(read, rank: int, out_rank: int):
    """``read`` (``rank`` axes) copied over ``out_rank - rank`` new leading axes."""
    return lineage.copied(read, (None,) * (out_rank - rank) + tuple(range(rank)))


def test_broadcast_lineage_repeats_only_on_new_axes():
    source = lineage.source("b", ("n", "m"))
    assert _broadcast(source, 2, 2) == source
    read = _broadcast(source, 2, 3)
    assert _piece(read).frame == lineage.Frame(("n", "m"))
    assert _piece(read).axes == (1, 2)
    assert lineage.repeated_along(read, 0, 4) == ["b"]
    assert lineage.repeated_along(read, 1, None) == []
    assert lineage.repeated_along(read, 2, None) == []
    lifted = _broadcast(read, 3, 4)
    assert _piece(lifted).axes == (2, 3)
    assert lineage.repeated_along(lifted, 1, 4) == ["b"]
    assert lineage.repeated_along(lifted, 2, None) == []


def test_broadcast_lineage_slices_source_axes_without_slicing_shared_entries():
    read = _broadcast(lineage.source("b", ("n",)), 1, 2)
    half = (Fraction(0), Fraction(1, 2))
    copied = lineage.sliced(read, {0: half})
    first = lineage.sliced(read, {1: half})
    last = lineage.sliced(read, {1: (Fraction(1, 2), Fraction(1))})
    assert _piece(copied).image == (lineage.WHOLE,)
    assert _piece(first).image == (half,)
    assert lineage.meet(_piece(copied), _piece(read))
    assert not lineage.meet(_piece(first), _piece(last))
    contracted = lineage.spread(first, ("k", "n"))
    assert lineage.meet(_piece(first), _piece(contracted))
    assert not lineage.meet(_piece(last), _piece(contracted))
    assert lineage.repeated_along(first, 0, 4) == ["b"]
    assert lineage.repeated_along(first, 1, None) == []


def test_broadcast_lineage_keeps_scalar_and_spread_sharing():
    scalar = _broadcast(lineage.source("b", ()), 0, 2)
    assert _piece(scalar).axes == ()
    assert lineage.repeated_along(scalar, 0, 4) == ["b"]
    assert lineage.repeated_along(scalar, 1, None) == ["b"]
    spread = lineage.spread(lineage.source("b", ("n",)), ("n",))
    read = _broadcast(spread, 1, 2)
    assert lineage.repeated_along(read, 0, 4) == ["b"]
    assert lineage.repeated_along(read, 1, None) == ["b"]


def test_a_gathered_frame_reads_any_row_and_keeps_the_other_coordinates():
    """A (rows, heads) table read at fixed rows into (heads,): distinct heads read disjoint columns (no repeat along
    heads), every entry may read any row, so two reads meet only where their head columns and their rows' blocks do."""
    rows, heads = "rows", "heads"
    read = lineage.source("b", (heads,), gathered=(rows,))
    assert _piece(read).frame == lineage.Frame((heads,), lineage.WHOLE, (rows,))
    assert lineage.repeated_along(read, 0, None) == []
    half, rest = (Fraction(0), Fraction(1, 2)), (Fraction(1, 2), Fraction(1))
    first, last = (lineage.sliced(read, {0: cut}) for cut in (half, rest))
    assert not lineage.meet(_piece(first), _piece(last))         # disjoint head columns
    top, bottom = (lineage.source("b", (heads,), block=cut, gathered=(rows,)) for cut in (half, rest))
    assert not lineage.meet(_piece(top), _piece(bottom))        # disjoint rows
    assert lineage.meet(_piece(read), _piece(top))
    assert lineage.meet(_piece(read), _piece(lineage.spread(lineage.source("b", (rows, heads)), (heads,))))
    copied = lineage.copied(read, (None, 0))                    # then copied over a new leading axis
    assert lineage.repeated_along(copied, 0, 4) == ["b"] and lineage.repeated_along(copied, 1, None) == []


def test_a_gathered_frame_regroups_only_whole_rows():
    """Regrouping keeps a gathered frame whose rows it reads whole (its block unchanged); a column slice of them is no
    contiguous block of the table (each row holds a part), so it is spread and meets a slice of other rows."""
    read = lineage.source("b", ("heads",), gathered=("rows",))
    regrouped = lineage.regrouped(read, ("heads",), ("h", "d"))
    assert _piece(regrouped).own and _piece(regrouped).frame == lineage.Frame(("h", "d"), lineage.WHOLE, ("rows",))
    half = (Fraction(0), Fraction(1, 2))
    columns = lineage.regrouped(lineage.sliced(read, {0: half}), ("heads",), ("h", "d"))
    assert not _piece(columns).own
    second_rows = lineage.source("b", ("h", "d"), block=(Fraction(1, 2), Fraction(1)), gathered=("rows",))
    assert lineage.meet(_piece(columns), _piece(second_rows))


def test_permutation_moves_broadcast_axes_regions_and_source_intersections():
    half = (Fraction(0), Fraction(1, 2))
    read = lineage.sliced(_broadcast(lineage.source("b", ("n",)), 1, 2), {1: half})
    moved = lineage.copied(read, (1, 0))
    assert _piece(moved).axes == (0,)
    assert _piece(moved).image == (half,)
    assert lineage.repeated_along(moved, 0, None) == []
    assert lineage.repeated_along(moved, 1, None) == ["b"]
    assert lineage.copied(moved, (1, 0)) == read
    other = lineage.sliced(lineage.source("b", ("n",)), {0: (Fraction(1, 2), Fraction(1))})
    other = lineage.copied(_broadcast(other, 1, 2), (1, 0))
    assert not lineage.meet(_piece(moved), _piece(other))
    regrouped = lineage.regrouped(moved, ("n", "n"), ("flat",))
    assert not _piece(regrouped).own
    assert lineage.repeated_along(regrouped, 0, None) == ["b"]


def test_permutation_moves_spread_regions_without_creating_own_coordinates():
    read = lineage.sliced(lineage.spread(lineage.source("b", ("n",)), ("k", "n")),
                          {0: (Fraction(0), Fraction(1, 2))})
    # Place a proper subregion, since slicing rescales its region to the whole output.
    read = lineage.placed(read, 0, (Fraction(0), Fraction(1, 2)))
    moved = lineage.copied(read, (1, 0))
    assert _piece(moved).region == (lineage.WHOLE, (Fraction(0), Fraction(1, 2)))
    assert not _piece(moved).own and _piece(moved).axes is None


def test_a_drawn_bias_read_once_is_a_source_its_later_copies_share():
    """b added along every axis of an exact zero, then copied over a growing c and summed over it: sum_c b = C b, a
    coherent sum (regression: lineage once dropped a drawn bias with no copy axis of its own, reading it CLT)."""
    from tensor_engine.graph import Graph
    from tensor_engine.provenance import init_provenance
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d")
    a, c = g.dim("a", width=1), g.dim("c", width=1)
    x = g.linear(g.linear(g.input("tokens", vocab), d, "embed"), a, "W_in")
    y = g.bias(g.zero(x, "z"), "B", zero_init=False)
    s = g.feature_reduce(g.expand(y, (c, a), "u", new=(0,)), (c,), (a,), "summed", "sum", (2,), False)
    g.loss(g.linear(g.add(s, x, "out"), vocab, "head"))
    (record,) = [r for r in init_provenance(g).contractions if r.op == "summed"]
    assert record.coherent and "B" in record.reason, record


def test_overlapping_pieces_repeat_along_an_axis_unless_it_has_one_entry():
    """Two reads of one source along different frame axes meet along axis 0, at any extent but 1."""
    source = lineage.source("b", ("n", "m"))
    both = lineage.merged([source, lineage.copied(source, (1, 0))])
    assert [lineage.repeated_along(both, 0, extent) for extent in (None, 2, 1)] == [["b"], ["b"], []]


def test_equal_length_position_and_feature_axes_are_not_interchangeable():
    """The core receives physical slots, not just the ordered list of position labels."""
    from types import SimpleNamespace

    import torch

    from tensor_engine.affine_lineage import identically_zero
    from tensor_engine.exponents import ONE
    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, d)
    data = torch.arange(4).reshape(1, 2, 2)
    for name, order in (("same", (0, 1, 2)), ("swap", (0, 2, 1))):
        y = g.reshape(x, x.dims, name, order=order)
        diff = g.add(x, g.scale(y, factor=ONE, base_factor=-1))
        value = of(y.producer).run(y.producer, [data], None, SimpleNamespace(size=lambda dim: dim.extent))
        assert identically_zero(diff) == torch.equal(data, value)


def test_missing_core_keeps_stream_obligations_but_never_certifies_an_exact_view(monkeypatch):
    from tensor_engine import coordinates, core, roles
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", width=1)
    x = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "embed")
    depth = Mono.of(depth=1)
    h = g.stream(x, "stream", depth)
    norm = g.norm(h, "ln", kind="layer")
    mapped = g.stream_map(h, norm, "map")
    g.loss(g.linear(mapped, g.dim("out"), "head"))
    view = g.reshape(x, (d,), "view").producer
    stack = g.depth_stack(x, "stack", depth)
    aliases = [h, stack, g.stop_gradient(x), g.act(x, "identity", name="identity")]
    monkeypatch.setattr(core, "_LIB", None)
    for t in aliases:
        assert of(t.producer).value_preserving_inputs(t.producer) == (0,)
    assert of(mapped.producer).value_preserving_inputs(mapped.producer) == (1,)
    assert roles.map_refusal(g, mapped.producer, frozenset()) == "its stream's block has no residual update"
    assert roles.stream_maps(g)[id(norm.producer)] == depth
    assert of(view).held_coordinates(view, coordinates.source(x.name, x.dims)) is None
    assert of(view).exact_quantities(view) == ()


def test_radix_frame_requires_matching_counts_and_the_compiled_coordinate_witness(monkeypatch):
    from tensor_engine import core
    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", base_size=6)
    x = g.input("x", d, encoding="dense")
    a = g.dim("a", base_size=2)
    ys = [g.reshape(x, (a, g.dim(name, base_size=n)), name).producer for name, n in (("good", 3), ("bad", 4))]
    read = lineage.source("b", x.dims)
    good, bad = ys
    assert _piece(of(good).lineage(good, [read], None)).own
    assert not _piece(of(bad).lineage(bad, [read], None)).own
    monkeypatch.setattr(core, "_LIB", None)
    assert not _piece(of(good).lineage(good, [read], None)).own


def test_transport_differential_distinguishes_stop_copy_and_stream_step():
    from types import SimpleNamespace

    import torch

    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    data = torch.arange(4., requires_grad=True).reshape(1, 2, 2)
    ctx = SimpleNamespace(size=lambda dim: dim.extent)
    stopped = g.stop_gradient(x).producer
    assert not of(stopped).run(stopped, [data], None, ctx).requires_grad
    assert of(stopped).exact_quantities(stopped) == ("forward", "delta")
    repeated = g.expand(x, (g.dim("wide", base_size=4),), "repeat", new=()).producer
    value = of(repeated).run(repeated, [data], None, ctx)
    grad, = torch.autograd.grad(value.sum(), data)
    assert torch.equal(grad, torch.full_like(data, 2))
    assert of(repeated).exact_quantities(repeated) == ("forward", "delta")
    start = g.stream(x, "start", Mono.of(depth=1)).producer
    assert of(start).exact_quantities(start) == ()
    joined = g.concat([x, x], (g.dims["wide"],), "cat").producer
    assert of(joined).joins_operands(joined)
    assert torch.equal(of(joined).run(joined, [data, -data], None, ctx), torch.cat([data, -data], -1))


def test_digit_images_match_executed_crops_and_negative_picks():
    """The selected feature need not be axis 2 or the only occurrence of its dim."""
    from types import SimpleNamespace

    import torch

    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", base_size=5)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, 3, d)
    tail = g.slice(x, (g.dim("rest", base_size=3),), "tail", select={0: (Fraction(1, 2), 1)})
    pair = g.input("pair", (d, d), encoding="dense")
    last = g.slice(pair, (d,), "last")
    last.producer.attrs["physical_index"] = (-1, -1)

    for t, shape in ((tail, (1, 2, 3, 5)), (last, (1, 2, 5, 5))):
        op = t.producer
        source, = op.inputs
        coords = torch.arange(d.extent).expand(shape)
        selected = of(op).run(op, [coords], None, SimpleNamespace(size=lambda dim: dim.extent))
        piece = _piece(of(op).lineage(op, [lineage.source("b", source.dims)], None))
        lo, hi = piece.image[-1]
        assert set(range(int(lo * d.extent), int(hi * d.extent))) == set(selected.unique().tolist())


def test_feature_transpose_keeps_physical_order_in_cancellation_and_stream_maps():
    from tensor_engine import roles
    from tensor_engine.affine_lineage import identically_zero
    from tensor_engine.exponents import ONE
    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    g = Graph()
    a, b = g.dim("a", base_size=3), g.dim("b", base_size=3)
    x = g.input("x", (a, b), encoding="dense")
    x.layout = ("batch", 2, a, b)
    y = g.reshape(x, x.dims, "swap", order=(0, 1, 3, 2))
    diff = g.add(x, g.scale(y, factor=ONE, base_factor=-1))
    assert not identically_zero(diff)
    assert not roles.identity_at_init(y.producer)
    assert of(y.producer).layout_map(y.producer, ("batch", a, 2, b)) == ("batch", a, b, 2)


def test_hypothetical_permutation_uses_the_supplied_slots():
    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    op = g.reshape(x, x.dims, "swap", order=(0, 2, 1)).producer
    assert of(op).layout_map(op, ("batch", d, 7)) == ("batch", 7, d)


def test_inserted_position_is_not_an_identity_even_without_core(monkeypatch):
    from types import SimpleNamespace

    import torch

    from tensor_engine import core, roles
    from tensor_engine.defn.run import interpret
    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    for enabled in (True, False):
        if not enabled:
            monkeypatch.setattr(core, "_LIB", None)
        g = Graph()
        d = g.dim("d", base_size=3)
        x = g.input("x", d, encoding="dense")
        x.layout = ("batch", 2, d)
        y = g.slice(x, x.dims, "added", position_index=(1, None))
        op = y.producer
        data = torch.arange(12.).reshape(2, 2, 3)
        ctx = SimpleNamespace(size=lambda dim: dim.extent)
        assert y.physical_layout == ("batch", 1, 2, d)
        assert torch.equal(interpret(of(op).defn(op), op, [data], None, ctx), data[:, None])
        assert not roles.identity_at_init(op)
        assert of(op).value_preserving_inputs(op) == ()


def test_nearest_interpolation_cannot_certify_disjoint_repeated_rows(monkeypatch):
    import torch

    from tensor_engine import core
    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, d)
    op = g.spatial_transform(x, "resize", ("interpolate", 1.5), x.layout).producer
    data = torch.arange(3.).expand(1, 2, 3)
    assert of(op).run(op, [data], None, None)[0, 0].tolist() == [0, 0, 1, 2]
    for enabled in (True, False):
        if not enabled:
            monkeypatch.setattr(core, "_LIB", None)
        read = of(op).lineage(op, [lineage.source("b", x.dims)], None)
        assert lineage.repeated_along(read, 0, 4) == ["b"]
        assert of(op).coordinate_scale_input(op, {d}) is None


def test_a_position_roll_is_not_the_identity_of_a_residual_stream():
    from tensor_engine import roles
    from tensor_engine.exponents import ONE
    from tensor_engine.graph import Graph

    g = Graph()
    x = g.input("x", g.dim("d", base_size=3), encoding="dense")
    h = g.stream(x, "h", ONE)
    y = g.spatial_transform(h, "roll", ("roll", (1,), (1,)), h.physical_layout)
    assert roles.maps_stream(g, y, h) is None


def test_proportional_image_is_only_used_on_its_integral_grid():
    from types import SimpleNamespace

    import pytest
    import torch

    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    op = g.slice(x, (g.dim("half", width=1),), "part", select={0: (0, Fraction(1, 2))}).producer
    ctx = SimpleNamespace(size=lambda dim: 2)
    assert torch.equal(of(op).run(op, [torch.arange(4).reshape(1, 1, 4)], None, ctx), torch.tensor([[[0, 1]]]))
    with pytest.raises(ValueError, match="proportional crop"):
        of(op).run(op, [torch.arange(5).reshape(1, 1, 5)], None, ctx)


def test_pair_projection_does_not_mix_the_other_occurrence_of_a_dim():
    """Only the trailing digit is rotated, even when its size equals the number of heads."""
    import torch

    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", (d, d), encoding="dense")
    op = g.rope(x, "rotate", d).producer
    data = torch.zeros(1, 2, 2, 2)
    data[:, 1, 0, 0] = 1
    result = of(op).run(op, [data], None, None)
    assert result[0, 1, 0, 1] != 0 and not result[0, 1, 1].any()
    read = of(op).lineage(op, [lineage.source("b", x.dims)], None)
    first, last = (lineage.sliced(read, {0: bounds}) for bounds in ((0, Fraction(1, 2)), (Fraction(1, 2), 1)))
    assert not any(lineage.read_overlap(p, q) for p in first["b"] for q in last["b"])


def test_a_pick_keeps_only_plain_remaining_axes():
    """`_moved` regroups a pick's kept digits as the remaining input axes: a feature broadcast among them is spread
    (`AxisImage.pick_sound`); ops ``i 0; i 1; b; p 0 3 1`` keep a copy before input axis 1."""
    from tensor_engine import core

    wire = "transport.axes 4 i 0 i 1 b p 0 3 1 2 0 1 2 2 1 1 3 0 6 0 8 2 0 1 2 2 1 0"
    assert core.ask(wire) == "spread"
    assert core.ask(wire.replace("2 2 1 1 3", "1 1 1 3")) == "pick i 1 p 0 1 3 2 3"


def test_an_offset_by_a_moving_buffer_is_not_delta_exact():
    """`Transport.Path.bij` takes one offset for both runs: a buffer updated between steps is no offset."""
    from tensor_engine.defn import term, transport

    x = term.Input((term.B, term.P), 0)
    fixed, moving = (transport.image(term.Defn(term.co("add", x, term.Buf((term.B, term.P), moving=m))))
                     for m in (False, True))
    assert "delta" in fixed.exact()
    assert moving is None


def test_a_concat_part_rolled_along_a_feature_axis_is_not_placed():
    """`place_sound` gives each part's interval only: a part read at other feature coordinates is not placed."""
    from tensor_engine.defn import images, term
    from tensor_engine.defn.memo import term_for
    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    g = Graph()
    d, wide = g.dim("d", base_size=2), g.dim("wide", base_size=4)
    x = g.input("x", d, encoding="dense")
    op = g.concat([x, x], (wide,), "cat").producer
    defn = term_for(of(op), op)
    out = defn.out
    part = out.args[1]
    feature, = (l for l in part.labels if l.sort == term.FEATURE)
    rolled = term.Move(part.labels, (part,), term.Mod(feature, feature, shift=1))
    assert images._placements(op, defn) is not None
    assert images._placements(op, term.Defn(term.Move(out.labels, (out.args[0], rolled), out.ix))) is None
