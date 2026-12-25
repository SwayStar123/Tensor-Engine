"""Traps of `measurable`: each unsound discharge or fact is refused on its graph, and a contrasting graph differing only
in the trap's feature shows the check can fire (X^2 even yet dependent, zero covariance without independence,
conditioning on a selection, scalar moments, detach, fixed-size draws, flips shared along a growing axis)."""
from __future__ import annotations

import pytest

from tensor_engine import ADAM, Graph, Mono, core, derive_for, measurable
from tensor_engine.provenance import par_mul
from tensor_engine.assumptions import (INIT_SUM_SEPARATION, OFFSET_MEAN_KEPT, SYMMETRIC_ACT_INPUT, VANISHING_Z_DOT,
                                      Decision, NotDerived,
                                      attained_divisors)
from tensor_engine.claims import attainment
from tensor_engine.exponents import ONE
from tensor_engine.claims.positivity import READINGS, SYMMETRIC_READS
from tensor_engine.primitives.base import parameter_law
from tensor_engine.primitives.route import UNCORRELATED_MEMBERS


def _stated(g: Graph, out: str) -> tuple:
    """The readings still stated at the op producing ``out`` after its certificates."""
    return measurable.stated(g.tensors[out].producer, measurable.analyse(g))


def _stem():
    g = Graph()
    vocab, d, e = g.dim("vocab"), g.dim("d", width=1), g.dim("e", width=1)
    return g, vocab, d, e, g.linear(g.input("tok", vocab), d, "E")


def _finish(g, z, vocab):
    g.loss(g.linear(z, vocab, "U"))
    return g


def _square(tied: bool):
    """y = (W h)^2, then W (tied, transposed) or a fresh W2 reads it."""
    g, vocab, d, e, h = _stem()
    a = g.linear(h, e, "W")
    y = g.mul(a, a, "y")
    z = g.linear(y, d, "use", shared="W") if tied else g.linear(y, d, "use")
    return _finish(g, z, vocab)


def test_square_is_even_yet_dependent():
    g = _square(tied=True)
    f = measurable.analyse(g)
    a, y = g.tensors["W"], g.tensors["y"]
    assert "W" not in f.parity[y.name]
    assert f.parity[a.name]["W"] == -1
    assert not f.independent(y, "W")
    assert VANISHING_Z_DOT in _stated(g, "use")


def test_square_read_by_a_fresh_matrix_discharges():
    g = _square(tied=False)
    assert not measurable.analyse(g).independent(g.tensors["y"], "W")
    assert measurable.analyse(g).independent(g.tensors["y"], "use")
    assert VANISHING_Z_DOT not in _stated(g, "use")


def _pair(dependent: bool):
    """a = W1 h and b: (W2 h) (W1 h) or the independent W2 h; W1 reads b transposed."""
    g, vocab, d, e, h = _stem()
    a = g.linear(h, e, "W1")
    b = g.linear(h, e, "W2")
    b = g.mul(b, a, "b") if dependent else b
    return _finish(g, g.linear(b, d, "use", shared="W1"), vocab), a, b


def test_zero_covariance_is_not_independence():
    g, a, b = _pair(dependent=True)
    f = measurable.analyse(g)
    assert par_mul(f.parity[a.name], f.parity[b.name]).get("W2") == -1      # E[a b] = 0
    assert "W1" in f.atoms[b.name] and f.atoms[a.name] & f.atoms[b.name] > {measurable.DATA}
    assert not f.independent(b, "W1")
    assert VANISHING_Z_DOT in _stated(g, "use")


def test_independent_pair_discharges():
    g, a, b = _pair(dependent=False)
    f = measurable.analyse(g)
    product = par_mul(f.parity[a.name], f.parity[b.name])
    assert product.get("W1") == product.get("W2") == -1
    assert f.independent(b, "W1")
    assert VANISHING_Z_DOT not in _stated(g, "use")


def _moe(own_router: bool):
    """A top-k route over SwiGLU experts whose scores come from a router on the shared input, or from the experts'
    own outputs (a reduction of W_down's output)."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts, topk = g.dim("experts", base_size=4, experts=1), g.dim("topk", base_size=2)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    gate = g.act(g.grouped(x, experts, ff, "W_gate"), "silu", "gate")
    values = g.grouped(g.mul(gate, g.grouped(x, experts, ff, "W_up"), "glu"), experts, d, "W_down")
    logits = (g.linear(x, experts, "W_router") if own_router
              else g.feature_reduce(values, (d,), (experts,), "own", "sum", (-1,), False))
    routed = g.route(g.act(logits, "sigmoid", "scores"), values, experts, topk, "routed")
    g.loss(g.linear(g.norm(routed, "lnf"), vocab, "unembed"))
    return g


def test_scores_read_from_the_values_are_dependent_on_them():
    g = _moe(own_router=False)
    f = measurable.analyse(g)
    assert "W_down" in f.sliced_along(g.tensors["W_down"], 0)
    assert not f.independent(g.tensors["scores"], "W_down")
    assert UNCORRELATED_MEMBERS in _stated(g, "routed")


def test_scores_from_a_separate_router_are_independent_of_w_down():
    g = _moe(own_router=True)
    f = measurable.analyse(g)
    assert "W_down" in f.sliced_along(g.tensors["W_down"], 0)
    assert f.atoms["scores"] == {measurable.DATA, "embed", "W_router"}
    assert f.independent(g.tensors["scores"], "W_down")
    assert UNCORRELATED_MEMBERS in _stated(g, "routed")     # also read at trained scale: no init certificate


def _scalar_moment(carried: bool):
    """x2 = u s with s the mean of W h broadcast, u = V h independent of W; W reads x2 transposed."""
    g, vocab, d, e, h = _stem()
    a, x2 = g.linear(h, e, "W"), g.linear(h, e, "V")
    if carried:
        s = g.feature_reduce(a, (e,), (), "s", "mean", (-1,), False)
        x2 = g.mul(x2, g.expand(s, (e,), "s_e", new=(0,)), "x2")
    return _finish(g, g.linear(x2, d, "use", shared="W"), vocab)


def test_scalar_statistic_carries_the_weight_into_later_vectors():
    g = _scalar_moment(carried=True)
    f = measurable.analyse(g)
    assert "W" in f.atoms["s"] and "W" in f.atoms["x2"]
    assert not f.independent(g.tensors["x2"], "W")
    assert VANISHING_Z_DOT in _stated(g, "use")


def test_without_the_scalar_factor_the_use_discharges():
    g = _scalar_moment(carried=False)
    assert "W" not in measurable.analyse(g).atoms["V"]
    assert VANISHING_Z_DOT not in _stated(g, "use")


def _detached(detach: bool):
    """W reads (transposed) either stop_gradient(W h) or an independent V h."""
    g, vocab, d, e, h = _stem()
    a = g.linear(h, e, "W")
    b = g.stop_gradient(a, "sg") if detach else g.linear(h, e, "V")
    return _finish(g, g.linear(b, d, "use", shared="W"), vocab)


def test_detach_keeps_value_dependence():
    g = _detached(detach=True)
    f = measurable.analyse(g)
    assert f.atoms["sg"] == f.atoms["W"] and not f.independent(g.tensors["sg"], "W")
    assert f.parity["sg"] == f.parity["W"]
    assert VANISHING_Z_DOT in _stated(g, "use")


def test_independent_branch_discharges_where_detach_does_not():
    g = _detached(detach=False)
    assert measurable.analyse(g).independent(g.tensors["V"], "W")
    assert VANISHING_Z_DOT not in _stated(g, "use")


def _discharged_reading_stated(g) -> bool:
    """Whether ``g`` states the symmetric input reading through a pairing an input can discharge
    (`positivity.SYMMETRIC_READS`): derived with the others (the Gaussian-only pairings, stated wherever their
    activation is) not charged."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(attainment, "READINGS", {key: tuple(r for r in premises if r is not SYMMETRIC_ACT_INPUT
                                                          or key in SYMMETRIC_READS)
                                               for key, premises in READINGS.items()})
        return SYMMETRIC_ACT_INPUT in derive_for(g, ADAM).stated


def _fixed_activation(growing: bool):
    """silu of an input odd only under one random draw: a linear map from data (growing: into width, else between
    fixed sizes) or a gain with a random init law."""
    g = Graph()
    c1, c2, d = g.dim("c1"), g.dim("c2"), g.dim("d", width=1)
    a = g.linear(g.input("x", c1), d if growing else c2, "P")
    y = g.act(a, "silu", "y")
    return _finish(g, g.linear(y, c2, "Q"), g.dim("vocab")), a, y


def _fixed_gain(growing: bool):
    g = Graph()
    d = g.dim("d", width=1)
    g.init_laws["gn"] = "normal"
    a = g.gain(g.input("x", d), "gn", (d,) if growing else ())
    y = g.act(a, "silu", "y")
    return _finish(g, y, g.dim("vocab")), a, y


@pytest.mark.parametrize("build, source", [(_fixed_activation, "P"), (_fixed_gain, "gn")])
def test_fixed_size_draw_keeps_symmetric_input_stated(build, source):
    g, a, y = build(growing=False)
    f = measurable.analyse(g)
    assert source in f.atoms[a.name] and f.parity[a.name].get(source) is None and source not in f.flips
    assert not f.symmetric(a) and not measurable.symmetric_input(f, y.producer)
    assert _discharged_reading_stated(g)


@pytest.mark.parametrize("build, source", [(_fixed_activation, "P")])
def test_growing_draw_discharges_symmetric_input(build, source):
    g, a, y = build(growing=True)
    f = measurable.analyse(g)
    assert source in f.flips and f.parity[a.name][source] == -1 and f.symmetric(a)
    assert measurable.symmetric_input(f, y.producer)
    assert not _discharged_reading_stated(g)


def _readout(growing: bool):
    """P reads a tensor independent of it: its shape grows (a certified flip) or both sides are fixed."""
    g = Graph()
    c1, c2, d = g.dim("c1"), g.dim("c2"), g.dim("d", width=1)
    side = d if growing else c2
    z = g.linear(g.linear(g.input("x", c1), side, "P0"), c1, "P")
    return _finish(g, z, g.dim("vocab"))


@pytest.mark.parametrize("growing", [False, True])
def test_independent_input_discharges_z_dot_for_any_size_of_draw(growing):
    """Z-dot needs a random draw its input is independent of, not a growing one."""
    g = _readout(growing)
    f = measurable.analyse(g)
    assert f.independent(g.tensors["P0"], "P") and "P" in f.draws and ("P" in f.flips) == growing
    assert VANISHING_Z_DOT not in _stated(g, "P")


def test_weight_read_back_on_its_fixed_size_input_stays_stated():
    """W (W^T c): c is a fixed-size input and W^T c depends on W."""
    g = Graph()
    k, d = g.dim("k"), g.dim("d", width=1)
    t = g.linear(g.input("c", k), d, "W")
    _finish(g, g.linear(t, k, "use", shared="W"), g.dim("vocab"))
    f = measurable.analyse(g)
    assert "W" in f.draws and not f.independent(t, "W")
    assert VANISHING_Z_DOT in _stated(g, "use")


def _scalar_gate(scalar: bool):
    """silu(y): y = (Wg x broadcast) * relu(W1 x), odd under Wg only through one scalar per position, or y = W2 x."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.linear(g.input("tok", vocab), d, "E")
    if scalar:
        h = g.act(g.linear(x, d, "W1"), "relu", "h")
        y = g.mul(g.expand(g.linear(x, (), "Wg"), (d,), "gate", new=(0,)), h, "y")
    else:
        y = g.linear(x, d, "W2")
    return _finish(g, g.act(y, "silu", "a"), vocab), y


def test_flip_through_a_scalar_is_not_entrywise_symmetric():
    g, y = _scalar_gate(scalar=True)
    f = measurable.analyse(g)
    assert f.parity[y.name]["Wg"] == -1
    assert not f.sliced[y.name] and not f.symmetric(y)
    assert _discharged_reading_stated(g)


def test_entrywise_odd_input_discharges_symmetric_activation():
    g, y = _scalar_gate(scalar=False)
    f = measurable.analyse(g)
    assert f.sliced_along(y, 0) == {"W2"} and f.symmetric(y)
    assert not _discharged_reading_stated(g)


def _pooled(kind: str):
    """A max or average pool after a linear map to channels."""
    g = Graph()
    c = g.dim("c", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), c, "W")
    h.producer.attrs.update(physical_shape=("batch", c, 2, 2), source_batch_axis=0)
    pooled = g.spatial_pool(h, "pool", {"kind": kind, "kernel_size": 2}, input_shape=("batch", c, 2, 2))
    return _finish(g, g.linear(g.reshape(pooled, pooled.dims, "tok"), g.dim("cls"), "V"), g.dim("vocab")), pooled


def test_max_pool_loses_parity_and_slices():
    g, pooled = _pooled("max")
    f = measurable.analyse(g)
    assert f.sliced_along(g.tensors["W"], 0) == {"W"}
    assert not f.sliced[pooled.name] and f.parity[pooled.name]["W"] == 0


def test_average_pool_keeps_parity_and_slices():
    g, pooled = _pooled("avg")
    f = measurable.analyse(g)
    assert f.sliced_along(pooled, 0) == {"W"} and f.parity[pooled.name]["W"] == -1


def test_a_slice_growing_along_another_axis_keeps_symmetric_input_stated():
    """W x over a fixed feature f into heads h, x carrying a width-growing d: each head's sign is shared along d, so
    its slices do not grow along width (refused, as a per-head gain is); contrast an output (h, e), e growing along
    width, whose rows flip every entry alone along both axes."""
    def build(widened: bool):
        g = Graph()
        h, d, f = g.dim("h", base_size=2, heads=1), g.dim("d", width=1), g.dim("f", base_size=4)
        out = (h, g.dim("e", width=1)) if widened else (h,)
        z = g.linear(g.input("x", (d, f), encoding="dense"), out, "W", over=(f,))
        return _finish(g, g.act(z, "silu", "y"), g.dim("vocab")), z
    for widened in (False, True):
        g, z = build(widened)
        f = measurable.analyse(g)
        assert f.sliced_along(z, 1, spread=True) == {"W"} and not f.sliced_along(z, 0)
        assert f.symmetric(z) is widened
        assert _discharged_reading_stated(g) is not widened


def test_slices_on_a_few_energetic_entries_keep_symmetric_input_stated():
    """A random gain on a one-hot position input has a slice per coordinate, but its energy is one entry's, z = g_p
    e_p: with probability independent of width g_p < -3 and hardswish(z) is all zero. The input's entries are not
    alike, so the reading stays stated; contrast a linear map of the same input, whose rows give alike entries."""
    def build(gain: bool):
        g = Graph()
        d = g.dim("d", width=1)
        x = g.input("pos", d, encoding="position_index")
        g.init_laws["gn"] = "normal"
        z = g.gain(x, "gn", (d,)) if gain else g.linear(g.norm(g.linear(x, d, "P"), "n"), d, "W")
        return _finish(g, g.act(z, "hardswish", "y"), g.dim("vocab")), z
    g, z = build(gain=True)
    f = measurable.analyse(g)
    assert f.sliced_along(z, 0) == {"gn"} and not f.sliced_along(z, 0, spread=True) and not f.symmetric(z)
    assert _discharged_reading_stated(g)
    g, z = build(gain=False)
    f = measurable.analyse(g)
    assert f.sliced_along(z, 0, spread=True) == {"W"} and f.symmetric(z)
    assert not _discharged_reading_stated(g)


def test_a_shared_random_parameter_is_an_atom_at_every_use():
    """Shared storage is drawn where it is first used (`GraphModel.first_use`): a randomly initialised bias b read
    again as a gain (whose own primitive starts at ones) is still the draw b there, so y = x * b depends on it and is
    odd under it; contrast the gain alone, its ones a known value."""
    def build(shared: bool):
        g = Graph()
        d = g.dim("d", width=1)
        x = g.input("x", d, encoding="dense")
        h = g.bias(x, "b", zero_init=False) if shared else x
        y = g.gain(x, "y", (d,), param_name="b") if shared else g.gain(x, "y", (d,))
        _finish(g, g.add(h, y, "s"), g.dim("vocab"))
        return g, y
    g, y = build(shared=True)
    f = measurable.analyse(g)
    assert "b" in f.atoms[y.name] and not f.independent(y, "b") and "b" in f.draws and f.parity[y.name]["b"] == -1
    g, y = build(shared=False)
    f = measurable.analyse(g)
    assert f.atoms[y.name] == {measurable.DATA} and not f.draws & {"y", "b"}


def test_a_dropout_mask_conditions_the_input():
    """dropout(W h) depends on its fresh mask and is odd under W entry by entry, but its entries are not alike given
    the mask (the zeroed ones carry nothing), so the symmetric reading stays stated; contrast W h."""
    def build(masked: bool):
        g, vocab, d, e, h = _stem()
        z = g.linear(h, e, "W")
        z = g.dropout(z, 0.5, "drop") if masked else z
        return _finish(g, g.act(z, "silu", "y"), vocab), z
    g, z = build(masked=True)
    f = measurable.analyse(g)
    assert "noise:drop" in f.atoms[z.name] and f.sliced_along(z, 0) == {"W"} and not f.symmetric(z)
    assert _discharged_reading_stated(g)
    g, z = build(masked=False)
    assert measurable.analyse(g).symmetric(z) and not _discharged_reading_stated(g)


@pytest.mark.parametrize("scanned", [True, False])
def test_a_scan_carries_value_dependence(scanned):
    """A prefix sum of W x along positions still depends on W, and its rule claims no oddness (generic): W reading it
    back keeps Z-dot and a silu of it keeps the symmetric reading; without the scan both discharge where certified."""
    g = Graph()
    width, inner = g.dim("width", width=1), g.dim("in")
    z = g.linear(g.input("x", inner, encoding="dense"), width, "W")
    s = g.scan(z, "prefix", "sum", 1) if scanned else z
    back = g.linear(s, inner, "back", shared="W")
    g.loss(g.linear(g.add(g.act(s, "silu", "y"), g.linear(back, width, "V"), "sum"), g.dim("out"), "U"))
    f = measurable.analyse(g)
    assert "W" in f.atoms[s.name] and f.symmetric(s) is not scanned
    assert VANISHING_Z_DOT in _stated(g, "back")
    assert _discharged_reading_stated(g) is scanned


def test_an_exhausted_sweep_budget_leaves_the_block_unknown(monkeypatch):
    """A stream that has not settled within the sweep budget makes every tensor after its start unknown (atoms None):
    no block use discharges Z-dot and no activation input is symmetric; with the budget it settles and they do."""
    from tensor_engine.roles import blocks
    from tests.derivation_grid import GRAPHS
    for exhausted in (True, False):
        monkeypatch.setattr(measurable, "SWEEP_BUDGET", 0 if exhausted else measurable.provenance.SWEEP_BUDGET)
        g = GRAPHS["deep"]()
        f = measurable.analyse(g)
        (block,) = blocks(g).values()
        up = next(op for op in block.ops if op.kind == "linear" and op.inputs[0].producer.kind == "norm")
        act = next(op for op in block.ops if op.kind == "act")
        assert (f.atoms[up.output.name] is None) is exhausted
        assert (VANISHING_Z_DOT in measurable.stated(up, f)) is exhausted
        assert measurable.symmetric_input(f, act) is not exhausted


def _split_storage(gain_first: bool):
    """b read outside a repeated block and inside it, not depth-tied: execution stores a copy per layer, each drawn by
    b's first use's law (`Param.init_use`, `GraphModel.initial_params`). ``gain_first``: a gain (ones) outside, a bias
    inside; else the bias (a random draw) outside and the gain inside."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    outside = g.gain(x, "pre", (d,), param_name="b") if gain_first else g.bias(x, "pre", zero_init=False,
                                                                                   param_name="b")
    s = g.stream(outside, "s", Mono.of(depth=1))
    inside = (g.bias(s, "branch", zero_init=False, param_name="b") if gain_first
              else g.gain(s, "branch", (d,), param_name="b"))
    _finish(g, g.norm(g.residual(s, inside, "res"), "n"), g.dim("vocab"))
    return g, inside


@pytest.mark.parametrize("gain_first", [True, False])
def test_each_storage_copy_is_drawn_by_the_first_use_law(gain_first):
    """Every copy is drawn by b's first use's law (`parameter_law`): the gain's ones leave b known at every use (no
    atom, no draw); a random bias makes it one sign-symmetric draw at every use (an atom the branch depends on, and a
    certified flip)."""
    g, inside = _split_storage(gain_first)
    f = measurable.analyse(g)
    random = parameter_law(inside.producer, synthetic=True) == "normal"
    assert ("b" in f.atoms[inside.name]) is random and f.independent(inside, "b") is not random
    assert ("b" in f.draws) is random and ("b" in f.flips) is random


def _shared_across_streams(gain_first: bool):
    """b read in two streams' blocks, not depth-tied (a gain's ones in one, a bias in the other; ``gain_first``: the
    gain's stream first). Execution draws each (b, layer) key once, every one by b's first use's law (`Param.init_use`),
    a deeper second stream's further copies included (`GraphModel.initial_params`)."""
    g = Graph()
    d = g.dim("d", width=1)
    s1 = g.stream(g.input("x", d, encoding="dense"), "s1", Mono.of(depth=1))
    first = g.gain(s1, "a", (d,), param_name="b") if gain_first else g.bias(s1, "a", zero_init=False, param_name="b")
    s2 = g.stream(g.residual(s1, first, "r1"), "s2", Mono.of(depth=1))
    second = g.bias(s2, "branch", zero_init=False, param_name="b") if gain_first else g.gain(s2, "branch", (d,),
                                                                                              param_name="b")
    _finish(g, g.norm(g.residual(s2, second, "r2"), "n"), g.dim("vocab"))
    return g, first, second


@pytest.mark.parametrize("gain_first", [True, False])
def test_a_deeper_stream_draws_further_copies_of_a_shared_parameter(gain_first):
    """With s1 two blocks deep and s2 three, the second use's further copy b__2 is drawn by the first use's law too: the
    gain's ones leave b known at both uses, a random bias makes it one sign-symmetric draw read at both (a flip)."""
    g, first, second = _shared_across_streams(gain_first)
    f = measurable.analyse(g)
    random = parameter_law(second.producer, synthetic=True) == "normal"
    assert all(("b" in f.atoms[t.name]) is random and f.independent(t, "b") is not random for t in (first, second))
    assert ("b" in f.draws) is random and ("b" in f.flips) is random


def _inside_first(gain_first: bool):
    """b's first use inside a repeated block (it draws every layer's copy), a later use outside reading copy 0."""
    g = Graph()
    d = g.dim("d", width=1)
    s = g.stream(g.input("x", d, encoding="dense"), "s", Mono.of(depth=1))
    inner = g.gain(s, "inner", (d,), param_name="b") if gain_first else g.bias(s, "inner", zero_init=False,
                                                                               param_name="b")
    r = g.residual(s, inner, "r")
    outer = g.bias(r, "outer", zero_init=False, param_name="b") if gain_first else g.gain(r, "outer", (d,),
                                                                                          param_name="b")
    _finish(g, g.norm(outer, "n"), g.dim("vocab"))
    return g


def _tied_across_depth():
    """b depth-tied in a block and read again outside: one copy, drawn by its first use."""
    g = Graph()
    d = g.dim("d", width=1)
    s = g.stream(g.input("x", d, encoding="dense"), "s", Mono.of(depth=1))
    r = g.residual(s, g.bias(s, "inner", zero_init=False, param_name="b"), "r")
    _finish(g, g.norm(g.gain(r, "outer", (d,), param_name="b"), "n"), g.dim("vocab"))
    g.tie_depth("b")
    return g


def _scanned_block():
    """A scan inside a repeated block, its parameters each drawn per layer."""
    g = Graph()
    d = g.dim("d", width=1)
    s = g.stream(g.input("x", d, encoding="dense"), "s", Mono.of(depth=1))
    c = g.scan(g.linear(s, d, "W"), "c", "sum", 1)
    _finish(g, g.norm(g.residual(s, g.bias(c, "bc", zero_init=False), "r"), "n"), g.dim("vocab"))
    return g


_OFFSETS = {"cancelled": lambda g, z: g.offset(g.act(z, "sigmoid", name="s"), "y", value=-0.5),
            "opposed": lambda g, z: g.offset(g.act(g.act(z, "tanh", name="t"), "exp", name="s"), "y", value=-1.0),
            "underived": lambda g, z: g.offset(g.act(z, "gelu", name="s"), "y", value=-1.0),
            "derived": lambda g, z: g.offset(g.act(z, "sigmoid", name="s"), "y", value=1.0),
            "centred": lambda g, z: g.offset(z, "y", value=1.0),
            "floored": lambda g, z: g.offset(g.act(z, "relu", name="s"), "y", value=1.0)}


def _offset(kind: str, zero: bool = False):
    """y = an offset of z = W_z relu(W_in x) (zero-init where ``zero``: grown), read through a norm."""
    g = Graph()
    o = g.dim("out")
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in"), "relu", name="h")
    y = _OFFSETS[kind](g, g.linear(h, o, "W_z", zero_init=zero))
    g.loss(g.linear(g.norm(y, "n"), o, "W_out"))
    return g, y


@pytest.mark.parametrize("kind, zero, decision", [("cancelled", False, False), ("opposed", False, False),
                                                  ("underived", False, None), ("derived", False, True),
                                                  ("centred", True, None), ("centred", False, True),
                                                  ("floored", False, True)])
def test_offset_mean_is_decided_from_its_inputs_mean(kind, zero, decision):
    """`offset_lower`'s attained side c E[x] >= 0: a derived mean cancelled or a positive floor against c reads
    unattained (the norm then states its divisor), an underived or grown one is stated, a centred, derived or floored
    one on c's side discharges it."""
    g, y = _offset(kind, zero)
    assert measurable.offset_mean(measurable.analyse(g), y.producer) is decision
    d = derive_for(g, ADAM)
    assert (OFFSET_MEAN_KEPT in d.stated) is (decision is None)
    assert any(item.name == OFFSET_MEAN_KEPT.name and item.outcome is Decision.FAILED
               for item in d.decided) is (decision is False)
    assert (attained_divisors("y") in d.stated) is (decision is False)


def _shifted_twice(scale: Mono, second: float) -> Graph:
    """(s + 1) + second, s = scale * W1 x, read by a linear map."""
    g = Graph()
    hidden = g.dim("hidden", width=1)
    s = g.scale(g.linear(g.input("x", g.dim("in")), hidden, "W1"), scale, name="s")
    g.loss(g.linear(g.offset(g.offset(s, "p", value=1.0), "m", value=second), g.dim("out"), "W_out"))
    return g


@pytest.mark.parametrize("scale, second, cancelled", [(Mono.of(width=-1), -1.0, True), (Mono.of(width=-1), -2.0, False),
                                                      (ONE, -1.0, False)])
def test_an_offset_cancelling_its_inputs_constant_withholds_the_coefficients_reading_it(scale, second, cancelled):
    """(s + 1) - 1 is s: where s vanishes, the offset's reading max(x, 1) is attained by neither term, so the premise
    is refuted on a ray and the coefficients that read the output are withheld; a constant that survives (-2) or a
    remainder of the constant's size (s of order 1) keeps the reading."""
    d = derive_for(_shifted_twice(scale, second), ADAM)
    refused = [issue for issue in d.issues if isinstance(issue, NotDerived) and OFFSET_MEAN_KEPT.name in issue]
    assert [set(issue.params) for issue in refused] == ([{"W1", "W_out"}] if cancelled else [])
    rays = [item.ray for item in d.decided if item.name == OFFSET_MEAN_KEPT.name and item.outcome is Decision.FAILED]
    assert any(rays) is cancelled


def test_a_zero_offset_is_refused():
    """x + 0 is x: read as an attained O(1) constant it would lift a vanishing x to 1."""
    g = Graph()
    x = g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W1")
    with pytest.raises(ValueError, match="nonzero"):
        g.offset(x, "c", value=0.0)


@pytest.mark.parametrize("second, cancelled", [(1.0, True), (2.0, False)])
def test_a_sum_cancelling_its_operands_constants_withholds_the_coefficients_reading_it(second, cancelled):
    """(1 + s1) - (second + s2) of independent vanishing s1, s2: equal constants cancel exactly, which refutes the sum's
    separation premise on a ray (the operands' correlation tends to -1); unequal ones leave a constant."""
    g = Graph()
    hidden, x = g.dim("hidden", width=1), g.input("x", g.dim("in"))
    a, b = (g.offset(g.scale(g.linear(x, hidden, w), Mono.of(width=-1), name="s" + w), "c" + w, value=c)
            for w, c in (("W1", 1.0), ("W2", second)))
    g.loss(g.linear(g.add(a, g.scale(b, ONE, name="neg", base_factor=-1.0), "sum"), g.dim("out"), "W_out"))
    d = derive_for(g, ADAM)
    refused = [issue for issue in d.issues if isinstance(issue, NotDerived) and INIT_SUM_SEPARATION.name in issue]
    assert [set(issue.params) for issue in refused] == ([{"W1", "W2", "W_out"}] if cancelled else [])
    assert (INIT_SUM_SEPARATION in d.op_stated.get("sum", ())) is not cancelled


def _offset_activation(fn, c, power=-1):
    g = Graph()
    hidden = g.dim("hidden", width=1)
    s = g.scale(g.linear(g.input("x", g.dim("in")), hidden, "W1"), Mono.of(width=power), name="s")
    g.loss(g.linear(g.offset(g.act(s, fn, name="a"), "m", value=c), g.dim("out"), "W_out"))
    return derive_for(g, ADAM)


@pytest.mark.parametrize("c, opposed", [(-0.5, True), (0.5, False)])
def test_an_offset_opposing_an_activations_derived_mean_withholds_the_coefficients_reading_it(c, opposed):
    """sigmoid(s) + c, E sigmoid = 1/2: c = -1/2 leaves the odd part alone (size s, not the 1 the rule reads), which
    the lineage cannot see past the activation, so the decided premise withholds."""
    d = _offset_activation("sigmoid", c)
    refused = [issue for issue in d.issues if isinstance(issue, NotDerived) and OFFSET_MEAN_KEPT.name in issue]
    assert [set(issue.params) for issue in refused] == ([{"W1", "W_out"}] if opposed else [])
    assert OFFSET_MEAN_KEPT not in d.stated


def test_an_offset_on_an_underived_mean_states_its_premise():
    """exp(s) - 1: no mean of exp is derived, so the premise is neither passed nor refuted: it is stated."""
    assert OFFSET_MEAN_KEPT in _offset_activation("exp", -1.0).stated


def test_a_sum_whose_lineage_is_not_read_states_the_missing_core(monkeypatch):
    """Without the verified core the operands' constants are not compared: the derivation says so."""
    monkeypatch.setattr(core, "_LIB", None)
    g = Graph()
    hidden, x = g.dim("hidden", width=1), g.input("x", g.dim("in"))
    a, b = (g.offset(g.linear(x, hidden, w), "c" + w, value=1.0) for w in ("W1", "W2"))
    g.loss(g.linear(g.add(a, b, "sum"), g.dim("out"), "W_out"))
    assert core.UNAVAILABLE in derive_for(g, ADAM).stated
