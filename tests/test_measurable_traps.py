"""Traps of `measurable`: each unsound discharge is refused on its graph and fires on a contrasting graph that
differs only in the trap's feature (X^2 even yet dependent, zero covariance without independence, conditioning on a
selection, scalar moments, detach, fixed-size draws, trained values)."""
from __future__ import annotations

import pytest

from tensor_engine import ADAM, Graph, derive_for, measurable
from tensor_engine.assumptions import SYMMETRIC_ACT_INPUT, VANISHING_Z_DOT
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
    assert "W" not in f.odd_flips(y)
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
    assert "W2" in f.uncorrelated(a, b)
    assert "W1" in f.atoms[b.name] and f.atoms[a.name] & f.atoms[b.name] > {measurable.DATA}
    assert not f.independent(b, "W1")
    assert VANISHING_Z_DOT in _stated(g, "use")


def test_independent_pair_discharges():
    g, a, b = _pair(dependent=False)
    f = measurable.analyse(g)
    assert {"W1", "W2"} <= f.uncorrelated(a, b)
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


def test_scores_read_from_the_values_keep_members_stated():
    g = _moe(own_router=False)
    f = measurable.analyse(g)
    assert "W_down" in f.atoms["scores"] and not f.independent(g.tensors["scores"], "W_down")
    assert f.sliced_along(g.tensors["W_down"], 0)
    assert UNCORRELATED_MEMBERS in _stated(g, "routed")


def test_scores_from_a_separate_router_discharge_members():
    g = _moe(own_router=True)
    f = measurable.analyse(g)
    assert f.atoms["scores"] == {measurable.DATA, "embed", "W_router"}
    assert f.sliced_along(g.tensors["W_down"], 0)
    assert UNCORRELATED_MEMBERS not in _stated(g, "routed")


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
    assert not f.odd_flips(a) and not measurable.symmetric_input(f, y.producer)
    assert SYMMETRIC_ACT_INPUT in derive_for(g, ADAM).stated


@pytest.mark.parametrize("build, source", [(_fixed_activation, "P"), (_fixed_gain, "gn")])
def test_growing_draw_discharges_symmetric_input(build, source):
    g, a, y = build(growing=True)
    f = measurable.analyse(g)
    assert source in f.flips and f.odd_flips(a) >= {source}
    assert measurable.symmetric_input(f, y.producer)
    assert SYMMETRIC_ACT_INPUT not in derive_for(g, ADAM).stated


def _readout(growing: bool):
    """P reads a tensor independent of it: its shape grows (a certified flip) or both sides are fixed."""
    g = Graph()
    c1, c2, d = g.dim("c1"), g.dim("c2"), g.dim("d", width=1)
    side = d if growing else c2
    z = g.linear(g.linear(g.input("x", c1), side, "P0"), c1, "P")
    return _finish(g, z, g.dim("vocab"))


@pytest.mark.parametrize("growing", [False, True])
def test_a_matrix_on_an_independent_input_discharges_whatever_its_size(growing):
    """Z-dot is an independence reading: a random draw its input does not read discharges it, fixed-size or not (only
    the symmetry readings need a growing flip)."""
    g = _readout(growing=growing)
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
    assert "W" in f.flips and not f.independent(t, "W")
    assert VANISHING_Z_DOT in _stated(g, "use")


@pytest.mark.parametrize("phase", [measurable.Phase.CHANGE, measurable.Phase.COTANGENT])
def test_init_evidence_never_applies_to_a_trained_value(phase):
    g, vocab, d, e, h = _stem()
    a = g.linear(h, e, "W")
    b = g.linear(h, e, "V")
    _finish(g, g.linear(g.mul(a, b, "ab"), d, "use"), vocab)
    f = measurable.analyse(g)
    assert f.atoms_of(a) is not None and f.independent(a, "V") and "W" in f.odd_flips(a)
    assert f.sliced_along(a, 0) and "W" in f.uncorrelated(a, b) | f.odd_flips(a)
    assert f.atoms_of(a, phase) is None
    assert not f.independent(a, "V", phase)
    assert f.odd_flips(a, phase) == frozenset()
    assert f.uncorrelated(a, b, phase) == frozenset()
    assert f.sliced_along(a, 0, phase) == frozenset()
