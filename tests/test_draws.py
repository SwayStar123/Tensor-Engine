"""Draw independence in the verified core (`tensor_engine/draws.py`, `Core/Draws.lean`): its verdicts on graphs whose
answer is known, its refusals, and the conservative path without the core."""
from __future__ import annotations

import pytest

from tensor_engine import Graph, core, draws
from tensor_engine.init_law import InitLaw
from tensor_engine.primitives.base import STREAMED
from tensor_engine.provenance import init_provenance


def _graph():
    g = Graph()
    d = g.dim("features", width=1)
    x = g.input("x", d, encoding="dense")
    h = g.act(x, "relu", name="h")
    q = g.linear(h, d, "w")
    t = {"x": x, "q": q, "nonlinear": g.act(q, "relu", name="nonlinear"), "gated": g.mul(x, q, "gated")}
    t["reused"] = g.mul(t["nonlinear"], q, "reused")
    t["tied"] = g.linear(h, d, "shared")
    g.linear(h, d, "second_use", shared="shared")
    t["bias"] = g.bias(x, "random_bias", zero_init=False).producer
    t["another"] = g.linear(h, d, "another")
    t["biased"] = g.bias(t["another"], "other_bias", zero_init=False)
    t["mixed"] = g.linear(q, d, "mixed")
    return g, t


FRESH = [("x", "q"), ("x", "gated"), ("x", "bias"), ("q", "bias"), ("x", "q", "another"), ("x", "biased"),
         ("q", "mixed")]
SHARED = [("x", "q", "nonlinear"), ("nonlinear", "gated"), ("x", "nonlinear"), ("x", "reused"), ("x", "tied")]


@pytest.mark.parametrize("names, expected", [(n, True) for n in FRESH] + [(n, False) for n in SHARED],
                         ids=lambda v: "+".join(v) if isinstance(v, tuple) else str(v))
def test_sum_freshness_requires_a_private_draw_and_a_linear_path(names, expected):
    """A private draw carried linearly makes a summand fresh; a nonlinear map, a draw another summand reads, or a
    tied draw does not; a non-Gaussian init proves no sum of two random summands."""
    g, t = _graph()
    prov = init_provenance(g)
    summands = tuple((t[name],) for name in names)
    assert draws.fresh(summands, prov, InitLaw.GAUSSIAN) is expected
    assert draws.fresh(summands, prov, InitLaw.ORTHOGONAL) is False


def test_a_draw_is_private_unless_its_input_or_a_reader_reads_it():
    g, t = _graph()
    prov = init_provenance(g)
    assert draws.private(t["q"].producer, prov)
    assert draws.private(t["mixed"].producer, prov)
    assert draws.private(t["mixed"].producer, prov, (t["q"],))
    assert not draws.private(t["tied"].producer, prov)
    assert draws.private(t["another"].producer, prov, (t["q"],))
    assert not draws.private(t["q"].producer, prov, (t["gated"],))


def test_mixed_reads_no_reader_of_its_own_draw():
    """A reader downstream of the draw (`mixed` reads `w` through `q`) makes `w` not private to it."""
    g, t = _graph()
    prov = init_provenance(g)
    assert draws.private(t["q"].producer, prov, (t["x"],))
    assert not draws.private(t["q"].producer, prov, (t["mixed"],))


@pytest.mark.parametrize("sources, expected", [
    ([{"a"}, {"b"}, set()], True),
    ([{"a"}, {"a", "b"}], False),
    ([{STREAMED}, set()], True),
    ([{STREAMED}, {"b"}], False),
    ([{"a"}, set(), {STREAMED}], False),
])
def test_sources_are_apart_when_disjoint_and_a_stream_is_alone(sources, expected):
    assert draws.apart(map(frozenset, sources)) is expected


def test_summands_of_shared_data_are_not_apart():
    g, t = _graph()
    prov = init_provenance(g)
    assert draws.summands_apart(((t["q"],), (t["bias"],)), prov)
    assert not draws.summands_apart(((t["x"],), (t["gated"],)), prov)


@pytest.mark.parametrize("request_, reply", [
    ("draws.apart 0 1 2 1", "error unexpected end of input"),
    ("draws.apart 0 0 7", "error trailing input"),
    ("draws.private 1 0 0 0 x 0 0", "error expected an op, got 'x'"),
    ("draws.fresh 0 1 1 1 u 0", "error expected a term, got 'u'"),
    ("draws.fresh 1 0 0 0 o 1 1 0 0 0 0 0 0 0 _ 1 0", "error a zero denominator"),
    ("draws.other", "error unknown op 'draws.other'"),
])
def test_malformed_draw_requests_are_refused(request_, reply):
    assert core.request(request_) == reply


def test_a_refused_request_raises():
    with pytest.raises(core.CoreError, match="draws.apart"):
        draws._ask("draws.apart 0 1 2 1")


def test_without_the_core_summands_are_dependent(monkeypatch):
    """The conservative path: nothing apart, private or fresh, and `core.UNAVAILABLE` names it."""
    g, t = _graph()
    prov = init_provenance(g)
    monkeypatch.setattr(core, "_LIB", None)
    assert not draws.apart([frozenset({"a"}), frozenset({"b"})])
    assert not draws.summands_apart(((t["q"],), (t["bias"],)), prov)
    assert not draws.private(t["q"].producer, prov)
    assert not draws.fresh(((t["x"],), (t["q"],)), prov, InitLaw.GAUSSIAN)
    assert "dependent" in core.UNAVAILABLE.statement



def test_a_first_step_without_the_core_states_it(monkeypatch):
    """A fresh sum's summands then read dependent: their uses refuse, and `core.UNAVAILABLE` names the cause."""
    from tests.first_step_mhc_cases import _predict
    with_core = _predict("summed_fresh", "adam")
    monkeypatch.setattr(core, "_LIB", None)
    without = _predict("summed_fresh", "adam")
    assert core.UNAVAILABLE in without.stated and core.UNAVAILABLE not in with_core.stated
    assert set(without.params) < set(with_core.params) and set(without.refused)
