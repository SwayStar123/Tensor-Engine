"""The verified core's draw decisions (`tensor_engine.draws`, `Core/Draws.lean`): agreement with the recorded oracle,
the cases the core refuses, the protocol's refusals and the fallback."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest import mock

import pytest

from tensor_engine import core, draws, lineage
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Dim, Op, Param, Tensor
from tensor_engine.provenance import InitProvenance
from tensor_engine.torch_ops import Context

needs_core = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")
ORACLE = Path(__file__).parent / "golden" / "core_draws_oracle.txt"   # request, tab, the former Python deciders' answer

WIDE, HEADS, PAIR = Dim("d", Mono.of(width=1), 8), Dim("h", ONE, 4), Dim("k", ONE, 2)
HALF = (Fraction(0), Fraction(1, 2)), (Fraction(1, 2), Fraction(1))


def _tensor(*dims: Dim) -> Tensor:
    return Tensor("t", dims)


def _out(*reads: dict, **fields) -> InitProvenance:
    return InitProvenance(lineage={f"t{i}" if i else "t": read for i, read in enumerate(reads)}, **fields)


def _pieces(read: dict, name: str) -> list:
    return list(read[name])


@needs_core
def test_the_core_agrees_with_the_oracle():
    """The core answers every request the former Python deciders answered over the corpus (`tests/test_init_along.py`,
    the first-step mHC cases, the frontier replicas' fast tier) as they did; the corpus decides each op both ways."""
    rows = [line.split("\t") for line in ORACLE.read_text(encoding="utf-8").splitlines()]
    ops = {"draws.distinct", "draws.copies", "draws.disjoint", "draws.fresh"}
    assert {(text.split()[0], answer) for text, answer in rows} == {(op, a) for op in ops for a in ("true", "false")}
    differ = [(text.split()[0], answer, core.request(text)) for text, answer in rows
              if core.request(text) != f"ok {answer}"]
    assert not differ, differ[:5]


@needs_core
def test_an_own_read_is_distinct_along_its_axis_and_a_broadcast_is_not():
    own = lineage.source("W", (WIDE,))
    broadcast = lineage.copied(lineage.source("b", ()), (None,))
    assert draws.distinct(_tensor(WIDE), [0], _out(own))
    assert not draws.distinct(_tensor(WIDE), [0], _out(broadcast))
    assert draws.copies(_tensor(WIDE), [0], _out(broadcast)) and not draws.copies(_tensor(WIDE), [0], _out(own))


@needs_core
def test_nothing_is_certified_through_an_undetermined_or_pretrained_source():
    own = lineage.source("W", (WIDE,))
    assert not draws.distinct(_tensor(WIDE), [0], _out(own, unsettled={"s": ["W"]}))
    assert not draws.distinct(_tensor(WIDE), [0], _out(own, pretrained=frozenset({"W"})))
    assert draws.distinct(_tensor(HEADS), [], _out(own, pretrained=frozenset({"W"})))     # no axis: nothing to certify


@needs_core
def test_a_normed_read_needs_a_zero_mean():
    """Read through a fixed-size input's norm, entries are uncorrelated only about a zero mean (`zero_mean`)."""
    read = lineage.normed(lineage.source("x", (HEADS,)), (WIDE,))
    out = _out(read, law={}, parity={"t": {}})
    assert not draws.distinct(_tensor(WIDE), [0], out)
    assert draws.distinct(_tensor(WIDE), [0], replace(out, law={"t": "gaussian"}))


@needs_core
def test_two_centred_pieces_on_one_line_are_not_one_read():
    """Two own pieces of one frame and line read distinct entries along it, but not when centred (correlated through
    their group's mean): the former deciders certified these two, each one coordinate of a fixed axis, with
    overlapping images."""
    piece = _pieces(lineage.source("W", (PAIR,)), "W")[0]
    parts = [((Fraction(0), Fraction(1, 2)),), ((Fraction(1, 4), Fraction(3, 4)),)]
    centred = [replace(piece, region=r, image=r, coupled=lineage.Coupling.CENTRED) for r in parts]
    assert not draws.distinct(_tensor(PAIR), [0], _out({"W": frozenset(centred)}))
    plain = [replace(p, coupled=lineage.Coupling.SCALED) for p in centred]
    assert draws.distinct(_tensor(PAIR), [0], _out({"W": frozenset(plain)}))


@needs_core
def test_blocks_of_different_layouts_are_not_compared():
    """A block is a coordinate of its layout only: two frames of different layouts may read one entry whatever their
    blocks (the former deciders compared them along an axis, and certified these two halves distinct)."""
    piece = _pieces(lineage.source("W", (WIDE,)), "W")[0]
    a = replace(piece, region=(HALF[0],), frame=lineage.Frame((WIDE,), HALF[0]))
    b = replace(piece, region=(HALF[1],), frame=lineage.Frame((WIDE,), HALF[1], layout=(HEADS, WIDE)))
    assert not draws.distinct(_tensor(WIDE), [0], _out({"W": frozenset({a, b})}))
    one = replace(b, frame=lineage.Frame((WIDE,), HALF[1]))
    assert draws.distinct(_tensor(WIDE), [0], _out({"W": frozenset({a, one})}))


@needs_core
def test_copies_need_the_whole_axis():
    """A broadcast covering half the axis leaves the other half reading nothing of it: no copies (the former deciders
    said copies); nor along an axis the pieces do not have."""
    broadcast = lineage.copied(lineage.source("b", ()), (None,))
    piece = _pieces(broadcast, "b")[0]
    assert not draws.copies(_tensor(WIDE), [0], _out({"b": frozenset({replace(piece, region=(HALF[0],))})}))
    assert draws.copies(_tensor(WIDE), [0], _out(broadcast)) and not draws.copies(_tensor(WIDE), [1], _out(broadcast))


@needs_core
def test_an_input_reading_the_parameter_is_not_fresh():
    w = Param("W", (WIDE,))
    x, y = Tensor("x", (WIDE,)), Tensor("y", (WIDE,))
    op = Op("add", (x,), y, param=w)
    assert draws.fresh(op, InitProvenance(lineage={"x": lineage.source("V", (WIDE,))}))
    assert not draws.fresh(op, InitProvenance(lineage={"x": lineage.source("W", (WIDE,))}))


@needs_core
def test_malformed_requests_are_refused():
    assert core.request("draws.copies 0 1").startswith("error ")                       # truncated
    assert core.request("draws.fresh 0 0 0 extra").startswith("error ")                # trailing input
    assert core.request("draws.distinct 0 0 0 0 2 0 0").startswith("error ")           # a bit of 2
    assert core.request("draws.copies 1 0 1 0 0 1 0 1 0 0 0 0 1 _ 0 0 0 0 0 0").startswith("error ")  # bad coupling
    with pytest.raises(core.CoreError):
        draws._ask("draws.nope")


@needs_core
def test_a_degenerate_piece_certifies_nothing():
    """An empty image interval maps every coordinate to one entry: never distinct."""
    piece = _pieces(lineage.source("W", (WIDE,)), "W")[0]
    flat = replace(piece, image=((Fraction(1, 2), Fraction(1, 2)),))
    assert not draws.distinct(_tensor(WIDE), [0], _out({"W": frozenset({flat})}))


def _context(out: InitProvenance) -> Context:
    return Context(size=lambda d: 1, base_size=None, factor=lambda op: 1.0, init_scale=None, multiplier=None,
                   base_residuals=None, base_std={}, draws=lambda: out)


def _decisions(ctx: Context) -> list[bool]:
    """Each decision on a case the core certifies (`test_each_decision_is_certified_in_the_core`)."""
    t, u, x = _tensor(WIDE), Tensor("u", (WIDE,)), Tensor("x", (WIDE,))
    return [ctx.distinct(t, [0]), ctx.copies(u, [0]), ctx.disjoint(t, u),
            ctx.fresh(Op("add", (x,), t, param=Param("V", (WIDE,))))]


CASES = InitProvenance(lineage={"t": lineage.source("W", (WIDE,)), "x": lineage.source("W", (WIDE,)),
                                "u": lineage.copied(lineage.source("b", ()), (None,))})


@needs_core
def test_each_decision_is_certified_in_the_core():
    ctx = _context(CASES)
    assert _decisions(ctx) == [True] * 4 and not ctx.stated


def test_without_the_core_nothing_is_certified_and_it_is_stated():
    """With the core forced off, every decision on the cases the core certifies is False and `UNAVAILABLE` stated."""
    ctx = _context(CASES)
    with mock.patch.object(core, "_LIB", None):
        assert _decisions(ctx) == [False] * 4
    assert list(ctx.stated) == [core.UNAVAILABLE]


@needs_core
def test_a_tensor_whose_lineage_is_not_recorded_certifies_nothing():
    """A tensor missing from the init provenance reads as unknown, not as reading no draw."""
    ctx = _context(InitProvenance(lineage={}))
    assert _decisions(ctx) == [False] * 4


@needs_core
def test_distinct_uses_certify_disjoint_only_stated():
    """Two uses of one matrix W, on inputs odd and even in a source s: no common draw but through distinct uses,
    certified as `DISTINCT_USES`; on inputs both odd in s (an even product), not."""
    def uses(*parities):
        return InitProvenance(lineage={name: lineage.source("W", (WIDE,), frozenset(p))
                                       for name, p in zip("tu", parities)})
    t, u = _tensor(WIDE), Tensor("u", (WIDE,))
    odd = uses({("s", -1)}, set())
    assert not draws.disjoint(t, u, odd, False) and draws.disjoint(t, u, odd, True)
    ctx = _context(odd)
    assert ctx.disjoint(t, u) and list(ctx.stated) == [draws.DISTINCT_USES]
    both = uses({("s", -1)}, {("s", -1)})
    assert not draws.disjoint(t, u, both, True) and not draws.disjoint(t, u, uses({("s", 0)}, set()), True)
