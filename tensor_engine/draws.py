"""Init-draw decisions on tensors' lineages (`lineage`, `provenance.init_provenance`), decided by the verified core
(`Core/Draws.lean`, the protocol in `Core/DrawsApi.lean`). Without the core nothing is certified: every decision is
False (`core.UNAVAILABLE` is stated)."""
from __future__ import annotations

import functools
from fractions import Fraction

from . import core, lineage
from .checks import Passed
from .exponents import ONE
from .graph import Tensor
from .provenance import InitProvenance, zero_mean

_COUPLING = {lineage.Coupling.NONE: 0, lineage.Coupling.SCALED: 1, lineage.Coupling.NORMED: 2,
             lineage.Coupling.CENTRED: 3}


def _rat(q) -> str:
    q = Fraction(q)
    return f"{q.numerator} {q.denominator}"


def _list(items) -> str:
    items = list(items)
    return " ".join([str(len(items)), *items])


class _Encoder:
    """One request's tokens: each source and dim named by its first appearance."""

    def __init__(self):
        self.ids: dict = {}

    def id(self, obj) -> str:
        return self.ids.setdefault(obj, str(len(self.ids)))

    def ids_of(self, objs) -> str:
        return _list(map(self.id, objs))

    def frame(self, f: lineage.Frame) -> str:
        dims = [f"{self.id(d)} {'_' if d.base_size is None else d.base_size} {int(d.size == ONE)}" for d in f.dims]
        return " ".join([_list(dims), _rat(f.block[0]), _rat(f.block[1]), self.ids_of(f.gathered),
                         self.ids_of(f.layout)])

    def piece(self, p: lineage.Piece) -> str:
        via = "_" if p.via is None else _list(f"{self.id(s)} {int(v == -1)}" for s, v in sorted(p.via))
        axes = range(len(p.image)) if p.axes is None else p.axes
        return " ".join([self.frame(p.frame), _list(f"{_rat(lo)} {_rat(hi)}" for lo, hi in p.region),
                         _list(f"{_rat(lo)} {_rat(hi)}" for lo, hi in p.image), str(int(p.own)), via,
                         str(_COUPLING[p.coupled]), _list(map(str, axes)), _list(map(str, sorted(p.repeats)))])

    def lineage(self, read: dict) -> str:
        return _list(f"{self.id(name)} {_list(map(self.piece, pieces))}" for name, pieces in read.items())


@functools.lru_cache(maxsize=1 << 16)
def _ask(text: str) -> bool:
    """The core's answer to a draw request; a refusal raises and is not cached."""
    status, _, answer = core.request(text).partition(" ")
    if status != "ok" or answer not in ("true", "false"):
        raise core.CoreError(f"{text.split(' ', 1)[0]}: {answer}")
    return answer == "true"


def _uncertified(*args) -> bool:
    return False


def distinct_request(t: Tensor, axes, out: InitProvenance, free: tuple[int, ...] = ()) -> str:
    e, read = _Encoder(), out.lineage.get(t.name, {})
    zero = bool(lineage.norms(read)) and zero_mean(t.name, out)
    extents = _list("_" if d.extent is None else str(d.extent) for d in t.dims)
    return " ".join(["draws.distinct", e.lineage(read), extents, _list(map(str, axes)), _list(map(str, free)),
                     str(int(zero)), e.ids_of(sorted(out.pretrained & read.keys())),
                     e.ids_of(sorted(out.undetermined))])


def copies_request(t: Tensor, axes, out: InitProvenance) -> str:
    e = _Encoder()
    return " ".join(["draws.copies", e.lineage(out.lineage.get(t.name, {})), _list(map(str, axes)),
                     e.ids_of(sorted(out.undetermined))])


def disjoint_request(a: Tensor, b: Tensor, out: InitProvenance) -> str:
    e = _Encoder()
    return " ".join(["draws.disjoint", *(e.lineage(out.lineage.get(t.name, {})) for t in (a, b)),
                     e.ids_of(sorted(out.undetermined))])


def fresh_request(op, out: InitProvenance) -> str:
    e = _Encoder()
    inputs = _list(e.ids_of(out.lineage.get(t.name, {})) for t in op.inputs)
    return " ".join(["draws.fresh", e.id(op.param.name), inputs, e.ids_of(sorted(out.undetermined))])


@core.verified(_uncertified)
def distinct(t: Tensor, axes, out: InitProvenance, free: tuple[int, ...] = ()) -> Passed:
    """Whether ``t``'s entries at coordinates differing along its feature ``axes`` (whatever they are along ``free``)
    read distinct draws, any read through a fixed-size norm uncorrelated about a zero mean (`zero_mean`)."""
    return _ask(distinct_request(t, axes, out, free))


@core.verified(_uncertified)
def copies(t: Tensor, axes, out: InitProvenance) -> Passed:
    """Whether ``t`` reads every source only as copies along each of its feature ``axes``."""
    return _ask(copies_request(t, axes, out))


@core.verified(_uncertified)
def disjoint(a: Tensor, b: Tensor, out: InitProvenance) -> Passed:
    """Whether ``a`` and ``b`` read no common draw (outside reads through a fixed-size norm and distinct uses)."""
    return _ask(disjoint_request(a, b, out))


@core.verified(_uncertified)
def fresh(op, out: InitProvenance) -> Passed:
    """Whether no input of ``op`` reads its parameter's draw."""
    return _ask(fresh_request(op, out))
