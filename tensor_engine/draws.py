"""Init-draw decisions on tensors' lineages (`lineage`, `provenance.init_provenance`), decided by the verified core
(`Core/Draws.lean`, the protocol in `Core/DrawsApi.lean`). A tensor whose lineage is not recorded certifies nothing.
Without the core nothing is certified: every decision is False (`core.UNAVAILABLE` is stated)."""
from __future__ import annotations

import functools
from fractions import Fraction

from . import core, lineage
from .assumptions import Stated
from .checks import Passed
from .exponents import ONE
from .graph import Tensor
from .provenance import InitProvenance, zero_mean

DISTINCT_USES = Stated(
    "distinct uses of one matrix independent",
    "two tensors read as independent although both read one random matrix W (not pretrained, over a growing summed "
    "side): every pair of their pieces reading a common draw are uses W x and W y (read directly, through a norm or "
    "spread) whose inputs have an odd product in some source, so E[x y] = 0 (`Proofs/Core/Draws.lean`: "
    "`integral_mul_eq_zero_of_oddProduct`; exact for a draw's sign flip, in the width limit for an own-values flip). "
    "Not proved: that (1/n) x.y, the covariance of (W x)_i and (W y)_i given x and y, tends to it (a law of large "
    "numbers), and that W x, W y and functions of them are then independent (Gaussian conditioning's width limit; at a "
    "finite width they share W's rows)")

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

    def lineage(self, read: dict | None) -> str:
        """A lineage, or `_`: not recorded."""
        if read is None:
            return "_"
        return _list(f"{self.id(name)} {_list(map(self.piece, pieces))}" for name, pieces in read.items())


@functools.lru_cache(maxsize=1 << 12)
def _ask(text: str) -> bool:
    """The core's answer to a draw request; a refusal raises and is not cached."""
    status, _, answer = core.request(text).partition(" ")
    if status != "ok" or answer not in ("true", "false"):
        raise core.CoreError(f"{text.split(' ', 1)[0]}: {answer}")
    return answer == "true"


def _uncertified(*args) -> bool:
    return False


def distinct_request(t: Tensor, axes, out: InitProvenance, free: tuple[int, ...] = ()) -> str:
    e, read = _Encoder(), out.lineage.get(t.name)
    zero = read is not None and bool(lineage.norms(read)) and zero_mean(t.name, out)
    extents = _list("_" if d.extent is None else str(d.extent) for d in t.dims)
    return " ".join(["draws.distinct", e.lineage(read), extents, _list(map(str, axes)), _list(map(str, free)),
                     str(int(zero)), e.ids_of(sorted(out.pretrained & (read or {}).keys())),
                     e.ids_of(sorted(out.undetermined))])


def copies_request(t: Tensor, axes, out: InitProvenance) -> str:
    e = _Encoder()
    return " ".join(["draws.copies", e.lineage(out.lineage.get(t.name)), _list(map(str, axes)),
                     e.ids_of(sorted(out.undetermined))])


def disjoint_request(a: Tensor, b: Tensor, out: InitProvenance, uses: bool) -> str:
    e = _Encoder()
    return " ".join(["draws.disjoint", str(int(uses)), *(e.lineage(out.lineage.get(t.name)) for t in (a, b)),
                     e.ids_of(sorted(out.undetermined))])


def fresh_request(op, out: InitProvenance) -> str:
    e = _Encoder()
    inputs = _list("_" if t.name not in out.lineage else e.ids_of(out.lineage[t.name]) for t in op.inputs)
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
def disjoint(a: Tensor, b: Tensor, out: InitProvenance, uses: bool) -> Passed:
    """Whether ``a`` and ``b`` read no common draw, or with ``uses`` none but through distinct uses of one matrix
    (`DISTINCT_USES`)."""
    return _ask(disjoint_request(a, b, out, uses))


@core.verified(_uncertified)
def fresh(op, out: InitProvenance) -> Passed:
    """Whether no input of ``op`` reads its parameter's draw."""
    return _ask(fresh_request(op, out))
