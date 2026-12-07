"""Mean-zero residual writes, certified by the verified core (`formal/TensorEngine/Core/MeanZero.lean`).

A stream update adds a term jointly odd in its summed writes (`roles.summed_writes`). This module encodes, for the
core, whether a sign flip of one of the block's own sign-symmetric draws negates that term and leaves the update's
stream input and the earlier layers' state unchanged (`certify_integral_given`: then at init the term, where
integrable, is mean zero given them). Every
op is a node with its declared facts; a per-layer buffer, whose values the graph does not hold, and the earlier layers'
state (one opaque function of everything they read) carry no facts. Without the core nothing is certified."""
from __future__ import annotations

import functools

from . import core
from .graph import Graph, Op, Tensor
from .primitives import of
from .primitives.base import PARAM, sign_symmetric_draw
from .provenance import Parity, cached, zero_at_init
from .roles import blocks, summed_writes

ZERO = "<zero at init>"     # `certified`'s answer for a term zero at init (no parameter's name)
_SEP = "\t"                 # joins a key's kind and parts (no name holds it)


class _Encoder:
    """The nodes of `Core.MeanZero` for one update's block (``block``), each tensor's index once encoded."""

    def __init__(self, graph: Graph, block):
        self.graph, self.block, self.blocks = graph, block, blocks(graph)
        self.inside = {id(op) for op in block.ops}
        self.nodes: list[str] = []
        self.index: dict[int, int] = {}
        self.leaves: dict[str, int] = {}
        self.open_: set[int] = set()       # tensors being encoded: a re-entry is a dependence cycle

    def _add(self, node: str) -> int:
        self.nodes.append(node)
        return len(self.nodes) - 1

    def leaf(self, node: str) -> int:
        """A leaf shared by every read (a key, zero); an unknown value (`t`) is added fresh per read."""
        if node not in self.leaves:
            self.leaves[node] = self._add(node)
        return self.leaves[node]

    def key(self, kind: str, *parts: str) -> int:
        """The environment's key of a ``kind`` (param, input, noise, copy) named by ``parts``."""
        return self.leaf(f"k {core._name(_SEP.join((kind, *parts)))}")

    def _started(self, t: Tensor):
        """The block whose earlier layers ``t`` carries: a stream start's."""
        return self.blocks.get(t.name) if t.producer is not None and of(t.producer).stream_role == "start" else None

    def _outside(self, block) -> list[Tensor]:
        """What ``block``'s ops read from outside it, the stream's own start excepted."""
        made = {id(op.output) for op in block.ops}
        return list({id(t): t for op in block.ops for t in op.inputs
                     if id(t) not in made and t is not block.stream}.values())

    def _deps(self, t: Tensor) -> list[Tensor]:
        if t.producer is None:
            return []
        if (block := self._started(t)) is not None:
            return [*t.producer.inputs, *self._outside(block)]
        return list(t.producer.inputs)

    def tensor(self, t: Tensor) -> int:
        """``t``'s node, its inputs' encoded first (an explicit stack: graphs are deeper than Python's recursion)."""
        stack = [(t, False)]
        while stack:
            x, ready = stack.pop()
            if id(x) in self.index:
                continue
            if ready:
                self.open_.discard(id(x))
                self.index[id(x)] = self._node(x)
            elif id(x) not in self.open_:
                self.open_.add(id(x))
                stack.append((x, True))
                stack.extend((d, False) for d in self._deps(x) if id(d) not in self.index)
        return self.index[id(t)]

    def _at(self, t: Tensor) -> int:
        """An input's node; one still open (a cycle through an earlier layers' state) is of unknown value."""
        return self._add("t") if id(t) in self.open_ else self.tensor(t)

    def _node(self, t: Tensor) -> int:
        if t.producer is None:
            return self.key("input", t.name)
        if (block := self._started(t)) is not None:
            return self._earlier(t, block)
        return self.op(t.producer)

    def _earlier(self, t: Tensor, block) -> int:
        """The stream ``t`` at a typical layer: the earlier layers' state, a function of what they read (no facts)."""
        reads = [self._at(x) for x in self._deps(t)]
        for op in block.ops:
            if op.param is not None:
                reads.append(self.key("copy", "param", op.param.name, t.name))
            if of(op).noise_channel(op) is not None:
                reads.append(self.key("copy", "noise", op.output.name, t.name))
        if any("buffer" in op.attrs for op in block.ops):
            reads.append(self._add("t"))
        return self._add(_op(reads, (), (), all(of(op).defined(op) for op in block.ops)))

    def _slots(self, op: Op) -> list[int]:
        """``op``'s inputs' nodes, then its parameter's (`PARAM`), its noise draw's and its buffer's where it has them."""
        nodes = [self._at(x) for x in op.inputs]
        if (p := op.param) is not None:
            own = id(op) in self.inside
            nodes.append(self.leaf("z") if zero_at_init(p)
                         else self.key("param", p.name) if own else self.key("copy", "param", p.name, op.output.name))
        if of(op).noise_channel(op) is not None:
            nodes.append(self.key("noise", op.output.name))
        if "buffer" in op.attrs:
            nodes.append(self._add("t"))
        return nodes

    def op(self, op: Op) -> int:
        """``op``'s node with its declared facts; a noise op's are not checked against execution, so it has none."""
        prim, slots = of(op), self._slots(op)
        position = {**{i: i for i in range(len(op.inputs))}, **({PARAM: len(op.inputs)} if op.param else {})}
        noisy = prim.noise_channel(op) is not None
        odd = () if noisy else tuple(position[s] for s in prim.odd_slots(op) if s in position)
        joint = ((tuple(position.values()),) if position and not noisy and _summed(op) else ())
        return self._add(_op(slots, odd, joint, prim.defined(op)))

    def term(self, op: Op, writes: tuple[int, ...]) -> int:
        """The term update ``op`` adds to its carry: jointly odd in its summed writes (``writes``)."""
        return self._add(_op(self._slots(op), (), (writes,), of(op).defined(op)))


def _summed(op: Op) -> bool:
    """Whether negating all of ``op``'s slots negates it: a `flip_sum` op whose `flip_parity` says so (padding with a
    constant does not; the fact `tests/test_measurable.py` checks)."""
    odd, prim = Parity.of({"k": -1}), of(op)
    return prim.flip_sum and prim.flip_parity(op, [odd] * len(op.inputs), odd if op.param else None).get("k") == -1


def _op(inputs, odd, joint, total: bool) -> str:
    groups = [str(len(joint)), *(" ".join([str(len(j)), *map(str, j)]) for j in joint)]
    return " ".join(["o", str(len(inputs)), *map(str, inputs), str(len(odd)), *map(str, odd), *groups,
                     "1" if total else "0"])


def _candidates(graph: Graph, block) -> list[str]:
    """The block's own sign-symmetric draws: read only inside it, one copy per layer (not depth-tied)."""
    inside = {id(op) for op in block.ops}
    reads: dict[str, list[Op]] = {}
    for op in graph.ops:
        if op.param is not None:
            reads.setdefault(op.param.name, []).append(op)
    return [name for name, ops in reads.items()
            if all(id(op) in inside and not op.param.depth_tied and not zero_at_init(op.param)
                   and sign_symmetric_draw(op) for op in ops)]


def request(graph: Graph, update: Op) -> str | None:
    """The `meanzero.certify` request for ``update``'s term (None: it sums no writes in a block)."""
    writes = summed_writes(update)
    block = blocks(graph).get(Graph.stream_of(update.output).name)
    if not writes or block is None or update not in block.updates:
        return None
    e = _Encoder(graph, block)
    given = (e.tensor(update.inputs[0]), e.tensor(block.stream))     # the stream input, the earlier layers' state
    target = e.term(update, writes)
    keys = _candidates(graph, block)
    return " ".join(["meanzero.certify", str(len(e.nodes)), *e.nodes, str(target), "2", *map(str, given),
                     str(len(keys)), *(core._name(_SEP.join(("param", k))) for k in keys)])


@functools.lru_cache(maxsize=1 << 12)
def _ask(text: str) -> str:
    """The core's answer to a request; a refusal raises and is not cached."""
    status, _, answer = core.request(text).partition(" ")
    if status != "ok":
        raise core.CoreError(f"meanzero.certify: {answer}")
    return answer


def _read(answer: str) -> str | None:
    kind, _, key = answer.partition(" ")
    if kind in ("zero", "none") and not key:
        return ZERO if kind == "zero" else None
    prefix, _, name = core._unname(key).partition(_SEP)
    if kind == "odd" and prefix == "param" and name:
        return name
    raise core.CoreError(f"meanzero.certify answered {answer!r}")


def _uncertified(text: str) -> str | None:
    return None


@core.verified(_uncertified)
def certify(text: str) -> str | None:
    """The core's certificate for a request (`certify_integral_given`, `certify_zero_integral`): the draw whose flip
    makes the term mean zero at init given its stream input, `ZERO`, or None."""
    return _read(_ask(text))


def certified(graph: Graph, update: Op) -> str | None:
    """`certify` for ``update``'s term (None: no certificate, or no summed writes), once per `provenance.memoized`."""
    def compute():
        text = request(graph, update)
        return None if text is None else certify(text)
    return cached(("certified write", update.output.name), graph, compute)
