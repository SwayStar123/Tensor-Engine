"""Mean-zero residual writes, certified by the verified core (`formal/TensorEngine/Core/MeanZero.lean`).

A stream update adds a term jointly odd in its summed writes (`roles.summed_writes`). This module encodes, for the
core, whether the joint sign flip of a set of the block's own sign-symmetric draws negates that term and leaves the
update's stream input and the earlier layers' state unchanged (`certify_integral_given`: then at init the term, where
integrable, is mean zero given them). Every op is a node with its declared facts; the earlier layers' state is one
opaque function of everything they read. A fixed buffer (`Graph.fixed_buffers`) is a key; any other buffer is of
unknown dependence. Without the core nothing is certified."""
from __future__ import annotations

import functools

from . import core
from .graph import Graph, Op, Tensor
from .primitives import of
from .primitives.base import PARAM, sign_symmetric_draw
from .provenance import Parity, cached, zero_at_init
from .roles import blocks, summed_writes

ZERO: frozenset[str] = frozenset()      # `certified`'s answer for a term zero at init (no draw to flip)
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
        """The environment's key of a ``kind`` (param, input, noise, buffer, copy) named by ``parts``."""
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
            if "buffer" in op.attrs:
                reads.append(self._buffer(op, ("copy", "buffer", op.attrs["buffer"], t.name)))
        return self._add(_op(reads, (), (), all(of(op).defined(op) for op in block.ops)))

    def _slots(self, op: Op) -> list[int]:
        """``op``'s inputs' nodes, then its parameter's (`PARAM`), noise draw's and buffer's where it has them."""
        nodes = [self._at(x) for x in op.inputs]
        if (p := op.param) is not None:
            own = id(op) in self.inside
            nodes.append(self.leaf("z") if zero_at_init(p)
                         else self.key("param", p.name) if own else self.key("copy", "param", p.name, op.output.name))
        if of(op).noise_channel(op) is not None:
            nodes.append(self.key("noise", op.output.name))
        if "buffer" in op.attrs:
            nodes.append(self._buffer(op, ("buffer", op.attrs["buffer"])))
        return nodes

    def _buffer(self, op: Op, key: tuple[str, ...]) -> int:
        """A fixed buffer's key (one value for every read); any other buffer is unknown (`t`, fresh per read)."""
        return self.key(*key) if op.attrs["buffer"] in self.graph.fixed_buffers else self._add("t")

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


def _sets(block, update: Op, keys: list[str]) -> list[tuple[str, ...]]:
    """The key sets the core tries: each draw alone, and the outermost draws of the update's writes (those in ``keys``
    after which no other is read on the way to the update). A set mixing an odd branch with an even one fails whole;
    its odd subsets are not tried."""
    inside, cone, todo = {id(op.output): op for op in block.ops}, {}, [update.inputs[i] for i in summed_writes(update)]
    while todo:
        op = inside.get(id(todo.pop()))
        if op is not None and id(op) not in cone:
            cone[id(op)] = op
            todo += op.inputs
    ops = [op for op in block.ops if id(op) in cone]        # in execution order: a use comes after its input
    uses: dict[int, list[Op]] = {}
    for op in ops:
        for x in op.inputs:
            uses.setdefault(id(x), []).append(op)
    after: dict[int, set[str]] = {}     # op -> the draws read strictly after it
    for op in reversed(ops):
        after[id(op)] = set().union(*(after[id(u)] | ({u.param.name} if u.param is not None else set())
                                      for u in uses.get(id(op.output), ())))
    reads: dict[str, set[str]] = {}     # a key read here -> the keys read after any of its reads
    for op in ops:
        if op.param is not None and op.param.name in keys:
            reads.setdefault(op.param.name, set()).update(after[id(op)] & set(keys))
    last = tuple(k for k in keys if k in reads and not reads[k] - {k})
    return list(dict.fromkeys([*((k,) for k in keys), *((last,) if last else ())]))


def request(graph: Graph, update: Op) -> str | None:
    """The `meanzero.certify` request for ``update``'s term (None: it sums no writes in a block)."""
    writes = summed_writes(update)
    block = blocks(graph).get(Graph.stream_of(update.output).name)
    if not writes or block is None or update not in block.updates:
        return None
    e = _Encoder(graph, block)
    given = (e.tensor(update.inputs[0]), e.tensor(block.stream))     # the stream input, the earlier layers' state
    target = e.term(update, writes)
    sets = _sets(block, update, _candidates(graph, block))
    return " ".join(["meanzero.certify", str(len(e.nodes)), *e.nodes, str(target), "2", *map(str, given),
                     str(len(sets)), *(" ".join([str(len(s)), *(core._name(_SEP.join(("param", k))) for k in s)])
                                       for s in sets)])


@functools.lru_cache(maxsize=1 << 12)
def _ask(text: str) -> str:
    """The core's answer to a request; a refusal raises and is not cached."""
    status, _, answer = core.request(text).partition(" ")
    if status != "ok":
        raise core.CoreError(f"meanzero.certify: {answer}")
    return answer


def _read(answer: str) -> frozenset[str] | None:
    kind, *rest = answer.split(" ")
    if kind in ("zero", "none") and not rest:
        return ZERO if kind == "zero" else None
    if kind == "odd" and rest and rest[0].isdigit() and int(rest[0]) == len(rest) - 1 > 0:
        names = [core._unname(key).partition(_SEP) for key in rest[1:]]
        if all(prefix == "param" and sep and name for prefix, sep, name in names):
            return frozenset(name for _, _, name in names)
    raise core.CoreError(f"meanzero.certify answered {answer!r}")


def _uncertified(text: str) -> frozenset[str] | None:
    return None


@core.verified(_uncertified)
def certify(text: str) -> frozenset[str] | None:
    """The core's certificate for a request (`certify_integral_given`, `certify_zero_integral`): the draws whose joint
    flip makes the term mean zero at init (where integrable) given its stream input, `ZERO`, or None."""
    return _read(_ask(text))


def certified(graph: Graph, update: Op) -> frozenset[str] | None:
    """`certify` for ``update``'s term (None: no certificate, or no summed writes), once per `provenance.memoized`."""
    def compute():
        text = request(graph, update)
        return None if text is None else certify(text)
    return cached(("certified write", update.output.name), graph, compute)
