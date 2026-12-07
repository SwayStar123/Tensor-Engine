"""Mean-zero residual writes, certified by the verified core (`formal/TensorEngine/Core/MeanZero.lean`).

A stream update's term is its increment over its carry, u(.., w) - u(.., 0) in its summed writes w
(`roles.summed_writes`), which enter it affinely (u(.., -w) + u(.., w) = 2 u(.., 0), `tests/test_core_mean_zero.py`):
the term is odd in them jointly. At init it is mean zero given the earlier blocks where a sign flip of one of the
block's own sign-symmetric draws negates it and leaves the update's stream input and the earlier layers' state
unchanged (`certify_integral`, where it is integrable). This module encodes that question: every op a node with its declared
facts (`Primitive.odd_slots`, `Primitive.flip_sum`, `Primitive.defined`); a parameter read in the update's block a
key of its own name, read anywhere else a key of that read alone; a zero-initialised parameter a zero; a graph input or
a noise draw a key; a per-layer buffer, whose values the graph does not hold, a node of unknown dependence; a stream's
start the earlier layers' state, one opaque function of the start's input, everything its block reads from outside it,
the other layers' copies of its parameters and noise, and its buffers. Without the core nothing is certified."""
from __future__ import annotations

import functools

from . import core
from .graph import Graph, Op, Tensor
from .primitives import of
from .primitives.base import PARAM, sign_symmetric_draw

ZERO = "<zero at init>"     # `certified`'s answer for a term zero at init (no parameter's name)


class _Encoder:
    """The nodes of `Core.MeanZero` for one update's block (``block``), each tensor's index once encoded."""

    def __init__(self, graph: Graph, block):
        from .roles import blocks
        self.graph, self.block, self.blocks = graph, block, blocks(graph)
        self.inside = {id(op) for op in block.ops}
        self.nodes: list[str] = []
        self.index: dict[int, int] = {}
        self.leaves: dict[str, int] = {}

    def _add(self, node: str) -> int:
        self.nodes.append(node)
        return len(self.nodes) - 1

    def leaf(self, node: str) -> int:
        if node not in self.leaves:
            self.leaves[node] = self._add(node)
        return self.leaves[node]

    def key(self, name: str) -> int:
        return self.leaf(f"k {core._name(name)}")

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
                self.index[id(x)] = self._node(x)
            else:
                stack.append((x, True))
                stack.extend((d, False) for d in self._deps(x) if id(d) not in self.index)
        return self.index[id(t)]

    def _node(self, t: Tensor) -> int:
        if t.producer is None:
            return self.key(f"input:{t.name}")
        if (block := self._started(t)) is not None:
            return self._earlier(t, block)
        return self.op(t.producer)

    def _earlier(self, t: Tensor, block) -> int:
        """The stream ``t`` at a typical layer: the earlier layers' state, a function of what they read (no facts)."""
        reads = [self.index[id(x)] for x in self._deps(t)]
        for op in block.ops:
            if op.param is not None:
                reads.append(self.key(f"{op.param.name}@{t.name}"))
            if of(op).noise_channel(op) is not None:
                reads.append(self.key(f"noise:{op.output.name}@{t.name}"))
        if any("buffer" in op.attrs for op in block.ops):
            reads.append(self.leaf("t"))
        return self._add(_op(reads, (), (), all(of(op).defined(op) for op in block.ops)))

    def _slots(self, op: Op) -> list[int]:
        """``op``'s inputs' nodes, then its parameter's (`PARAM`), its noise draw's and its buffer's where it has them."""
        nodes = [self.tensor(x) for x in op.inputs]
        if (p := op.param) is not None:
            own = id(op) in self.inside
            nodes.append(self.leaf("z") if p.zero_init and p.pretrained is None
                         else self.key(p.name if own else f"{p.name}@{op.output.name}"))
        if of(op).noise_channel(op) is not None:
            nodes.append(self.key(f"noise:{op.output.name}"))
        if "buffer" in op.attrs:
            nodes.append(self.leaf("t"))
        return nodes

    def op(self, op: Op) -> int:
        """``op``'s node with its declared facts; a noise op's are not checked against execution, so it has none."""
        prim, slots = of(op), self._slots(op)
        position = {**{i: i for i in range(len(op.inputs))}, **({PARAM: len(op.inputs)} if op.param else {})}
        noisy = prim.noise_channel(op) is not None
        odd = () if noisy else tuple(position[s] for s in prim.odd_slots(op) if s in position)
        joint = ((tuple(position.values()),) if prim.flip_sum and position and not noisy else ())
        return self._add(_op(slots, odd, joint, prim.defined(op)))

    def term(self, op: Op, writes: tuple[int, ...]) -> int:
        """The term update ``op`` adds to its carry: jointly odd in its summed writes (``writes``)."""
        return self._add(_op(self._slots(op), (), (writes,), of(op).defined(op)))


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
            if all(id(op) in inside and not op.param.depth_tied and sign_symmetric_draw(op) for op in ops)]


def request(graph: Graph, update: Op) -> str | None:
    """The `meanzero.certify` request for ``update``'s term (None: it sums no writes in a block)."""
    from .roles import blocks, summed_writes
    writes = summed_writes(update)
    block = blocks(graph).get(Graph.stream_of(update.output).name)
    if not writes or block is None or update not in block.updates:
        return None
    e = _Encoder(graph, block)
    given = (e.tensor(update.inputs[0]), e.tensor(block.stream))     # the stream input, the earlier layers' state
    target = e.term(update, writes)
    keys = _candidates(graph, block)
    return " ".join(["meanzero.certify", str(len(e.nodes)), *e.nodes, str(target), "2", *map(str, given),
                     str(len(keys)), *map(core._name, keys)])


@functools.lru_cache(maxsize=1 << 12)
def _ask(text: str) -> str:
    """The core's answer to a request; a refusal raises and is not cached."""
    status, _, answer = core.request(text).partition(" ")
    if status != "ok":
        raise core.CoreError(f"meanzero.certify: {answer}")
    return answer


def _read(answer: str) -> str | None:
    kind, _, key = answer.partition(" ")
    if kind not in ("zero", "odd", "none") or (kind == "odd") != bool(key):
        raise core.CoreError(f"meanzero.certify answered {answer!r}")
    return ZERO if kind == "zero" else core._unname(key) if kind == "odd" else None


def _uncertified(text: str) -> str | None:
    return None


@core.verified(_uncertified)
def certify(text: str) -> str | None:
    """The core's certificate for a request (`certify_integral`, `certify_zero_integral`): the draw whose flip makes
    the term mean zero given its stream input, `ZERO`, or None."""
    return _read(_ask(text))


def certified(graph: Graph, update: Op) -> str | None:
    """`certify` for ``update``'s term (None: no certificate, or no summed writes), once per `provenance.memoized`."""
    from .provenance import cached      # cycle: provenance reads the roles, which read this

    def compute():
        text = request(graph, update)
        return None if text is None else certify(text)
    return cached(("certified write", update.output.name), graph, compute)
