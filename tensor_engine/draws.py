"""Draw independence, decided by the verified core (`formal/TensorEngine/Core/Draws.lean`; soundness statements in
`Proofs/Core/Draws.lean`): which summands or operands are independent, which parameters are private draws and which
sums are fresh. The facts it decides on are read here off the init provenance and the primitives' rules. Without the
core every summand is dependent and no draw private (`core.UNAVAILABLE` is stated)."""
from __future__ import annotations

import functools
from collections.abc import Iterable, Sequence

from . import core
from .graph import Op, Tensor, total_size


@functools.lru_cache(maxsize=1 << 16)
def _ask(text: str) -> bool:
    """The core's answer to a draw request; a refusal raises and is not cached."""
    status, _, answer = core.request(text).partition(" ")
    if status != "ok" or answer not in ("true", "false"):
        raise core.CoreError(f"{text.split(' ', 1)[0]}: {answer}")
    return answer == "true"


def _dependent(*args) -> bool:
    """Without the core: dependent, not private, not fresh."""
    return False


@core.verified(_dependent)
def apart(sources: Iterable[frozenset]) -> bool:
    """Values of these random sources are independent: pairwise disjoint, a residual stream's (`STREAMED`) meeting no
    nonempty other (`apart_sound`); with the sources other than the stream mutually independent, the sets' tuples
    are (`apart_indep`)."""
    from .primitives.base import STREAMED
    ids = {STREAMED: 0}
    parts = [sorted(ids.setdefault(s, len(ids)) for s in part) for part in sources]
    return _ask(" ".join(["draws.apart 0", str(len(parts)), *(" ".join(map(str, [len(p), *p])) for p in parts)]))


def summands_apart(summands: Iterable[tuple[Tensor | Op, ...]], prov) -> bool:
    """Every pair of summands (each its factors; an additive parameter's op) has disjoint data and init sources.
    Assumed: distinct graph inputs are independent of each other and of the init draws (`apart_indep`'s premise)."""
    from .primitives.base import random_sources, unknown_value

    def sources(term):
        if isinstance(term, Op):
            return {("param", term.param.name)} if term.param.name not in prov.zero and unknown_value(term) else set()
        if term.name in prov.deterministic:
            return set()
        return random_sources(term) | {("data", name) for name in prov.reads[term.name]}

    return apart(frozenset().union(*map(sources, part)) for part in summands)


def _count(count) -> list[str]:
    return [str(len(count.axes)), *(f"{count.get(a).numerator} {count.get(a).denominator}" for a in count.axes)]


def _bit(flag) -> str:
    return "1" if flag else "0"


class _Graph:
    """The request's graph: ``roots`` with their ops, upstream tensors first (with theirs too where ``deep``), then
    ``flat`` tensors, each with the facts `Core/Draws.lean` reads."""

    def __init__(self, prov, roots: Iterable[Tensor], deep: bool, flat: Iterable[Tensor] = ()):
        self.prov, self.index, self.nodes, order, seen = prov, {}, [], [], set()
        stack = [(t, False, False) for t in reversed(list(flat))] + [(t, True, False) for t in reversed(list(roots))]
        while stack:
            t, with_op, done = stack.pop()
            if done:
                order.append((t, with_op))
            elif id(t) not in seen:
                seen.add(id(t))
                with_op = with_op and t.producer is not None
                stack.append((t, with_op, True))
                stack += [(x, deep, False) for x in reversed(t.producer.inputs)] if with_op else []
        self.draws = {name: i for i, name in enumerate(sorted({t.producer.param.name for t, with_op in order
                                                                if with_op and t.producer.param is not None}))}
        for t, with_op in order:
            self.index[id(t)] = len(self.nodes)
            self.nodes.append(self._node(t, with_op))

    def _node(self, t: Tensor, with_op: bool) -> str:
        from .primitives.base import random_sources
        lineage, drawn = self.prov.lineage[t.name], {s[1] for s in random_sources(t) if s[0] == "param"}
        reads = [i for name, i in self.draws.items() if name in lineage or name in drawn]
        op = self._op(t.producer) if with_op else "_"
        return " ".join([str(len(reads)), *map(str, reads), _bit(t.name not in self.prov.deterministic),
                         _bit(t.name in self.prov.zero_values), op])

    def _op(self, op: Op) -> str:
        from .primitives import of
        prim, p = of(op), op.param
        linear, n = prim.linear_inputs(op), len(op.inputs)
        zero = p is not None and not op.value_mapped and p.name in self.prov.zero | self.prov.zero_constants
        random = p is not None and self._random(op)
        sum_ = prim.slot_sum(op)
        affine = prim.affine and not random
        slots = [i for i in linear if isinstance(i, int)]
        return " ".join(["o", *_count(op.output.size), str(n), *(str(self.index[id(x)]) for x in op.inputs),
                         str(len(slots)), *map(str, slots), _bit(sum_), _bit(prim.affine),
                         _bit(sum_ and prim.forward_zero(op, [True] * n, True if p is not None else None)),
                         _bit(affine and prim.forward_zero(op, [True] * n, zero if p is not None else None)),
                         self._param(op, linear, random, zero)])

    def _random(self, op: Op) -> bool:
        from .primitives.base import unknown_value
        return op.param.name not in self.prov.zero and unknown_value(op) is not None

    def _param(self, op: Op, linear, random: bool, zero: bool) -> str:
        from .primitives import of
        from .primitives.base import sign_symmetric_draw
        prim, p = of(op), op.param
        if p is None:
            return "_"
        drawn = not p.tied and p.name not in self.prov.zero and sign_symmetric_draw(op)
        dims = p.in_dims if prim.applies_matrix(op) and prim.param_transposed(op) else p.out_dims
        return " ".join(["p", str(self.draws[p.name]), _bit(drawn), _bit(op.value_mapped),
                         _bit(prim.applies_matrix(op) and "param" in linear), *_count(total_size(dims)), _bit(random),
                         _bit(zero)])

    def text(self) -> str:
        return " ".join([str(len(self.nodes)), *self.nodes])

    def term(self, term: Tensor | Op) -> str:
        return f"w {self.index[id(term.output)]}" if isinstance(term, Op) else f"v {self.index[id(term)]}"


@core.verified(_dependent)
def private(op: Op, prov, readers: Sequence[Tensor] = ()) -> bool:
    """``op``'s parameter is an untied zero-mean draw that neither its inputs nor ``readers`` read: flipping W's sign
    negates W and fixes the inputs and readers (`isPrivate_sound`). That W x is then independent of draw-free vectors
    rests on W's Gaussian law given them, assumed, not proved."""
    g = _Graph(prov, [op.output], False, readers)
    return _ask(" ".join(["draws.private", g.text(), str(g.index[id(op.output)]), str(len(readers)),
                          *(str(g.index[id(t)]) for t in readers)]))


@core.verified(_dependent)
def fresh(summands: Sequence[tuple[Tensor | Op, ...]], prov, init_law) -> bool:
    """All but one random summand (each its factors, an additive parameter's op alone, or none for a constant) carry a
    private Gaussian draw linearly at growing counts. Proved (`freshSum_sound`): the init values' cross terms average
    to zero over the draws' sign flips. Not proved: the growth and Gaussian gates, which carry the callers' reading
    that the draw and its transpose leave vanishing relative overlaps with draw-free probes (the first step's
    E[a_i . d a_j], `POPULATION_FRESH_SUM`), a stated approximation."""
    from .init_law import InitLaw
    terms = [t.output if isinstance(t, Op) else t for part in summands for t in part]
    g = _Graph(prov, terms, True)
    return _ask(" ".join(["draws.fresh", g.text(), _bit(init_law == InitLaw.GAUSSIAN), str(len(summands)),
                          *(" ".join([str(len(part)), *map(g.term, part)]) for part in summands)]))
