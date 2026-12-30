"""Term witnesses: each op's executed kernel at one seeded generic point, for the core's term-vs-kernel differential
(`Core/TermBind.lean`). The graph runs once as a float64 `GraphModel` (`liveness.executed`) at small extents (`sizes`:
every label at least 2, positions 2 `SIZE` + 1, each stream one block), every parameter redrawn from a seeded standard
normal (no zero or constant start hides a term's parameter), so each op's inputs are a seeded generic point of what it reads in the model (an input a
softmax makes positive stays positive). Per op with a valued term, its kernel (`Primitive.run`, the code
`GraphModel.execute` runs) is rerun forward and `torch.autograd.grad` backward at a seeded cotangent; the interpreter
(`defn/run.py`) only lays the tensors out over the term's labels and supplies the context leaves (factor, buffers,
tables, draws), never a compared value. A witness line carries the label extents of both projections (`vt`, `prog`),
their context leaves, the inputs, parameter, output and gradients; why an op has none is returned instead."""
from __future__ import annotations

import math
import struct
from copy import deepcopy
from dataclasses import dataclass, replace

import torch

from . import core, primitives
from .defn import reads, scalar, term
from .defn.run import _Interpreter
from .defn.memo import term_for
from .errors import DerivationError
from .graph import Dim
from .liveness import executed
from .rulecheck_fields import token

LEAVES = (term.Fac, term.Buf, term.Const, term.Pred, term.Draw, term.Param)   # what the interpreter's context supplies
SIZE = 2        # a dim's witness extent unless a label needs more: the least at which no label is a singleton
SEED = 0


@dataclass(frozen=True)
class Witness:
    """One op's witness, each tensor flat (row-major) over its node's labels in wire order."""
    vt_extents: tuple[int, ...]
    vt_leaves: tuple            # (node, value) of each `vt` node of a context leaf class (`LEAVES`)
    prog_extents: tuple[int, ...]
    prog_leaves: tuple          # the same of the `prog` program's nodes
    xs: tuple                   # each input (None: the term reads it nowhere)
    w: torch.Tensor | None
    y: torch.Tensor
    dy: torch.Tensor
    dxs: tuple
    dw: torch.Tensor | None


class Unwitnessed(ValueError):
    """Why an op has no witness."""


def _hex(t: torch.Tensor) -> str:
    return ",".join(struct.pack(">d", v).hex().upper() for v in t.reshape(-1).tolist()) or "-"


def _tensors(ts) -> str:
    return ";".join("_" if t is None else _hex(t) for t in ts) or "-"


def _pairs(ps) -> str:
    return ";".join(f"{n}:{_hex(t)}" for n, t in ps) or "-"


def line(i: int, w: Witness | str) -> str:
    """Op ``i``'s certificate line (`Core/TermBind.lean`'s `wit`): its witness, or why it has none."""
    if isinstance(w, str):
        return f"wit {i} why={token(w)}"
    fields = {"ve": ";".join(map(str, w.vt_extents)) or "-", "vl": _pairs(w.vt_leaves),
              "pe": ";".join(map(str, w.prog_extents)) or "-", "pl": _pairs(w.prog_leaves),
              "x": _tensors(w.xs), "w": "_" if w.w is None else _hex(w.w), "y": _hex(w.y), "dy": _hex(w.dy),
              "dx": _tensors(w.dxs), "dw": "_" if w.dw is None else _hex(w.dw)}
    return f"wit {i} " + " ".join(f"{k}={v}" for k, v in fields.items())


def _physical(labels) -> list:
    """The wire's physical labels: each packed label unpacked."""
    return [u for lab in labels for u in lab.packed or (lab,)]


def _laid(value, labels) -> torch.Tensor:
    """``value`` (an interpreter `_Value`) flat over ``labels`` in order, each holding its axes in place."""
    starts, k = {}, 0
    for lab, n in value.axes:
        starts[lab] = (k, n)
        k += n
    if set(starts) != set(labels) or k != value.tensor.dim():
        raise Unwitnessed(f"its value's axes {[lab.name for lab, _ in value.axes]} are not its labels")
    order = [a for lab in labels for a in range(starts[lab][0], starts[lab][0] + starts[lab][1])]
    return value.tensor.detach().permute(order).reshape(-1)


def _extents(interp, nodes, labels, physical: bool) -> tuple[int, ...]:
    """Each label's extent over the nodes holding it (a packed label: the product of its axes; ``physical``: per axis)."""
    seen = {}
    for t in nodes:
        v = interp.value(t)
        k = 0
        for lab, n in v.axes:
            sizes = v.tensor.shape[k:k + n]
            k += n
            parts = lab.packed or (lab,)
            if physical and len(parts) == n:
                for u, s in zip(parts, sizes):
                    seen.setdefault(u, set()).add(s)
            elif physical:
                raise Unwitnessed(f"label {lab.name} holds {n} axes")
            else:
                seen.setdefault(lab, set()).add(math.prod(sizes))
    if any(len(s) > 1 for s in seen.values()):
        raise Unwitnessed("a label broadcast from a singleton")
    if any(lab not in seen for lab in labels):
        raise Unwitnessed("a label no node holds")
    return tuple(next(iter(seen[lab])) for lab in labels)


def valued(op) -> tuple | None:
    """``op``'s valued term's wire and labels (`reads.valued`, the certificate's `vt`); none without a term or for one
    with storage labels, which the wire has no sort for."""
    defn = term_for(primitives.of(op), op)
    if defn is None or any(lab.sort == term.STORAGE for t in term.walk(defn.out) for lab in t.labels):
        return None
    return reads.valued(op, defn)


def _witness(op, xs, w, ctx, seed: int) -> Witness:
    defn = term_for(primitives.of(op), op)
    wire_labels = valued(op)[1]
    nodes = term.walk(defn.out)
    leaves = [x.detach().clone().requires_grad_() for x in xs]
    w = None if w is None else w.detach().clone().requires_grad_()
    torch.manual_seed(seed)
    y = primitives.of(op).run(op, leaves, w, ctx)
    dy = torch.randn(y.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    sources = leaves + ([] if w is None else [w])
    grads = torch.autograd.grad(y, sources, dy, allow_unused=True) if y.requires_grad else [None] * len(sources)
    grads = [torch.zeros_like(s) if g is None else g for s, g in zip(sources, grads)]
    torch.manual_seed(seed)     # the draws the kernel made, replayed
    interp = _Interpreter(op, [x.detach() for x in xs], None if w is None else w.detach(), ctx)
    for t in sorted(nodes, key=lambda t: not isinstance(t, (term.Input, term.Param))):     # their extents first
        interp.value(t)
    vt_extents = _extents(interp, nodes, wire_labels, True)
    vt_leaves = tuple((n, _laid(interp.value(t), _physical(t.labels))) for n, t in enumerate(nodes)
                      if isinstance(t, LEAVES))
    prog_nodes, _, prog_ids = scalar.program(op, defn)
    for t in prog_nodes:
        interp.value(t)
    prog_extents = _extents(interp, prog_nodes, list(prog_ids), False)
    prog_leaves = tuple((n, _laid(interp.value(t), t.labels)) for n, t in enumerate(prog_nodes)
                        if isinstance(t, LEAVES))
    inputs = {t.index for t in nodes if isinstance(t, term.Input)}
    return Witness(vt_extents, vt_leaves, prog_extents, prog_leaves,
                   tuple(x.detach().reshape(-1) if k in inputs else None for k, x in enumerate(xs)),
                   None if w is None else w.detach().reshape(-1), _laid(_root(interp, defn, y), _physical(
                       defn.out.labels)), _laid(_root(interp, defn, dy), _physical(defn.out.labels)),
                   tuple(g.reshape(-1) for g in grads[:len(xs)]), None if w is None else grads[-1].reshape(-1))


def _root(interp, defn, tensor):
    """``tensor`` (laid out as the kernel's output) with the term root's axes."""
    v = interp.value(defn.out)
    return type(v)(tensor, v.axes)


def _shapes(graph) -> tuple[list, list]:
    """Each regrouping (`Radix`) of a term, as the dims of its row-major index and of its outputs (their sizes' products
    are equal at every executable shape), and each dim-free label's extent expression (its own, or a broadcast's)."""
    groups, extents = [], []
    for op in graph.ops:
        defn = term_for(primitives.of(op), op)
        for t in () if defn is None else term.walk(defn.out):
            if isinstance(t, term.Move) and isinstance(t.ix, term.Radix):
                axes, outs = _physical(t.ix.axes), _physical(t.ix.outs)
                if all(lab.dim is not None for lab in (*axes, *outs)):
                    groups.append(([lab.dim.name for lab in axes], [lab.dim.name for lab in outs]))
            if isinstance(t, term.Move) and isinstance(t.ix, term.Bc):
                extents.append(t.ix.extent)
            extents += [lab.extent for lab in t.labels if lab.dim is None and isinstance(lab.extent, tuple)]
    return groups, extents


_ARITH = {"add": lambda a, b: a + b, "mul": lambda a, b: a * b, "floordiv": lambda a, b: a // b if b else None}


def _value(e, known: dict) -> int | None:
    """An extent expression's value at the dims' sizes ``known`` (None: not a closed integer expression)."""
    if isinstance(e, int) and not isinstance(e, bool):
        return e
    if isinstance(e, Dim):
        return known[e.name]
    if isinstance(e, term.Label):
        return known[e.dim.name] if e.dim is not None else _value(e.extent, known)
    if isinstance(e, tuple) and len(e) == 3 and e[0] in _ARITH:
        a, b = _value(e[1], known), _value(e[2], known)
        return None if a is None or b is None else _ARITH[e[0]](a, b)
    return None


def _grows(e) -> set[str]:
    """The dims an extent expression grows with (a quotient's numerator's)."""
    if isinstance(e, Dim):
        return {e.name}
    if isinstance(e, term.Label):
        return {e.dim.name} if e.dim is not None else _grows(e.extent)
    if isinstance(e, tuple) and len(e) == 3 and e[0] in _ARITH:
        return _grows(e[1]) | (set() if e[0] == "floordiv" else _grows(e[2]))
    return set()


def sizes(graph) -> dict[str, int]:
    """The witness extent of each dim (a fixed one too: an op's term and kernel are functions of the extents): SIZE for
    each dim no regrouping makes a product, doubled while a dim-free label's extent it grows is below 2, then each
    regrouped dim its parts' product."""
    groups, extents = _shapes(graph)
    derived = {side[0] for eq in groups for side in eq if len(side) == 1}
    atoms = {name: SIZE for name in graph.dims if name not in derived}
    for _ in range(64):
        known = dict(atoms)
        for _ in range(len(groups) + 1):
            for left, right in groups:
                for one, rest in ((left, right), (right, left)):
                    if len(one) == 1 and one[0] not in known and all(name in known for name in rest):
                        known[one[0]] = math.prod(known[name] for name in rest)
        known = {name: known.get(name, SIZE) for name in graph.dims}
        low = [e for e in extents if (v := _value(e, known)) is not None and v < 2]
        grow = {name for e in low for name in _grows(e)} & atoms.keys()
        if not grow:
            break
        atoms |= {name: 2 * atoms[name] for name in grow}
    if any(math.prod(known[n] for n in left) != math.prod(known[n] for n in right) for left, right in groups):
        raise Unwitnessed("no witness extents satisfy its graph's regroupings")
    return known


def _run(graph, buffers) -> tuple[list, object]:
    """The tape of one forward of ``graph`` at the witness extents, every parameter redrawn, and its model."""
    extents = sizes(graph)
    small = deepcopy(graph, {id(d): replace(d, base_size=extents[d.name]) for d in graph.dims.values()})
    seq = 2 * SIZE + 1      # positions: a window of SIZE fits twice with a tail
    small.counts.position_extents = {key: (seq, scale) for key, (_, scale) in small.counts.position_extents.items()}
    fixed = {name for op in small.ops for name in primitives.of(op).derived_extents(op, lambda d: extents[d.name])}
    model, inputs = executed(small, {n: k for n, k in extents.items() if n not in fixed}, depth=1, seq=seq,
                             buffers=buffers)
    gen = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for key in model.params.keys():
            p = model.params[key]
            p.copy_(torch.randn(p.shape, dtype=p.dtype, generator=gen))
        model.tape = []
        model(None, inputs=inputs)
    tape, model.tape = model.tape, None
    return tape, model


def witnesses(graph, buffers=None) -> dict[int, Witness | str]:
    """Each op with a valued term (by index): its witness, or why it has none. The graph runs as a copy with every dim
    at its witness extent (`sizes`, a fixed dim's too); the core evaluates the op's own term at those extents, so a term
    holding literals of the model's extents mismatches there."""
    try:
        tape, model = _run(graph, buffers)
    except (Unwitnessed, DerivationError, RuntimeError, ValueError) as e:
        return {i: f"its graph does not run at the witness extents: {e}" for i, op in enumerate(graph.ops)
                if valued(op) is not None}
    index = {id(op): i for i, op in enumerate(model.graph.ops)}
    out = {}
    for op, layer, xs, _ in tape:
        i = index[id(op)]
        if i in out or valued(graph.ops[i]) is None:
            continue
        w = None if op.param is None else model.used_parameter(op, layer)
        ctx = replace(model.ctx, buffer=lambda n, layer=layer: model.fixed_buffer(n, layer))
        try:
            out[i] = _witness(op, xs, w, ctx, SEED + i)
        except (Unwitnessed, NotImplementedError, RuntimeError, ValueError) as e:
            out[i] = str(e)
    return out


def lines(graph, buffers=None) -> list[str]:
    """The certificate's `wit` lines: one per op with a valued term."""
    return [line(i, w) for i, w in sorted(witnesses(graph, buffers).items())]


def bindings(text: str) -> dict[str, dict[int, str]]:
    """The core's verdict on each op's `vt` and `prog` against its witness (`term-bind`): ``ok`` or why not, by op."""
    out = {"vt": {}, "prog": {}}
    for row in core.ask("term-bind\n" + text).split("\n"):
        if row:
            key, i, verdict = row.split(" ", 2)
            out[key][int(i)] = verdict
    return out
