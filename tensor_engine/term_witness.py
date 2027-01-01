"""Each op's executed kernel at one seeded point (`wit` lines), against which the core checks its term and program
(`Core/TermBind.lean`). The graph runs once in float64 at small distinct extents (`sizes`), every parameter redrawn
from a seeded normal; per op the kernel is rerun on its executed inputs, required to reproduce the executed output,
and differentiated at a seeded cotangent. The interpreter only lays tensors out over the term's labels and supplies
its context leaves. Residual: the values are this torch run's (trace faithfulness)."""
from __future__ import annotations

import base64
import math
from copy import deepcopy
from dataclasses import dataclass, replace

import torch

from . import core, primitives
from .defn import reads, scalar, term
from .defn.run import UnboundLayout, _Interpreter
from .defn.memo import term_for
from .errors import DerivationError
from .graph import Dim
from .liveness import Unexecuted, executed
from .rulecheck_fields import token

SIZE = 2        # the batch's witness extent (`liveness.executed`'s): the least at which no label is a singleton
# a fixed dim up to `FIXED_SMALL` is witnessed at its own extent in the first run; one up to `FIXED_MAX` in a second
# run, at the largest such extent the first run's moved ops need (a head dim of 64), every other dim still small
FIXED_SMALL, FIXED_MAX = 16, 128
SEED = 0


@dataclass(frozen=True)
class Witness:
    """One op's witness, each tensor flat (row-major) over its node's labels in wire order."""
    vt_extents: tuple[int, ...]
    leaves: tuple               # (node, value) of each `vt` context leaf: a factor, buffer or table, a draw
    prog_extents: tuple[int, ...]
    prog_nodes: tuple           # per `prog` node, the `vt` node of the same term node (None: none)
    xs: tuple                   # each input (None: the term reads it nowhere)
    w: torch.Tensor | None
    y: torch.Tensor             # the output `GraphModel.execute` produced (a draw's op: the rerun's)
    dxs: tuple
    dw: torch.Tensor | None
    unused: tuple[bool, ...]    # per input, then the parameter: autograd found no path to it (its gradient zero)


class Unwitnessed(ValueError):
    """Why an op has no witness."""


def _floats(t: torch.Tensor) -> str:
    """A tensor's float64 entries, big-endian, in base64 (`-`: none)."""
    return base64.b64encode(t.detach().reshape(-1).numpy().astype(">f8").tobytes()).decode() if t.numel() else "-"


def _tensors(ts) -> str:
    return ";".join("_" if t is None else _floats(t) for t in ts) or "-"


def line(i: int, w: Witness | str | int) -> str:
    """Op ``i``'s certificate line (`Core/TermBind.lean`'s `wit`): its witness, the earlier op whose witness it shares,
    or why it has none."""
    if isinstance(w, str):
        return f"wit {i} why={token(w)}"
    if isinstance(w, int):
        return f"wit {i} as={w}"
    fields = {"ve": ";".join(map(str, w.vt_extents)) or "-",
              "vl": ";".join(f"{n}:{_floats(t)}" for n, t in w.leaves) or "-",
              "pe": ";".join(map(str, w.prog_extents)) or "-",
              "pm": ";".join("_" if n is None else str(n) for n in w.prog_nodes) or "-",
              "x": _tensors(w.xs), "w": "_" if w.w is None else _floats(w.w), "y": _floats(w.y),
              "dx": _tensors(w.dxs), "dw": "_" if w.dw is None else _floats(w.dw),
              "du": ";".join(str(int(u)) for u in w.unused) or "-"}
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
    """Each label's extent over the nodes holding it (a packed label: the product of its axes; ``physical``: per
    axis)."""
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


def _witness(op, xs, w, out, ctx, seed: int) -> Witness | str:
    """``op``'s witness at its executed inputs ``xs``, parameter ``w`` and output ``out``, or why it has none."""
    defn = term_for(primitives.of(op), op)
    nodes = term.walk(defn.out)
    leaves = [x.detach().clone().requires_grad_() for x in xs]
    w = None if w is None else w.detach().clone().requires_grad_()
    torch.manual_seed(seed)
    y = primitives.of(op).run(op, leaves, w, ctx)
    drawn = any(isinstance(t, term.Draw) for t in nodes)
    if not drawn and not torch.equal(y.detach(), out):
        return "its kernel rerun is not the output its execution produced"
    torch.manual_seed(seed)     # the draws the kernel made, replayed
    interp = _Interpreter(op, [x.detach() for x in xs], None if w is None else w.detach(), ctx)
    try:
        for t in sorted(nodes, key=lambda t: not isinstance(t, (term.Input, term.Param))):     # their extents first
            interp.value(t)
        prog_nodes, _, prog_ids = scalar.program(op, defn)
        for t in prog_nodes:
            interp.value(t)
    except (UnboundLayout, NotImplementedError) as e:
        return f"the interpreter cannot lay out its term: {e}"
    root = _physical(defn.out.labels)
    # the cotangent the core recomputes (`TermBind.cotangent`), over the root's labels, laid out as the kernel's output
    at = _laid(_root(interp, defn, torch.arange(y.numel(), dtype=torch.float64).reshape(y.shape)), root).long()
    dy = torch.empty(y.numel(), dtype=torch.float64)
    dy[at] = cotangent(y.numel())
    dy = dy.reshape(y.shape)
    sources = leaves + ([] if w is None else [w])
    grads = torch.autograd.grad(y, sources, dy, allow_unused=True) if y.requires_grad else [None] * len(sources)
    unused = tuple(g is None for g in grads)
    grads = [torch.zeros_like(s) if g is None else g for s, g in zip(sources, grads)]
    index = {id(t): n for n, t in enumerate(nodes)}
    context = tuple((n, _laid(interp.value(t), _physical(t.labels))) for n, t in enumerate(nodes)
                    if reads._value(t, lambda lab: 0) in ("f", "b") or isinstance(t, term.Draw))
    inputs = {t.index for t in nodes if isinstance(t, term.Input)}
    return Witness(_extents(interp, nodes, valued(op)[1], True), context,
                   _extents(interp, prog_nodes, list(prog_ids), False), tuple(index.get(id(t)) for t in prog_nodes),
                   tuple(x.detach().reshape(-1) if k in inputs else None for k, x in enumerate(xs)),
                   None if w is None else w.detach().reshape(-1),
                   _laid(_root(interp, defn, y.detach() if drawn else out), root),
                   tuple(g.reshape(-1) for g in grads[:len(xs)]), None if w is None else grads[-1].reshape(-1), unused)


def free_leaf(i: int) -> float:
    """The value op ``i``'s free factor runs at, (i + 3) / (i + 2): never 0 or 1 and distinct per op, so a term reading
    it at another power, or reading another op's, differs (`TermBind.freeLeaf` computes the same and checks the leaf
    against it; a divergence refuses, never binds)."""
    return (i + 3) / (i + 2)


def cotangent(n: int) -> torch.Tensor:
    """The witness cotangent over ``n`` root entries in label order: the high 16 bits r of k 2654435761 mod 2^32 as
    (2 r + 1) / 2^16 - 1, exact in float64, never 0 (`TermBind.cotangent` computes the same; a divergence between the
    two fails the comparison, refusing, never binding)."""
    k = torch.arange(n, dtype=torch.int64)
    return (2 * ((k * 2654435761) % 2 ** 32 // 2 ** 16) + 1).to(torch.float64) / 2 ** 16 - 1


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


def _grows(e, every: bool = False) -> set[str]:
    """The dims an extent expression grows with (a quotient's numerator's; ``every``: those it reads)."""
    if isinstance(e, Dim):
        return {e.name}
    if isinstance(e, term.Label):
        return {e.dim.name} if e.dim is not None else _grows(e.extent, every)
    if isinstance(e, tuple) and len(e) == 3 and e[0] in _ARITH:
        return _grows(e[1], every) | (set() if e[0] == "floordiv" and not every else _grows(e[2], every))
    return set()


def _prime(k: int) -> int:
    """The ``k``-th prime (from 0)."""
    found = []
    n = 2
    while len(found) <= k:
        if all(n % p for p in found):
            found.append(n)
        n += 1
    return found[k]


def sizes(graph, fixed_max: int = FIXED_SMALL) -> dict[str, int]:
    """The witness extent of each dim, distinct across dims, so a term reading one dim where its kernel reads another
    mismatches: a fixed dim its own extent where that is at most ``fixed_max`` (else a prime: the core binds its labels
    only where the term is natural in them); every other dim no regrouping makes a product a distinct prime (the most used first); a regrouped
    dim its parts' product; a quotient below 2 (a dim-free label's extent) has its numerator set to a multiple of its
    denominator, and two dims at one extent have one moved to its next multiple."""
    groups, extents = _shapes(graph)
    derived = {side[0] for eq in groups for side in eq if len(side) == 1}
    uses = {name: sum(name in left + right for left, right in groups) + sum(name in _grows(e, True) for e in extents)
            for name in graph.dims}
    free = sorted((n for n in graph.dims if n not in derived), key=lambda n: (-uses[n], n))
    kept = {n: graph.dims[n].extent for n in free if graph.dims[n].extent is not None
            and graph.dims[n].extent <= fixed_max}
    primes = (p for k in range(10 ** 3) if (p := _prime(k)) not in kept.values())
    atoms = kept | {n: next(primes) for n in free if n not in kept}
    for _ in range(64):
        known = dict(atoms)
        for _ in range(len(groups) + 1):
            for left, right in groups:
                for one, rest in ((left, right), (right, left)):
                    if len(one) == 1 and one[0] not in known and all(name in known for name in rest):
                        known[one[0]] = math.prod(known[name] for name in rest)
        known = {name: known.get(name, SIZE) for name in graph.dims}
        moved = _quotients(extents, known, atoms, kept) or _collision(known, atoms, kept)
        if not moved:
            break
        atoms |= moved
    if any(math.prod(known[n] for n in left) != math.prod(known[n] for n in right) for left, right in groups):
        raise Unwitnessed("no witness extents satisfy its graph's regroupings")
    if len(set(known.values())) != len(known):
        raise Unwitnessed("no distinct witness extents for its dims")
    return known


def _quotients(extents, known, atoms, kept) -> dict[str, int]:
    """The first dim-free extent below 2 with a free numerator dim: that dim at the least multiple (from 2) of the
    denominator's value distinct from every other dim's extent."""
    for e in extents:
        v = _value(e, known)
        grow = [n for n in _grows(e) if n in atoms and n not in kept]
        if v is None or v >= 2 or not grow:
            continue
        base = _value(e[2], known) if isinstance(e, tuple) and e[0] == "floordiv" else known[grow[0]]
        taken = {k for n, k in known.items() if n != grow[0]}
        return {grow[0]: next(base * m for m in range(2, 10 ** 3) if base * m not in taken)}
    return {}


def _collision(known, atoms, kept) -> dict[str, int]:
    """Two dims at one extent: the later free atom among them at its next multiple."""
    for name in sorted(atoms, reverse=True):
        if name not in kept and any(n != name and k == known[name] for n, k in known.items()):
            taken = {k for n, k in known.items() if n != name}
            return {name: next(atoms[name] * m for m in range(2, 10 ** 3) if atoms[name] * m not in taken)}
    return {}


def _run(graph, buffers, fixed_max: int) -> tuple[list, object]:
    """The tape of one forward of ``graph`` at the witness extents, every parameter redrawn, and its model."""
    extents = sizes(graph, fixed_max)
    small = deepcopy(graph, {id(d): replace(d, base_size=extents[d.name]) for d in graph.dims.values()})
    seq = next(n for n in range(3, 10 ** 3) if n not in extents.values())     # positions: an extent no dim holds
    small.counts.position_extents = {key: (seq, scale) for key, (_, scale) in small.counts.position_extents.items()}
    fixed = {name for op in small.ops for name in primitives.of(op).derived_extents(op, lambda d: extents[d.name])}
    model, inputs = executed(small, {n: k for n, k in extents.items() if n not in fixed}, depth=1, seq=seq,
                             buffers=buffers)
    for i, op in enumerate(small.ops):
        if op.output.name in model.factors and (unit := model.factor(op)):     # its value at the relative value 1
            model.factors[op.output.name] = free_leaf(i) / unit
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
    at its witness extent (`sizes`); a second run, at the largest fixed extent up to `FIXED_MAX` the first run moved
    for an op, witnesses those ops. A fixed dim above `FIXED_MAX` is witnessed moved."""
    wanted = {i for i, op in enumerate(graph.ops) if valued(op) is not None}
    out, moved = _tier(graph, buffers, FIXED_SMALL, wanted)
    need = [graph.dims[n].extent for dims in moved.values() for n in dims]
    if need:
        again, moved = _tier(graph, buffers, max(need), set(moved))
        out |= again
    return out | {i: f"its fixed dims {dims} are witnessed at other extents" for i, dims in moved.items()}


def _tier(graph, buffers, fixed_max: int, wanted: set[int]) -> tuple[dict[int, Witness | str], dict[int, list]]:
    """The ops ``wanted``'s witnesses (or reasons) from one run, fixed dims up to ``fixed_max`` at their own extents,
    and those it leaves with a fixed dim up to `FIXED_MAX` moved, with those dims (no data is sent)."""
    try:
        tape, model = _run(graph, buffers, fixed_max)
    # the extents break a contract the graph's sizes leave implicit; a rerun's fault (`_witness`) propagates
    except (Unwitnessed, Unexecuted, DerivationError, ValueError, RuntimeError) as e:
        return {i: f"its graph does not run at the witness extents: {e}" for i in wanted}, {}
    index = {id(op): i for i, op in enumerate(model.graph.ops)}
    out, moved, kernels = {}, {}, {}
    for op, layer, xs, executed_out in tape:
        i = index[id(op)]
        if i in out or i in moved or i not in wanted:
            continue
        # a fixed dim above `FIXED_MAX` stays moved: the core binds it where the term is natural in it
        # (`TermBind.extentFault`), else refuses; one up to `FIXED_MAX` waits for the second run
        dims = sorted({lab.dim.name for lab in valued(graph.ops[i])[1] if lab.dim is not None and
                       lab.dim.extent is not None and lab.dim.extent <= FIXED_MAX and
                       lab.dim.extent != model.graph.dims[lab.dim.name].base_size})
        if dims:
            moved[i] = dims
            continue
        key = _kernel(graph.ops[i])
        if key is not None and isinstance(out.get(kernels.get(key)), Witness):
            out[i] = kernels[key]
            continue
        w = None if op.param is None else model.used_parameter(op, layer)
        ctx = replace(model.ctx, buffer=lambda n, layer=layer: model.fixed_buffer(n, layer))
        try:
            out[i] = _witness(op, xs, w, executed_out, ctx, SEED + i)
        except Unwitnessed as e:
            out[i] = str(e)
        if key is not None:
            kernels.setdefault(key, i)
    return out, moved


def _kernel(op) -> tuple | None:
    """What makes two ops one kernel at one witness (`TermBind.sameKernel`; an op sharing an earlier op's witness): kind,
    attributes, term, program, input encodings and parameter shape; none for a free factor (its leaf is per op)."""
    if op.has_factor and op.factor is None:
        return None
    try:
        prog = scalar.program(op, term_for(primitives.of(op), op))[1]
    except ValueError:      # no program: the witness says why, per op
        return None
    return (op.kind, repr(sorted(op.attrs.items(), key=lambda kv: kv[0])), valued(op)[0], prog,
            tuple(x.encoding for x in op.inputs), None if op.param is None else op.param.shape)


def lines(graph, buffers=None) -> list[str]:
    """The certificate's `wit` lines: one per op with a valued term."""
    return [line(i, w) for i, w in sorted(witnesses(graph, buffers).items())]


def bindings(text: str) -> dict[str, dict[int, str]]:
    """The core's verdict on each op's `vt` and `prog` against its witness (`term-bind`), and on each normalised row's
    key visibility (`row`): ``ok`` or why not, by op; of the last solve of ``text`` (solves joined by
    ``\\nsolve\\n``), which reads the first's witnesses (`TermBind.sharing`)."""
    out = {"vt": {}, "prog": {}, "row": {}}
    for row in core.ask("term-bind\n" + text).split("\n"):
        if row:
            key, i, verdict = row.split(" ", 2)
            out[key][int(i)] = verdict
    return out
