"""One index-map reader for every traced op (prototype of the design in `REPORT.md`).

An op's index map is read from the op itself, never from its name: each operand axis is perturbed one slab at a time
and the output slabs that change give the relation between that axis and each output axis (`relation`). A relation is
one of a small language (`classify`): shared radix digits (identity, flatten, split, tile), an affine map (slice,
stride, flip, pad), a prefix, a window, a table, a copy, an operand's part of the axis, or none/whole. Axis labels (radix digits of root axes: the
declared input axes, parameter axes, fresh ones) are then carried along the relations (`Reader.node`), and every layout
fact (role, flattened parts, coverage, bijection, extent dependence) is a function of the labels.

The probe stands in for the symbolic map a shipped reader takes from the op's Core ATen decomposition; it is the
differential check of that map, not a proof."""
from __future__ import annotations

import math
import operator
from dataclasses import dataclass, field

import torch
from torch import fx
from torch.utils import _pytree as pytree

SAMPLES = 10            # slabs probed per axis (every one below it)


# ----- the relation language ------------------------------------------------------------------------------------------
def classify(rows: dict[int, torch.Tensor], n_in: int, n_out: int) -> tuple:
    """The relation between an operand axis and an output axis from ``rows``: slab i -> the output slabs it moves."""
    hit = {i: frozenset(torch.nonzero(row).flatten().tolist()) for i, row in rows.items()}
    if not any(hit.values()):
        return ("none",)
    if all(len(js) == n_out for js in hit.values()):
        return ("unit",) if n_in == n_out == 1 else ("copy",) if n_in == 1 else ("whole",)
    digits = _digits(hit, n_in, n_out)
    if digits:
        return ("digits", digits)
    if n_in > 1 and len(set(hit.values())) == 1:        # every slab moves the same part: the operand's place, no map
        return ("part", min(hit[next(iter(hit))]), max(hit[next(iter(hit))]) + 1)
    single = all(len(js) <= 1 for js in hit.values())
    pairs = sorted((i, next(iter(js))) for i, js in hit.items() if js)
    if single:
        affine = _affine(pairs, hit, n_out)
        if affine:
            return affine
        if len({j for _, j in pairs}) == len(pairs) == len(hit):
            return ("permutation",)
        return ("table",)
    if all(js == frozenset(range(i, n_out)) for i, js in hit.items()) and n_in == n_out:
        return ("prefix",)
    if all(js == frozenset(range(0, i + 1)) for i, js in hit.items()) and n_in == n_out:
        return ("suffix",)
    spans = [(i, min(js), max(js)) for i, js in sorted(hit.items()) if js]
    if all(hit[i] == frozenset(range(lo, hi + 1)) for i, lo, hi in spans) and all(
            a[1] <= b[1] and a[2] <= b[2] for a, b in zip(spans, spans[1:])):
        return ("window", max(hi - lo + 1 for _, lo, hi in spans))
    return ("other",)


def _digits(hit: dict[int, frozenset], n_in: int, n_out: int) -> tuple:
    """Radix digits the two axes share: (size, input stride, output stride) with slab i moving exactly the output
    slabs whose shared digits equal its own; () when the relation is not of that form."""
    def matches(digits) -> bool:
        return all(js == frozenset(j for j in range(n_out) if all((j // q) % s == (i // p) % s for s, p, q in digits))
                   for i, js in hit.items())

    found = []
    for size in sorted((s for s in range(2, min(n_in, n_out) + 1) if n_in % s == 0 and n_out % s == 0), reverse=True):
        for p in (p for p in range(1, n_in // size + 1) if (n_in // size) % p == 0):
            for q in (q for q in range(1, n_out // size + 1) if (n_out // size) % q == 0):
                if all((j // q) % size == (i // p) % size for i, js in hit.items() for j in js):
                    if matches([(size, p, q)]):
                        return ((size, p, q),)
                    if not any(p % p0 == 0 and q * p0 == p * q0 and p * size <= p0 * s for s, p0, q0 in found):
                        found.append((size, p, q))
    return tuple(found) if found and matches(found) else ()


def _affine(pairs: list, hit: dict[int, frozenset], n_out: int) -> tuple | None:
    """("affine", lo, step): output j reads input lo + step * j, every probed slab agreeing."""
    if not pairs:
        return None
    if len(pairs) == 1:
        (i, j), step = pairs[0], 1
    else:
        (i, j), (i2, j2) = pairs[0], pairs[1]
        if j2 == j or (i2 - i) % (j2 - j):
            return None
        step = (i2 - i) // (j2 - j)
    lo = i - step * j
    if all(js == frozenset(j for j in range(n_out) if lo + step * j == i) for i, js in hit.items()):
        return ("affine", lo, step)
    return None


# ----- labels ---------------------------------------------------------------------------------------------------------
# A label is a tuple of digits (major first), each (root, size). A root is ("in", input, axis), ("new", node, leaf, axis,
# k), or a derived one ("via", kind, label) / ("part", label, size, stride) / ("extent", roots) that keeps its sources.
def roots(label) -> frozenset:
    """The declared and fresh root axes a label is built from."""
    out = set()
    for root, _ in label:
        if root[0] in ("in", "new", "extent"):
            out.add(root)
        else:
            out |= roots(root[2] if root[0] == "via" else root[1])
    return frozenset(out)


def sources(label) -> frozenset:
    """`roots` with an extent-sized axis read as the axes its extent came from."""
    return frozenset(r for root in roots(label) for r in (root[1] if root[0] == "extent" else [root]))


def sub_label(label, size: int, stride: int):
    """The digits of ``label`` of total ``size`` above ``stride``; a part root where they do not align."""
    below, taken = 1, []
    for digit in reversed(label):
        if below == stride and math.prod(s for _, s in taken) < size:
            taken.insert(0, digit)
        elif below < stride:
            below *= digit[1]
    if below == stride and math.prod(s for _, s in taken) == size:
        return tuple(taken)
    return ((("part", label, size, stride), size),)


@dataclass
class Extent:
    """A traced integer and the root axes its value was read from."""
    value: int
    roots: frozenset = frozenset()

    def _with(self, other, op):
        other_value, other_roots = (other.value, other.roots) if isinstance(other, Extent) else (other, frozenset())
        return Extent(op(self.value, other_value), self.roots | other_roots)

    __add__ = __radd__ = lambda self, other: self._with(other, operator.add)
    __mul__ = __rmul__ = lambda self, other: self._with(other, operator.mul)
    __sub__ = lambda self, other: self._with(other, operator.sub)
    __rsub__ = lambda self, other: self._with(other, lambda a, b: b - a)
    __floordiv__ = lambda self, other: self._with(other, operator.floordiv)
    __rfloordiv__ = lambda self, other: self._with(other, lambda a, b: b // a)
    __truediv__ = lambda self, other: self._with(other, operator.truediv)
    __rtruediv__ = lambda self, other: self._with(other, lambda a, b: b / a)
    __mod__ = lambda self, other: self._with(other, operator.mod)
    __pow__ = lambda self, other: self._with(other, operator.pow)
    __neg__ = lambda self: Extent(-self.value, self.roots)
    __index__ = __int__ = lambda self: int(self.value)
    __float__ = lambda self: float(self.value)
    __eq__ = lambda self, other: self.value == (other.value if isinstance(other, Extent) else other)
    __lt__ = lambda self, other: self.value < (other.value if isinstance(other, Extent) else other)
    __gt__ = lambda self, other: self.value > (other.value if isinstance(other, Extent) else other)
    __le__ = lambda self, other: self.value <= (other.value if isinstance(other, Extent) else other)
    __ge__ = lambda self, other: self.value >= (other.value if isinstance(other, Extent) else other)
    __hash__ = lambda self: hash(self.value)


# ----- probing --------------------------------------------------------------------------------------------------------
def _is_tensor(x) -> bool:
    return isinstance(x, torch.Tensor)


def _perturbed(x: torch.Tensor, axis: int, i: int) -> torch.Tensor | None:
    """``x`` with slab ``i`` of ``axis`` changed in every entry (None: its dtype's values leave no other one)."""
    out = x.clone()
    slab = out.select(axis, i)
    if x.dtype == torch.bool:
        slab.copy_(~slab)
    elif x.dtype.is_floating_point or x.dtype.is_complex:
        slab.copy_(slab + (1.0 + slab.abs()) * (0.5 + torch.rand_like(slab, dtype=torch.float32).to(slab.dtype)))
    else:
        lo, hi = int(x.min()), int(x.max())
        if hi == lo:
            return None
        slab.copy_(torch.where(slab == hi, lo, hi))
    return out


def _changed(a, b) -> torch.Tensor:
    if a.dtype.is_floating_point or a.dtype.is_complex:
        return (a != b) & ~(a.isnan() & b.isnan())
    return a != b


def _sampled(n: int) -> list[int]:
    if n <= SAMPLES:
        return list(range(n))
    return sorted({0, 1, 2, n // 2 - 1, n // 2, n // 2 + 1, n - 3, n - 2, n - 1})


@dataclass
class Call:
    """A traced node as a function of its tensor operands."""
    run: callable                   # operand tensors -> output (any structure)
    operands: list                  # (source, tensor): source is (fx node name, leaf index) or ("state", path)

    def outputs(self, tensors) -> list:
        torch.manual_seed(0)
        return [leaf for leaf in pytree.tree_leaves(self.run(tensors)) if _is_tensor(leaf)]


def call_of(node: fx.Node, record: dict, module) -> Call | None:
    """`Call` of a call node over the recorded operand values (None for the other kinds)."""
    if node.op not in ("call_function", "call_method", "call_module"):
        return None
    operands, slots = [], []            # per node argument in order: (operand index or None per leaf, leaves, spec)

    def slot(arg):
        leaves, leaf_spec = pytree.tree_flatten(record[arg.name])
        index = []
        for k, leaf in enumerate(leaves):
            index.append(len(operands) if _is_tensor(leaf) else None)
            if _is_tensor(leaf):
                operands.append(((arg.name, k), leaf))
        slots.append((index, leaves, leaf_spec))
        return arg

    fx.node.map_arg((node.args, node.kwargs), slot)     # fx's own walk: it reaches nodes inside slices too
    state = {}
    if node.op == "call_module":
        state = {**dict(module.named_parameters()), **dict(module.named_buffers())}
        first_state = len(operands)
        operands += [(("state", name), value.detach()) for name, value in state.items()]

    def run(tensors):
        pending = iter(slots)

        def value(arg):
            index, leaves, leaf_spec = next(pending)
            return pytree.tree_unflatten([leaf if k is None else tensors[k] for k, leaf in zip(index, leaves)],
                                         leaf_spec)

        args, kwargs = fx.node.map_arg((node.args, node.kwargs), value)
        with torch.no_grad():
            if node.op == "call_function":
                return node.target(*args, **kwargs)
            if node.op == "call_method":
                return getattr(args[0], node.target)(*args[1:], **kwargs)
            held = {name: tensors[first_state + k].clone() for k, name in enumerate(state)}
            return torch.func.functional_call(module, held, args, kwargs)

    return Call(run, operands)


def generic(call: Call) -> list:
    """The operands with every float entry redrawn: an index map holds at every value, and a recorded zero (position
    0, a zero-initialised weight) would hide a read."""
    torch.manual_seed(2)
    return [1.0 + torch.rand_like(tensor) if tensor.dtype.is_floating_point else tensor for _, tensor in call.operands]


def relations(call: Call) -> list:
    """Per output leaf, {(operand, axis, output axis): relation}."""
    tensors = generic(call)
    base = call.outputs(tensors)
    found = [{} for _ in base]
    for k, x in enumerate(tensors):
        for axis, n in enumerate(x.shape):
            rows = [{} for _ in base]
            for i in _sampled(n):
                moved = _perturbed(x, axis, i)
                try:
                    outs = None if moved is None else call.outputs([*tensors[:k], moved, *tensors[k + 1:]])
                except Exception:           # a perturbed operand the op rejects (an index out of range): not probed
                    outs = None
                if outs is None or [o.shape for o in outs] != [b.shape for b in base]:
                    rows = None
                    break
                for leaf, (out, ref) in enumerate(zip(outs, base)):
                    rows[leaf][i] = _changed(out, ref)
            for leaf, ref in enumerate(base):
                for b, m in enumerate(ref.shape):
                    if rows is None:
                        found[leaf][k, axis, b] = ("unprobed",)
                        continue
                    others = [d for d in range(ref.dim()) if d != b]
                    found[leaf][k, axis, b] = classify(
                        {i: (c.sum(dim=others) > 0 if others else c) for i, c in rows[leaf].items()}, n, m)
    return found


def equivariant(call: Call, axes: list[tuple[int, int]], leaf: int, b: int) -> bool:
    """Whether permuting the operand ``axes`` together permutes output axis ``b`` of ``leaf`` the same way."""
    tensors = generic(call)
    n = tensors[axes[0][0]].shape[axes[0][1]]
    torch.manual_seed(1)
    order = torch.randperm(n)
    if torch.equal(order, torch.arange(n)):
        order = order.flip(0)
    moved = list(tensors)
    for k, axis in axes:
        moved[k] = moved[k].index_select(axis, order)
    try:
        out, ref = call.outputs(moved)[leaf], call.outputs(tensors)[leaf]
    except Exception:
        return False
    if out.shape != ref.shape or torch.equal(out, ref):
        return False
    expected = ref.index_select(b, order)
    if ref.dtype.is_floating_point:
        return torch.allclose(out, expected, rtol=1e-4, atol=1e-6, equal_nan=True)
    return torch.equal(out, expected)


# ----- the reader -----------------------------------------------------------------------------------------------------
CARRY = ("affine", "permutation", "prefix", "suffix", "window", "table")      # relations that keep an axis's sources


@dataclass
class Reader:
    """Axis labels of every node of one traced build, from the index maps alone."""
    gm: fx.GraphModule
    record: dict
    modules: dict
    labels: dict = field(default_factory=dict)       # node -> per leaf: a tensor's axis labels, an `Extent`, or None
    maps: dict = field(default_factory=dict)         # node -> per tensor leaf {(operand, axis, out axis): relation}
    notes: dict = field(default_factory=dict)        # node -> what was not read exactly
    same: dict = field(default_factory=dict)         # root -> the root an op lined it up with

    def run(self) -> "Reader":
        for node in self.gm.graph.nodes:
            if node.name in self.record:
                self.labels[node.name] = self.node(node)
        return self

    def fresh(self, node, leaf: int, tensor) -> list:
        return [((("new", node.name, leaf, axis, 0), n),) for axis, n in enumerate(tensor.shape)]

    def root_labels(self, node, value) -> list:
        """A source node's labels: an input's declared axes (``("in", name, axis)``), a stored tensor's own."""
        kind = "in" if node.op == "placeholder" else "new"
        return [[(((kind, node.name, axis), n) if kind == "in" else (("new", node.name, k, axis, 0), n),)
                 for axis, n in enumerate(leaf.shape)] if _is_tensor(leaf)
                else Extent(leaf) if isinstance(leaf, int) and not isinstance(leaf, bool) else None
                for k, leaf in enumerate(pytree.tree_leaves(value))]

    def node(self, node) -> list:
        value = self.record[node.name]
        leaves = pytree.tree_leaves(value)
        call = call_of(node, self.record, self.modules.get(node.target) if node.op == "call_module" else None)
        if call is None:
            return self.root_labels(node, value)
        if not any(_is_tensor(leaf) for leaf in leaves):
            return self.integers(node, leaves)
        try:
            found = relations(call)
        except Exception as error:      # the op does not replay on its recorded operands
            self.notes[node.name] = f"not replayed: {type(error).__name__}"
            found = None
        tensor_leaves = [k for k, leaf in enumerate(leaves) if _is_tensor(leaf)]
        if found is None or len(found) != len(tensor_leaves):
            self.notes.setdefault(node.name, "outputs differ from the record")
            return [self.fresh(node, k, leaf)[:] if _is_tensor(leaf) else None for k, leaf in enumerate(leaves)]
        self.maps[node.name] = found
        out = [None] * len(leaves)
        for position, k in enumerate(tensor_leaves):
            out[k] = self.carried(node, call, position, k, leaves[k], found[position])
        for k, leaf in enumerate(leaves):
            if isinstance(leaf, int) and not isinstance(leaf, bool):
                out[k] = Extent(leaf)
        return out

    def operand_label(self, call: Call, k: int, axis: int):
        source, tensor = call.operands[k]
        if source[0] == "state":
            return ((("new", f"state:{source[1]}", 0, axis, 0), tensor.shape[axis]),)
        return self.labels[source[0]][source[1]][axis]

    def carried(self, node, call: Call, position: int, leaf: int, tensor, found: dict) -> list:
        """The output axes' labels: digits shared with operand axes placed by their strides, an axis read through an
        order-keeping map derived from its source, a jointly permuted axis kept, anything else fresh."""
        out = []
        for b, n in enumerate(tensor.shape):
            pieces, derived, mixed, exact = [], [], [], []
            for (k, axis, target), relation in found.items():
                if target != b:
                    continue
                label = self.operand_label(call, k, axis)
                if relation[0] == "digits":
                    pieces += [(q, size, sub_label(label, size, p)) for size, p, q in relation[1]]
                elif relation[0] in CARRY:
                    full = relation[:3] == ("affine", 0, 1) and tensor.shape[b] == call.operands[k][1].shape[axis]
                    derived.append(label if full else ((("via", relation[0], label), n),))
                    if relation[0] in ("affine", "permutation", "table"):
                        exact.append(derived[-1])
                elif relation[0] == "whole" and call.operands[k][1].shape[axis] == n:
                    mixed.append((k, axis))
            if pieces:
                label = self.assembled(node, leaf, b, n, pieces)
                declared = [d for d in exact if any(r[0] == "in" for r in sources(d))]
                # an index operand lines up with the axis it reads another operand's through: that one's sources
                out.append(label if not declared or any(r[0] == "in" for r in sources(label)) else declared[0])
            elif derived:
                out.append(self.preferred(derived))
            else:
                used = {(k, axis) for (k, axis, target), relation in found.items()
                        if target != b and relation[0] in ("digits", *CARRY)}
                free = [pair for pair in mixed if pair not in used]
                kept = [pair for pair in free if n > 1 and equivariant(call, [pair], position, b)]
                if not kept and len(free) > 1 and n > 1 and equivariant(call, free, position, b):
                    kept = free
                if kept:
                    out.append(self.preferred([self.operand_label(call, k, axis) for k, axis in kept]))
                else:
                    out.append(self.extent_label(node, leaf, b, n))
        return out

    def preferred(self, labels: list):
        """One label of several operands' for the same output axis: a declared input's before a fresh one. Whole axes
        an op lines up entry for entry are one axis from then on (`same`)."""
        chosen = min(labels, key=lambda label: (not any(r[0] == "in" for r in roots(label)), len(label)))
        for label in labels:
            while len(label) == 1 and label[0][0][0] == "via":      # a slice of a stored axis: that axis lined up
                label = label[0][0][2]
            if len(label) == len(chosen) == 1 and label[0][0][0] in ("new", "extent") \
                    and chosen[0][0][0] in ("new", "in", "extent") and self.found(label[0][0]) != self.found(chosen[0][0]):
                self.same[self.found(label[0][0])] = self.found(chosen[0][0])
        return chosen

    def found(self, root):
        """The axis a root was lined up with (itself when with none)."""
        while root in self.same and self.same[root] != root:
            root = self.same[root]
        return root

    def assembled(self, node, leaf: int, b: int, n: int, pieces: list):
        """An axis's label from its digit pieces (output stride, size, label), major first; a gap is a fresh digit."""
        placed = {}
        for q, size, label in pieces:
            placed[q, size] = self.preferred([label, placed[q, size]]) if (q, size) in placed else label
        label, above = [], n
        for (q, size), piece in sorted(placed.items(), reverse=True):
            if q * size > above:
                continue                    # overlaps a digit already placed (two operands split the axis differently)
            if q * size < above:
                label.append((("new", node.name, leaf, b, above), above // (q * size)))
            label += piece
            above = q
        if above > 1:
            label.append((("new", node.name, leaf, b, above), above))
        return tuple(label)

    def extent_label(self, node, leaf: int, b: int, n: int):
        """A fresh axis's label: sized by a traced integer at its place in a shape argument (or the one integer a
        one-axis output is built from), that integer's sources. Equal values elsewhere prove nothing."""
        def held(arg):
            if isinstance(arg, fx.Node):
                found = self.labels.get(arg.name) or [None]
                return found[0] if len(found) == 1 else found
            return arg
        arguments = [held(arg) for arg in (*node.args, *node.kwargs.values())]
        shapes = [list(arg) for arg in arguments if isinstance(arg, (list, tuple))]
        shapes.append([held(item) if not isinstance(item, list) else None for item in arguments[1:]])
        shapes = [[held(item) for item in shape] for shape in shapes]
        total = len(self.record[node.name].shape) if _is_tensor(self.record[node.name]) else None
        sized = [shape[b] for shape in shapes if len(shape) == total and isinstance(shape[b], Extent)]
        if total == 1:
            sized += [arg for arg in arguments if isinstance(arg, Extent)]
        sources = frozenset().union(*(extent.roots for extent in sized if extent.value == n)) if sized else frozenset()
        if sources:
            return ((("extent", sources), n),)
        return ((("new", node.name, leaf, b, 0), n),)

    def integers(self, node, leaves: list) -> list:
        """A node of integers: an operand's shape read as its axes' extents, arithmetic run on `Extent`s."""
        tensors = [(arg, k, leaf) for arg in node.all_input_nodes for k, leaf in enumerate(pytree.tree_leaves(self.record[arg.name]))
                   if _is_tensor(leaf)]
        ints = [leaf for leaf in leaves if isinstance(leaf, int) and not isinstance(leaf, bool)]
        if len(tensors) == 1 and ints:
            arg, k, tensor = tensors[0]
            labels = self.labels[arg.name][k]
            if tuple(ints) == tuple(tensor.shape) and len(leaves) == tensor.dim():
                return [Extent(n, sources(label)) for n, label in zip(ints, labels)]
            dims = [d for d in pytree.tree_leaves((node.args[1:], node.kwargs)) if isinstance(d, int)]
            if len(ints) == 1 and len(dims) == 1 and tensor.shape[dims[0]] == ints[0]:
                return [Extent(ints[0], sources(labels[dims[0]]))]
        if tensors:
            return [Extent(leaf) if isinstance(leaf, int) and not isinstance(leaf, bool) else None for leaf in leaves]
        def held(arg):
            value_leaves, value_spec = pytree.tree_flatten(self.record[arg.name])
            return pytree.tree_unflatten([h if isinstance(h, Extent) else v
                                          for h, v in zip(self.labels[arg.name], value_leaves)], value_spec)

        args, kwargs = fx.node.map_arg((node.args, node.kwargs), held)
        try:
            target = node.target if node.op == "call_function" else getattr(type(args[0]), node.target)
            result = pytree.tree_leaves(target(*args, **kwargs))
        except Exception:
            result = []
        if len(result) != len(leaves):
            return [Extent(leaf) if isinstance(leaf, int) and not isinstance(leaf, bool) else None for leaf in leaves]
        return [r if isinstance(r, Extent) else Extent(leaf) if isinstance(leaf, int) and not isinstance(leaf, bool)
                else None for r, leaf in zip(result, leaves)]


# ----- facts ----------------------------------------------------------------------------------------------------------
def part_roles(label, role_of, found=lambda root: root) -> tuple:
    """The roles of a label's digits, adjacent equal ones merged; ``found`` resolves lined-up axes (`Reader.found`)."""
    out = []
    for root, _ in label:
        sources = {found(root)} if root[0] == "extent" else roots(((root, 1),))
        kinds = {role_of(r) for source in sources for r in ([found(source)] if found(source)[0] != "extent"
                                                           else found(source)[1])}
        role = "batch" if "batch" in kinds else "pos" if "pos" in kinds else "feat"
        if not out or out[-1] != role:
            out.append(role)
    return tuple(out)
