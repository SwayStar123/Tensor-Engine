"""Restrict a reader's adjoint to paired feature partitions."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from numbers import Real
from typing import NamedTuple

from .. import core
from ..assumptions import (INPUT_PROPORTIONAL_UPDATE, REPRESENTATIVE_SELECTION,
                           ZERO_PRODUCTS, Decided, Decision, Stated)
from ..exponents import Mono, mono_max, representation
from ..graph import Dim
from . import diff, layout, pointwise, reads, scalar, term
from .evidence import sequence
from .memo import (CountMemo, Frame, IdentityKey, TupleIndex, data_pass, dependent, fact, per_pass, reading, revision, scope, snapshot,
                   table_key, term_for, watch)
from .run import spread_axes


MOMENTS = Stated(
    "contraction block moments",
    "The reader's adjoint sum law (including alignment and noncancellation) holds separately on each nonzero "
    "peer block: after dividing out that block's RMS, the gain has the whole sum's order. This does not follow "
    "from matching cuts: a block with a different positional covariance can cancel or sum coherently. The "
    "reader's whole forward and change moment bounds need not be attained by heterogeneous blocks. "
    "Scalar transports use the same fixed nonzero gain at both endpoints and on the adjoint. As with exact "
    "zero products, the range screen uses normalized inputs and parameter draws. Support results require "
    "all intermediate values and cotangents to be finite and divisors "
    "nonzero in the executed dtype; they do not prove numerical range for arbitrary data or parameters.")


DOMAIN = Stated(
    "contraction block domain undetermined",
    "A retained kernel condition, divisor, reduction domain or finite range on a connected path is not certified. "
    "The exponents require defined, "
    "finite executions; no exact disjoint-support, gradient-cut or stillness inference is made here.")


UNRESOLVED = Stated(
    "concat block gradients undetermined",
    "A reader combines feature joins without a verified common partition, slice adjoint and forward "
    "support and motion laws for every use. "
    "Whole-gradient estimates here require representative slices; they need not even bound individual "
    "blocks and do not establish undamped onset. Where both partitions have many distinct partners, "
    "exact disjoint support and first motion may also be undetermined.")


def _join(op):
    from ..primitives import of
    return _feature_join(term_for(of(op), op))


def _feature_join(d):
    if d is not None:
        out = d.out
        if isinstance(out, term.Move) and isinstance(out.ix, term.Cat) and out.ix.out.sort == term.FEATURE:
            return out
    return None


def _axis(join, out, leaf):
    """Bind the physical Cat label through its logical slot to this particular occurrence in the reader."""
    axis = reads.feature_labels(join.output, out.labels).index(out.ix.out)
    return reads.feature_labels(join.output, leaf.labels)[axis]


def _shapes(join):
    """Use actual input-axis symbols, not equal position powers, in the layout calculus."""
    from ..primitives import of
    from .memo import table
    known = table(_shapes)
    index = known.setdefault(TupleIndex, TupleIndex())
    invalid = known.setdefault("invalid", set())
    conflicts = known.setdefault("conflicts", set())
    nested = known.setdefault("nested", {})
    pending = list(join.inputs)
    while pending:
        t = pending.pop()
        if t in known:
            continue
        shape = t.physical_layout
        op = t.producer
        if op:
            missing = [x for x in op.inputs if x not in known]
            if missing:
                pending.extend([t, *missing])
                continue
            d = term_for(of(op), op)
            # Never substitute a producer's declared Cat width for the sum of
            # its executed cuts. Unknown inner totals taint downstream frames.
            if (any(x in invalid for x in op.inputs) or
                    d is not None and not _partitions(op, d, nested, known)):
                invalid.add(t)
                known[t] = None
                continue
            if d is not None:
                inputs = [known[x] for x in op.inputs]
                inferred = layout.output_layout(op, d, inputs) if None not in inputs else None
                if inferred is not None and _images(op, d, index, known, inferred):
                    # Use the entire current producer image, not just its positions.
                    # Zero means no extent evidence on a previously symbolic row.
                    if shape is not None:
                        old = sequence(0 if isinstance(k, Mono) else 1 + index.key(k) for k in shape)
                        live = sequence(1 + index.key(k) for k in inferred)
                        if core.ask(f"blocks.frame {old} {live}") != "true":
                            conflicts.add(t)
                            invalid.add(t)
                            known[t] = None
                            continue
                    shape = inferred
                else:
                    # An unproved image is not the previous build's recorded layout.
                    invalid.add(t)
                    known[t] = None
                    continue
        # Canonicalize before the next layout rule compares operands. Equal
        # but independently built extent DAGs must not be compared as trees.
        known[t] = None if shape is None else index.canonical(tuple(
            ("input", t.name, i) if isinstance(k, Mono) else k for i, k in enumerate(shape)))
    return known


def _partitions(op, d, nested, known):
    """Check all executed Cats, not only an outermost movement. A leading
    Cat needs its own layout derivation; only a root has one here."""
    if term.view_source(d.out) is not None or pointwise.scalar_ports(d.out) is not None:
        return True
    for node in term.walk(d.out, auxiliary=True):
        if node is d.out and known is None:  # root joins have a separate port/total check
            continue
        if isinstance(node, term.Move) and isinstance(node.ix, term.Cat):
            if node.ix.out.sort == term.FEATURE:
                if not _assembled(op, node, nested, known):
                    return False
            elif node is not d.out:
                return False
    return True


def _total(out):
    axes = out.ix.axes or (out.ix.out,) * len(out.args)
    cuts = sequence(label.dim.extent if label.dim and label.dim.extent else 0 for label in axes)
    width = out.ix.out.dim
    return core.ask(f"blocks.total {width.extent if width and width.extent else 0} {cuts}") == "true"


def _leaf_axes(shape, labels):
    """Match the executor's spread; a run is not one physical extent."""
    result = {}
    if shape is not None and labels:
        offset = 0
        for label, n in spread_axes(len(shape), labels):
            result[label] = shape[offset] if n == 1 else None
            offset += n
    return result


def _view_ids(out, index):
    """Intern linear movement paths by predecessor and instruction.
    No sibling may have supplied a hidden binding on such a path."""
    from dataclasses import fields
    from .memo import table
    ids, codes = table(_view_ids).setdefault(index, ({}, {}))
    path = []
    node = out
    while node not in ids:
        if isinstance(node, term.Input):
            ids[node] = codes.setdefault((term.Input, node.labels, node.index), len(codes))
            break
        if not isinstance(node, term.Move) or len(node.args) != 1 or isinstance(node.ix, term.Cat):
            ids[node] = None
            break
        path.append(node)
        node, = node.args
    parent = ids[node]
    for node in reversed(path):
        if parent is not None:
            ix = node.ix
            operands = tuple(index.key(getattr(ix, f.name)) for f in fields(ix))
            parent = codes.setdefault((parent, node.labels, type(ix), operands), len(codes))
        ids[node] = parent
    return ids


class _Prefix(NamedTuple):
    frame: dict
    uses: IdentityKey | None
    history: Frame


_REFUSED = object()


@fact
def _image_key(out, index):
    """Intern the movement DAG, including operand occurrences. Factories
    can allocate fresh nodes around a shared bound count expression."""
    from dataclasses import fields
    nodes = term.walk(out, auxiliary=True)
    order = {n: i for i, n in enumerate(nodes)}
    code = []
    for node in nodes:
        if isinstance(node, term.Input):
            code.append((term.Input, node.labels, node.index))
        elif isinstance(node, term.Move):
            ix = node.ix
            slots = tuple(order[a] for a in node.args)
            code.append((term.Move, node.labels, slots, type(ix),
                         tuple(index.key(getattr(ix, f.name)) for f in fields(ix))))
        else:
            code.append(IdentityKey(node))
    return tuple(code)


def _registered(index, dims, registry):
    """Check a count program's dimension references once per registry,
    independently of each consumer's own physical frame."""
    from .memo import table
    cache = table(_registered)
    key = index, IdentityKey(dims)
    if key not in cache:
        declared = sequence(1 + index.key(d) for d in dims)
        actual = sequence(1 + index.key(registry.get(d.name)) for d in dims)
        cache[key] = core.ask(f"blocks.frame {declared} {actual}") == "true"
    return cache[key]


def _images(op, definition, index, shapes=None, inferred=None, unplaced=None, runtime=None):
    """Share a compiled image only at the same physical binding.
    The index belongs to one placement pass and one dimension registry."""
    from .memo import table
    if pointwise.scalar_ports(definition.out) is not None:
        return True  # no movement, fresh labels or tables
    frames = tuple(index.key((x.physical_layout or x.placement) if shapes is None else shapes[x]) for x in op.inputs)
    result = op.output.physical_layout if inferred is None else inferred
    out = definition.out
    views = _view_ids(out, index)
    # Only output bindings that override the label's own extent can
    # change the obligations on a shared prefix when a suffix renames it.
    overrides = tuple((lab, index.key(n)) for lab, n in _leaf_axes(result, out.labels).items()
                      if lab.sort != term.FEATURE and index.key(n) != index.key(lab.extent))
    binding = (index, frames, overrides, shapes is None,
               op.param.shape if op.param is not None else None, runtime is not None)
    code = views[out] if views[out] is not None else _image_key(out, index)
    key = binding, code
    cache = table(_compile_images)
    if key not in cache:
        dims, uses = [], set()
        env = None if runtime is None else (runtime[0], uses, runtime[2])
        checkpoints = table(_Prefix).setdefault(binding, {}) if views[out] is not None else None
        ok = _compile_images(op, definition, index, shapes, inferred, dims, env, views, checkpoints)
        bound = runtime is None or not dims or _registered(index, dims, runtime[2])
        cache[key] = ok, bound, IdentityKey(tuple(uses)) if uses else None
    ok, bound, uses = cache[key]
    if unplaced is not None and not bound:
        unplaced.add(op.output)
    if runtime is not None and uses is not None:
        runtime[1].add(uses)
    return ok


class _BoundCounts:
    """Verified normal forms of shared bound expressions. A changed
    physical binding invalidates only expressions depending on that label."""

    def __init__(self):
        self.frame = {}
        self.checked = CountMemo(term.Label)


def _compile_images(op, definition, index, shapes, inferred, dimensions, runtime, views, checkpoints):
    """Project physical occurrence references and count expressions, not
    their lengths. A Mod without an extent references its actual operand,
    whereas a count reads the interpreter's last binding for the label."""
    prefix = None
    if checkpoints is None:
        nodes = term.walk(definition.out, auxiliary=True)
    else:
        nodes = []
        cursor = definition.out
        while (prefix := checkpoints.get(views[cursor])) is None:
            nodes.append(cursor)
            if isinstance(cursor, term.Input):
                break
            cursor, = cursor.args
        nodes.reverse()
        if prefix is _REFUSED:
            for node in nodes:
                checkpoints[views[node]] = _REFUSED
            return False
        if not nodes:
            if runtime is not None and prefix.uses is not None:
                runtime[1].add(prefix.uses)
            return True
    moved = any(isinstance(n, term.Move) for n in nodes)
    if not moved and not any(isinstance(n, (term.Const, term.Draw)) and n.labels for n in nodes):
        return True
    from .memo import table
    from ..physical_layout import fixed_extent
    shared = table(_BoundCounts).setdefault(index, _BoundCounts())
    tags, local = {}, object()
    program, frames, latest, static = ["?"], {}, {}, {}
    certified = table(_images)
    abstract, atoms, dynamic = {}, {}, CountMemo(term.Label)
    required, result = False, None

    def emit(instruction):
        program.append(instruction)
        return len(program) - 1

    def intern(tag):
        if tag not in atoms:
            atoms[tag] = emit(tag)
            tags[atoms[tag]] = tag
        return atoms[tag]

    def reuse(token):
        # lengths_sound: n or n times the same placement pass's atom.
        if token == "?":
            return 0
        n, _, symbol = token.partition(":")
        if not symbol:
            return intern(f"n {n}")
        base = intern(f"a {symbol}")
        return base if n == "1" else emit(f"* {intern('n ' + n)} {base}")

    def atom(value):
        if dimensions is not None and isinstance(value, Dim):
            dimensions.append(value)
        if isinstance(value, Dim) and value.extent is not None:
            value = value.extent
        if isinstance(value, int) and value >= 0:
            tag = f"n {int(value)}"
        elif isinstance(value, (Dim, tuple)) or value == "batch":
            tag = f"a {index.key(value)}"
        else:
            return 0
        return intern(tag)

    def optional(n):
        return "0" if n is None else f"1 {n}"

    def window(source, bounds):
        if not all(n is None or type(n) is int for n in bounds):
            return 0
        return emit(f"s {source} " + " ".join(map(optional, bounds)))

    # A prefix is not an environment identity. Reuse an expression
    # across prefixes until one of its actual label bindings changes.
    queried, dirty = {}, shared.checked.resume(prefix.history if prefix is not None else None)

    def binding(label):
        if label in latest:
            return latest[label]
        if prefix is not None and (saved := prefix.history.get(label)) is not None:
            latest[label] = reuse(saved)
            return latest[label]

    def bound_token(slot):
        return tags.get(slot, (local, slot)) if slot is not None else None

    def remember(frame):
        # The next operand may restore a binding overwritten by an
        # intervening coordinatewise result before any count reads it.
        for label, slot in frame.items():
            if latest.get(label) != slot:
                dirty.add(label)
                latest[label] = slot

    def count(root, *, bound=False, operand=False):
        slots = dynamic if bound else static
        if bound and dirty:
            for label in dirty:
                current = binding(label)
                if queried.get(label) != current:
                    dynamic.rebind(label)
                    queried[label] = current
                value = bound_token(current)
                if value != shared.frame.get(label):
                    # A reused subexpression is a leaf in this local
                    # program. Invalidate its consumers on a binding change.
                    evicted = shared.checked.rebind(label)
                    dynamic.evict(evicted)
                    if value is None:
                        shared.frame.pop(label, None)
                    else:
                        shared.frame[label] = value
            dirty.clear()
        if operand and isinstance(root, tuple):
            # An input length can be arbitrary. Use the same variable for
            # that subexpression in every target, rather than re-encoding
            # its complete ancestry at each movement in a slice chain.
            if isinstance(fixed_extent(root), tuple):
                identity = index.key(root)
                if identity not in abstract:
                    abstract[identity] = atom(root)
        pending = [root]
        while pending:
            x = pending.pop()
            if id(x) in slots:
                continue
            identity = (index, index.key(x)) if isinstance(x, tuple) else None
            dependency = None
            if bound and id(x) in shared.checked:
                _, token, dependency = shared.checked[id(x)]
                slot = reuse(token)
                if runtime is not None and dependency is not None:
                    runtime[1].add(dependency)
            elif not bound and identity in certified:
                slot = reuse(certified[identity])
            elif not bound and identity is not None and identity[1] in abstract:
                slot = abstract[identity[1]]
            elif isinstance(x, term.Label):
                if bound:
                    shared.checked.register(x)
                    shared.frame[x] = bound_token(binding(x))
                if bound and x in latest:
                    slot = latest[x]
                elif x.extent == "infer":
                    slot = atom(x.dim)
                else:
                    if id(x.extent) not in slots:
                        pending.extend([x, x.extent])
                        continue
                    _, slot, dependency = slots[id(x.extent)]
            elif isinstance(x, tuple) and x[0] == "input" and bound and shapes is None:
                # A runtime count is an index into a graph input's shape.
                # A missing input has no slots. Reuse the verified signed
                # gather law and replay its rank evidence before execution.
                if runtime is None or len(x) != 3 or type(x[2]) is not int:
                    slot = 0
                else:
                    layouts, used, _ = runtime
                    shape = layouts.get(x[1], ())
                    dependency = x[1], len(shape)
                    used.add(dependency)
                    emit(f"g {atom(len(shape))} 1 {x[2]}")
                    try:
                        declared = shape[x[2]]
                    except IndexError:
                        declared = None  # the submitted gather cannot pass
                    slot = atom(declared if isinstance(declared, (int, Dim)) else x)
            elif bound and not isinstance(x, (tuple, Dim, int)):
                # "batch" in a physical frame is a size variable. As a
                # count instruction it needs Context.batch (prediction
                # only); execution must read the actual axis instead.
                slot = 0
            elif not isinstance(x, tuple) or x[0] == "input":
                slot = atom(x)
            else:
                kind, *args = x
                subs = args[:1] if kind == "slice" else args
                missing = [v for v in subs if id(v) not in slots]
                if missing:
                    pending.extend([x, *missing])
                    continue
                operands = [slots[id(v)][1] for v in subs]
                # Preserve raw runtime-axis obligations as a shared DAG too.
                deps = tuple(d for v in subs if (d := slots[id(v)][2]) is not None)
                if deps:
                    dependency = deps[0] if len(deps) == 1 else IdentityKey(deps)
                if kind == "slice":
                    slot = window(operands[0], args[1:])
                elif kind in ("add", "mul") and operands:
                    slot = operands[0]
                    symbol = "+" if kind == "add" else "*"
                    for arg in operands[1:]:
                        slot = emit(f"{symbol} {slot} {arg}")
                elif kind == "floordiv" and len(operands) == 2:
                    slot = emit(f"/ {operands[0]} {operands[1]}")
                else:
                    slot = 0
            slots[id(x)] = x, slot, dependency
        return slots[id(root)][1]

    def changes(ix, source):
        if isinstance(ix, term.Bc):
            yield ix.axis, emit(f"b {count(ix.extent, bound=True)}")
        elif isinstance(ix, term.Mod):
            i = source.get(ix.axis, 0)
            yield ix.out, emit(f"m {i}" if ix.extent is None else f"M {i} {count(ix.extent, bound=True)}")
        elif isinstance(ix, term.Gat) and ix.out is not None:
            if isinstance(ix.ids, slice):
                yield ix.out, window(source.get(ix.axis, 0), (ix.ids.start, ix.ids.stop, ix.ids.step))
            elif isinstance(ix.ids, tuple):
                yield ix.out, emit(f"g {source.get(ix.axis, 0)} {sequence(ix.ids)}")
            else:
                yield ix.out, 0
        elif isinstance(ix, term.Radix):
            for out, size in zip(ix.outs, ix.extents or ix.outs, strict=True):
                yield out, emit(f"r {count(size, bound=True)}")
        elif isinstance(ix, term.Aff):
            yield ix.window, 0
            if ix.tap is not None:
                yield ix.tap, 0

    def volume(frame, labels):
        slot = count(1)
        for label in labels:
            slot = emit(f"* {slot} {frame.get(label, 0)}")
        return slot

    def domain(ix, source, writes):
        # Additional obligations of defined execution. Unknown products
        # and shifts disable support even if the output frame is known.
        if isinstance(ix, term.Drop):
            emit(f"= {source.get(ix.axis, 0)} {count(1)}")
        elif isinstance(ix, term.Radix) and (ix.axes or ix.outs):
            emit(f"= {volume(source, ix.axes)} {volume(writes, ix.outs)}")
        elif isinstance(ix, term.Mod):
            emit(f"p {source.get(ix.axis, 0)}")
            shift = count(ix.shift, bound=True)
            emit(f"= {shift} {shift}")
        else:
            return False
        return True

    def combine(frame, arg, skip=None):
        nonlocal required
        # Merge the *current* physical operands, including contracted
        # labels. The raw leaves need not have the same sizes after a Move.
        for label, slot in frames[arg].items():
            if label == skip:
                continue
            if label in frame:
                slot = emit(f"c {frame[label]} {slot}")
                required = True
            frame[label] = slot

    # Resume only at the identical input and output binding. Keep older
    # frames linked for counts that refer to a subsequently dropped label.
    dependencies, ends, uses = {}, {}, None
    if prefix is not None:
        frames[cursor] = {lab: reuse(token) for lab, token in prefix.frame.items()}
        remember(frames[cursor])
        uses = prefix.uses
    # run.interpret binds all inputs and parameters before the other instructions.
    for node in sorted(nodes, key=lambda n: not isinstance(n, (term.Input, term.Param))):
        source, writes = {}, {}
        if isinstance(node, term.Input):
            x = op.inputs[node.index]
            widths = _leaf_axes((x.physical_layout or x.placement) if shapes is None else shapes[x], node.labels)
            # Give an unmeasured axis of this input its own symbol. Its
            # growth power is not an identity shared with any other port.
            for lab, size in widths.items():
                if isinstance(size, Mono):
                    source[lab] = atom((local, node.index, lab))
        elif isinstance(node, term.Param) and op.param is not None:
            widths = _leaf_axes(op.param.shape, node.labels)
        else:
            widths = {}
        if shapes is None and isinstance(node, (term.Draw, term.Const, term.Pred)) and node.labels:
            # Like run._box, a scalar or a draw needs a length for every
            # fresh label. A non-scalar table can supply its own frame.
            shape = ()
            if isinstance(node, term.Const) and not isinstance(node.value, Real):
                if callable(node.value):
                    return False
                shape, _ = _table(IdentityKey(node.value))
            if shape and not all(lab in latest for lab in node.labels):
                widths = _leaf_axes(shape, node.labels)
            else:
                for lab in node.labels:
                    if lab in latest:
                        source[lab] = latest[lab]
                    else:
                        source[lab] = count(lab, bound=True)
                        emit(f"= {source[lab]} {source[lab]}")
                        required = True
                # expand aligns the last table dimension with the last
                # bound slot, not necessarily a surviving output slot.
                if len(shape) > len(node.labels):
                    return False
                for n, lab in zip(reversed(shape), reversed(node.labels)):
                    emit(f"f {source[lab]} {n}")
                    required = True
        if isinstance(node, term.Move):
            # _move rebinds the first physical operand before every map,
            # even a Cat whose output drops the original part label.
            remember(frames[node.args[0]])
            if isinstance(node.ix, term.Cat):
                # Cat's actual joined length is also a downstream modulus.
                axes = node.ix.axes or (node.ix.out,) * len(node.args)
                parts = [frames[arg].get(axis, 0) for arg, axis in zip(node.args, axes, strict=True)]
                total = parts[0]
                for part in parts[1:]:
                    total = emit(f"+ {total} {part}")
                source = {node.ix.out: total}
                if shapes is None and node is not definition.out:
                    for arg, axis in zip(node.args, axes, strict=True):
                        combine(source, arg, axis)
            else:
                source = frames[node.args[0]]
                if isinstance(node.ix, term.Gat) and isinstance(node.ix.ids, int):
                    emit(f"g {source.get(node.ix.axis, 0)} 1 {int(node.ix.ids)}")
                    required = True
                writes = dict(changes(node.ix, source))
                if shapes is None:
                    required |= domain(node.ix, source, writes)
        # Symbolic placement is conditional on a defined execution. Only
        # the domain pass can bind table shapes and runtime counts. Without
        # movement all shared widths are checked directly by _compatible.
        elif shapes is None and moved and isinstance(node, (term.Ein, term.Co, term.Red, term.Stop)):
            for arg in term.children(node, auxiliary=True):
                combine(source, arg)
        frame = {}
        for label in node.labels:
            if label in writes:
                if label.sort == term.FEATURE:
                    target = count(label.dim)
                else:
                    if result is None:
                        shape = inferred if inferred is not None else op.output.physical_layout
                        result = _leaf_axes(shape, definition.out.labels)
                    target = count(result.get(label, label.extent))
                required = True
                emit(f"= {writes[label]} {target}")
                # This very instruction requires equality in all builds.
                # Downstream counts may therefore reuse the checked target
                # as the representative, even after a fresh occurrence.
                frame[label] = target
            else:
                frame[label] = source[label] if label in source else count(widths.get(label), operand=True)
        remember(frame)
        frames[node] = frame
        if checkpoints is not None:
            ends[node] = len(program)
        if checkpoints is not None and runtime is not None:
            if runtime[1]:
                if uses is not None:
                    runtime[1].add(uses)
                uses = IdentityKey(tuple(runtime[1]))
                runtime[1].clear()
            dependencies[node] = uses
    if uses is not None:
        runtime[1].add(uses)
    if not required:
        return True
    verdict, *lengths = core.ask(f"blocks.images {sequence(program)}").split()
    if runtime is not None and dimensions and not _registered(index, dimensions, runtime[2]):
        return False  # never share results from a mismatched registry
    if checkpoints is not None:
        for node in nodes:
            # Only completed instructions belong to the certified prefix.
            if ends[node] > len(lengths):
                checkpoints[views[node]] = _REFUSED
                continue
            frame = {lab: lengths[slot] for lab, slot in frames[node].items()}
            history = Frame(prefix.history if prefix is not None else None)
            for lab, token in frame.items():
                history[lab] = token
            prefix = checkpoints[views[node]] = _Prefix(frame, dependencies.get(node), history)
    if verdict != "true":
        return False
    if prefix is not None:
        shared.checked.checkpoint = prefix.history, dirty
    for x, slot, _ in static.values():
        if isinstance(x, tuple) and lengths[slot] != "?":
            certified[index, index.key(x)] = lengths[slot]
    for key, (x, slot, dependency) in dynamic.items():
        if isinstance(x, tuple) and lengths[slot] != "?":
            shared.checked[key] = x, lengths[slot], dependency
    return True


def _assembled(join, out, sizes, shapes):
    from .memo import table
    if out.ix.out.dim is None:
        return False
    # The reader may already have verified this occurrence on these
    # same recomputed operands. Only its total remains to be checked.
    if (join.output, out) not in table(_assembled) and _wire(join, out, sizes, shapes) is None:
        return False
    return _total(out)


def _wire(join, out, sizes, shapes=None, *, resolve=None):
    if not all(isinstance(a, term.Input) for a in out.args):
        return None
    local = {}
    if resolve is None:
        logical = _shapes(join) if shapes is None else shapes
        shapes = [logical[x] for x in join.inputs]
    index = sizes.setdefault(TupleIndex, TupleIndex())

    def width(d):
        if resolve is not None and isinstance(d, Dim):
            d = resolve(d)
        return index.key(d.extent if isinstance(d, Dim) and d.extent is not None else d)

    def placement(a, part):
        extent = shapes[a.index]
        if extent is None or None in extent or any(n != 1 for _, n in spread_axes(len(extent), a.labels)):
            return None
        # A physical permutation may have put a position in a logical feature slot.
        bindings = {l: width(n) for l, n in zip(a.labels, extent, strict=True)}
        # A flattened reduction needs the stride on either side of the cut,
        # not just its width. Send the declared feature radices independently.
        frame = sorted((local.setdefault(l, len(local)), size, width(l.dim) if l.sort == term.FEATURE else size)
                       for l, size in bindings.items())
        actual = sequence(f"{i} {n}" for i, n, _ in frame)
        declared = sequence(f"{i} {n}" for i, _, n in frame)
        return f"{local.setdefault(part, len(local))} {actual}", declared

    axes = out.ix.axes or (out.ix.out,) * len(out.args)
    if any(part.dim is None for part in axes):
        return None
    slots = sequence(a.index for a in out.args)
    cuts = tuple(width(part.dim) for part in axes)
    bindings = [placement(a, part) for a, part in zip(out.args, axes, strict=True)]
    if not bindings or None in bindings:
        return None
    actual, declared = map(sequence, zip(*bindings))
    if core.ask(f"blocks.join {slots} {sequence(cuts)} {actual} {declared}") != "true":
        return None
    # Intern a checked vector once; a reader never reserializes the partition.
    return sizes.setdefault(("cuts", cuts), len(sizes))


def _slots(tensor, labels, rank):
    """Keep the label boundaries as well as the physical axes. In particular an
    inferred run occupying no axes is not interchangeable with an absent run."""
    indices = {l: i for i, l in enumerate(reads.feature_labels(tensor, labels), 1)}
    return sequence(f"{indices.get(l, 0)} {n}" for l, n in spread_axes(rank, labels))


@lru_cache(maxsize=4096)
def _reply(axis, a, peer_axis, b, message):
    return core.ask(f"blocks {axis} {a} {peer_axis} {b} {message}")


@fact
def _adjoints(definition):
    return diff.adjoint(definition)


def _pair(reader, d, i, joins, *, bindings=None):
    j = 1 - i
    leaves = [n for n in term.walk(d.out) if isinstance(n, term.Input)]
    ports = {n.index: n for n in leaves}
    if len(leaves) != 2 or i not in ports or j not in ports:
        return None
    try:
        adj = _adjoints(d).get(i)
        if adj is None:
            return None
        nodes, wire, labels = scalar.program(reader, term.Defn(adj))
        # A Differential sums back to its like operand's shape, not necessarily the einsum result shape.
        shapes = sequence(0 if not isinstance(n, diff.Differential) else
                          n.like.index + 1 if isinstance(n.like, term.Input) else len(reader.inputs) + 1
                          for n in nodes)
        sizes, cache = bindings if bindings is not None else ({}, {})
        axes, sides = [], []
        for k, (join, out) in enumerate(joins):
            axis = _axis(join, out, ports[k])
            if axis not in labels:
                return None
            # A shared term can be applied to different physical input frames.
            key = join.output, out
            if key not in cache:
                try:
                    cache[key] = _wire(join, out, sizes)
                except (NotImplementedError, ValueError, ArithmeticError, core.CoreError):
                    cache[key] = None  # unsupported placement: do not retry for each reader
            axes.append(labels[axis])
            if cache[key] is None:
                return None
            from .memo import table
            table(_assembled)[key] = True
            rank = len(out.labels)
            source = _slots(join.output, out.labels, rank)
            target = _slots(reader.inputs[k], ports[k].labels, rank)
            sides.append(f"{cache[key]} {source} {target}")
        return _reply(axes[i], sides[i], axes[j], sides[j], f"{i} {j} {shapes} {wire}")
    except (NotImplementedError, ValueError, ArithmeticError, core.CoreError):
        return None  # no labelled adjoint or no binding through this placement


def _exclusive(graph, transports):
    """Supply all uses (losses and input occurrences), not just candidate consumers."""
    rows = {op.output: [] for op in reversed(graph.ops)}
    ids = {x: i for i, x in enumerate(rows)}
    ports = []
    for x in graph.loss_inputs:
        if x in rows:
            rows[x].append("s")
    for op in graph.ops:
        for i, x in enumerate(op.inputs):
            if x not in rows:
                continue
            if op in transports:
                rows[x].append(f"t {ids[op.output]}")
            else:
                rows[x].append(f"r {len(ports)}")
                ports.append((op, i))
    wire = sequence(sequence(row) for row in rows.values())
    reply = core.ask(f"blocks.flow {wire}").split()
    return {t: ports[int(k)] for t, k in zip(rows, reply, strict=True) if k != "_"}


_PRECISIONS = ("exact", "float16", "bfloat16", "float32")


class _Gains:
    """One DAG per operand and scalar binding, with a root per use."""

    def __init__(self, expressions, gain):
        self.ops = tuple(expressions)
        self.roots = tuple(expressions.values())
        self.gain = gain
        self.levels = {}

    def program(self, precision="exact", *, carrier=False):
        return scalar.programs(self.ops[0], self.roots, precision, carrier=carrier)

    @staticmethod
    def encoded(nodes, wire):
        return wire + " " + sequence(int(isinstance(n, term.Fac)) for n in nodes)

    def verify(self, previous):
        nodes, wire, roots = self.program()
        self.wire = self.encoded(nodes, wire) + " " + scalar._number(self.gain)
        self.indices = dict(zip(self.ops, roots, strict=True))
        bits = core.ask(f"blocks.gain {self.wire} {sequence(roots)}")
        valid = {op for op, bit in zip(self.ops, bits, strict=True) if bit == "1"}
        if valid:
            for fmt in _PRECISIONS[1:]:
                floors = self.floors(scalar._dtype(fmt), previous)
                valid.intersection_update(op for op, k in floors.items() if k != "?")
        return valid

    def floors(self, dtype, previous):
        """Compose reference magnitudes across transports in one precision."""
        import math
        import torch
        with torch._C._DisableFuncTorch():
            limit = 1 - math.frexp(torch.finfo(dtype).tiny)[1]
            nodes, wire, roots = self.program(str(dtype).removeprefix("torch."))
            value = float(torch.tensor(float(self.gain), dtype=dtype))
            x, = self.ops[0].inputs
            k = previous.get((x, dtype), "0")
            if not math.isfinite(value) or k == "?":
                return dict.fromkeys(self.ops, "?")
            result = core.ask(f"blocks.gainFloor {limit} {k} {scalar._number(value)} "
                              f"{self.encoded(nodes, wire)} {sequence(roots)}")
            levels = dict(zip(self.ops, result.split(), strict=True))
            for op, level in levels.items():
                previous[op.output, dtype] = level
            return levels

    def level(self, op, fmt, inputs, gains, frames):
        """Siblings have the same source, hence the same guarded component."""
        if fmt not in self.levels:
            nodes, wire, roots = self.program(fmt, carrier=True)
            evidence = sequence(_range_evidence(op, nodes, frames))
            result = core.ask(f"blocks.range {sequence(inputs)} {evidence} {wire} {sequence(roots)}")
            self.levels[fmt] = (dict(zip(self.ops, result.split(), strict=True))
                                if core.ask(f"blocks.real {gains} {wire}") == "true" else {})
        return self.levels[fmt].get(op, "?")


def _gain_banks(paths, factor):
    groups = defaultdict(dict)
    for op, d in paths:
        if d is not None and op.param is None and _coordinate_program(d.out):
            gain = factor(op)
            groups[op.inputs, d.out.labels, gain][op] = d.out
    return [_Gains(group, gain) for (_, _, gain), group in groups.items()]


def _coordinate_program(out):
    """Only pointwise expressions can supply a scalar transport.
    Memoize eligibility before serializing any shared movement paths;
    actual gain and lineage decisions still require the core."""
    from .memo import table
    known, pending = table(_coordinate_program), [out]
    while pending:
        node = pending.pop()
        if node in known:
            continue
        if isinstance(node, term.Co):
            missing = [arg for arg in node.args if arg not in known]
            if missing:
                pending.extend([node, *missing])
                continue
            known[node] = all(known[arg] for arg in node.args)
        else:
            known[node] = not node.operands
    return known[out]


def _lineage(graph, roots, transports, candidates):
    """Verify proposed origins against the actual ordered input slots.
    Shared forward uses need not have an exclusive backward path."""
    inputs = [t for t in graph.tensors.values() if t.producer is None]
    ids = {x: i for i, x in enumerate([*inputs, *(op.output for op in graph.ops)])}
    rows = ["0 _"] * len(inputs)
    banks = {}
    for op in graph.ops:
        kind = "j" if op in roots else "_"
        if op in transports:
            bank = transports[op]
            kind = f"t {banks.setdefault(bank, len(banks))} {bank.indices[op]}"
        rows.append(f"{sequence(ids[x] for x in op.inputs)} {kind}")
    readers, claims = [], []
    for reader, _, parts in candidates:
        if len(reader.inputs) == len(parts) == 2:
            readers.append(reader)
            for i, (src, _) in enumerate(parts):
                claims.append(f"{ids[reader.output]} {i} {ids[src.output]}")
    if not readers:
        return set()
    try:
        programs = sequence(bank.wire for bank in banks)
        reply = core.ask(f"blocks.lineage {programs} {sequence(rows)} {sequence(claims)}")
    except core.CoreError:
        return set()
    return {reader for i, reader in enumerate(readers) if reply[2*i:2*i+2] == "11"}


def _dependencies(graph):
    """Op endpoints and shared parameters, by their graph identities."""
    return [(op.output, source) for op in graph.ops
            for source in (op.inputs if op.param is None else (*op.inputs, op.param.name))]


@dependent
def _vertices(graph, length, reverse):
    """Parameter names are separate vertices from tensor objects. A shared
    parameter contributes one edge per use, including repeated uses."""
    vertices = [*graph.params, *(t for t in graph.tensors.values() if t.producer is None)]
    edges = []
    for op in graph.ops:
        vertices.append(op.output)
        edges.extend((op.output, x) for x in op.inputs)
        if op.param is not None:
            edges.append((op.output, op.param.name))
    if reverse:
        vertices.reverse()
    ids = {x: i for i, x in enumerate(vertices)}
    rows = {x: [] for x in vertices}
    for target, source in edges:
        if reverse:
            target, source = source, target
        rows[target].append(ids[source])
    return tuple((x, sequence(links)) for x, links in rows.items())


def _reachable(graph, seeds, *, reverse=False, strict=False, gates=None):
    """A gated reachability proof in dataflow order or its transpose.
    A non-topological graph supplies no negative reachability fact."""
    if not seeds:
        return frozenset()
    if not core.available():
        return None
    rows = _vertices(graph, len(graph.ops), reverse)
    wire = sequence(f"{int(x in seeds)} {int(gates is None or x in gates)} {links}" for x, links in rows)
    verdict = core.ask(f"blocks.reach {wire}")
    if verdict == "?":
        return None
    return frozenset(x for (x, _), bits in zip(rows, verdict.split(), strict=True) if bits[int(strict)] == "1")


def downstream_parameters(graph, seeds):
    """Tensors with a parameter-bearing consumer on a nonempty downstream path."""
    if not core.available():
        return None
    return _reachable(graph, seeds, reverse=True, strict=True)


def _connected(pairs, seeds):
    """Propose a closed set; only the checked proposal can enable a mask."""
    edges = defaultdict(list)
    for left, right in pairs:
        edges[left].append(right)
        edges[right].append(left)
    todo, seen = list(seeds), set()
    while todo:
        node = todo.pop()
        if node not in seen:
            seen.add(node)
            todo.extend(edges[node])
    return seen


@per_pass
def _table(handle):
    """One bounded sequence of requests per recorded table, regardless of fanout."""
    import torch
    x = torch.as_tensor(handle.value, dtype=torch.float64)
    values = x.reshape(-1)
    for start in range(0, values.numel(), 256):  # Protocol.countLimit
        wire = sequence(map(scalar._number, values[start:start + 256].tolist()))
        if core.ask(f"blocks.tableValues {wire}") != "true":
            return tuple(x.shape), False
    return tuple(x.shape), True


def _tables(op, nodes, result):
    """Check the actual table broadcast before trusting an inferred physical layout."""
    ports = {node.labels: op.inputs[node.index] for node in nodes if isinstance(node, term.Input)}
    for node in nodes:
        if isinstance(node, term.Const) and callable(node.value):
            # Neither a callable's magnitude nor its result shape is
            # inferred by invoking it. A scalar has no broadcast slots.
            yield not node.labels and node.table is None, False
            continue
        if isinstance(node, term.Const) and (node.table is not None or not isinstance(node.value, Real)):
            value = node.value
        elif isinstance(node, term.Buf) and (node.table is not None or node.recorded is not None):
            # A recorded buffer is the source of a runtime selection, not its executed shape.
            yield False, False
            continue
        elif isinstance(node, term.Buf):
            yield True, False
            continue
        else:
            continue
        if value is None or callable(value):
            yield False, False
            continue
        shape, bounded = _table(IdentityKey(value))
        if not shape:
            yield True, bounded
            continue
        source = ports.get(node.labels)
        if source is not None:
            frame = source.physical_layout or source.placement
        else:
            # A table can itself supply a contracted axis (e.g. a bank of reduction weights).
            # Only the surviving labels can expand the result's physical frame.
            frame = tuple(lab.dim if lab.dim is not None else lab.extent if lab in result else n
                          for lab, n in zip(node.labels, shape, strict=True))
        if frame is None:
            yield False, bounded
            continue
        widths = sequence((d.extent or 0) if isinstance(d, Dim) else d if isinstance(d, int) else 0
                          for d in reversed(frame))
        yield core.ask(f"blocks.tableShape {sequence(reversed(shape))} {widths}") == "true", bounded


def _carriers(op, d):
    """A unary index path reads just one physical leaf. Its movements
    are checked separately by _images and _view_level."""
    ports = pointwise.scalar_ports(d.out)
    if ports is not None:
        return ports
    leaf = term.view_source(d.out) if len(op.inputs) == 1 else None
    return (leaf,) if leaf is not None else term.walk(d.out, auxiliary=True)


def _compatible(op, nodes, actual=None):
    """Submit every shared physical label, including axes kept by an
    Einstein product. Zero is reserved for unknown lengths. Run arities
    are exact and never singleton-broadcast, so use codes above two."""
    from ..physical_layout import fixed_extent
    rows, operands = defaultdict(list), {}
    bound = {lab for n in nodes if isinstance(n, (term.Input, term.Param)) for lab in n.labels}
    for node in nodes:
        fresh = any(lab not in bound for lab in node.labels)
        bound.update(node.labels)
        if isinstance(node, term.Move) and isinstance(node.ix, term.Cat):
            # The interpreter can expand rows before Cat, but a direct
            # slice certificate requires exact non-joined sizes: a copy
            # would contribute a sum in its pullback (codes above two).
            axes = node.ix.axes or (node.ix.out,) * len(node.args)
            for arg, axis in zip(node.args, axes, strict=True):
                for (lab, i), size in operands.get(arg, {}).items():
                    if lab != axis:
                        rows[node, lab, i].append(size + 2 if size else 0)
            continue
        if isinstance(node, term.Input):
            x = op.inputs[node.index]
            shape = x.physical_layout or x.placement if actual is None else actual[0][node.index].shape
        elif isinstance(node, term.Param) and op.param is not None:
            shape = op.param.shape if actual is None else actual[1].shape
        elif fresh and isinstance(node, term.Const) and not callable(node.value) and not isinstance(node.value, Real):
            # run._eval spreads a nonscalar table with any fresh label
            # on its own axes. Otherwise _box supplies the checked frame.
            import torch
            shape = torch.as_tensor(node.value).shape
            if not shape:
                continue
        else:
            continue
        if shape is None:
            continue
        operands[node] = {}
        offset = 0
        for label, n in spread_axes(len(shape), node.labels):
            rows[label, None].append(n + 3)
            for i, size in enumerate(shape[offset:offset+n]):
                if isinstance(size, Dim):
                    size = size.extent
                elif isinstance(size, tuple):
                    size = fixed_extent(size)
                code = int(size) + 1 if isinstance(size, int) else 0
                rows[label, i].append(code)
                operands[node][label, i] = code
            offset += n
    shared = [sequence(row) for row in rows.values() if len(row) > 1]
    return not shared or core.ask(f"blocks.broadcast {sequence(shared)}") == "true"


def _range_evidence(op, nodes, frames=None):
    """Physical leaf extents and actual Bernoulli keep probabilities.
    Neither an intermediate label nor a scaling exponent is a length."""
    from .mask import Inverted
    for node in nodes:
        keep, shape = 0, None
        if isinstance(node, term.Draw) and type(node.law) is Inverted and node.law.factor is None:
            keep = 1 - node.law.rate
        elif isinstance(node, term.Input):
            t = op.inputs[node.index]
            shape = t.physical_layout if frames is None else frames[t]
        elif isinstance(node, term.Param) and op.param is not None:
            shape = op.param.shape
        elif isinstance(node, term.Const) and not callable(node.value) and not isinstance(node.value, Real):
            shape, _ = _table(IdentityKey(node.value))
        widths = []
        for size in _leaf_axes(shape, node.labels).values():
            if isinstance(size, Dim):
                size = size.extent
            widths.append(size if isinstance(size, int) else 0)
        yield f"{sequence(widths)} {int(isinstance(node, term.Const))} {scalar._number(keep)}"


def _storage(graph, op, stored, index):
    """The first use creates the physical storage; a later use may read
    it under a view. Only the core compares that view to the logical axes."""
    def token(d):
        if isinstance(d, Dim):
            d = graph.dims.get(d.name)
            if d is not None and d.extent is not None:
                d = d.extent
        return index.key(d) + 1 if isinstance(d, (int, Dim)) else 0

    physical = stored.setdefault(op.param.name, op.attrs.get("parameter_shape", op.param.shape))
    view = op.attrs.get("parameter_map")
    if view is not None and not hasattr(view, "axes"):
        return False
    axes = range(len(physical)) if view is None else view.axes
    order = sequence(axis if type(axis) is int and axis >= 0 else len(physical) for axis in axes)
    actual = sequence(map(token, physical))
    declared = sequence(map(token, op.param.shape))
    return core.ask(f"blocks.storage {actual} {order} {declared}") == "true"


def _level(op, d, fmt, inputs, gains, evidence):
    _, wire, _ = scalar.program(op, d, precision=fmt, carrier=True)
    level = core.ask(f"blocks.range {sequence(inputs)} {evidence} {wire}")
    return level if level != "?" and core.ask(f"blocks.real {gains} {wire}") == "true" else "?"


def _view_level(op, out, ids, fmt, initial, gains):
    """Apply the same range proof one instruction at a time along a
    unary path. The preceding result is the next input's bound; no
    extent evidence about this intermediate input is needed or given."""
    from .memo import table
    cache = table(_view_level).setdefault((IdentityKey(ids), fmt, initial, gains), {})
    pending = []
    node = out
    while isinstance(node, term.Move) and ids[node] not in cache:
        pending.append(node)
        node, = node.args
    level = cache.get(ids[node], initial)
    for node in reversed(pending):
        if level != "?":
            source = term.Input(node.args[0].labels, 0)
            step = term.Defn(term.move(node.labels, node.ix, source))
            evidence = sequence(_range_evidence(op, (source, step.out), {op.inputs[0]: None}))
            level = _level(op, step, fmt, (level,), gains, evidence)
        cache[ids[node]] = level
    return level


def _guarded_region(graph, readers, transports):
    """A downstream nonfinite cotangent also invalidates a zero-product cut.
    Restrict exact facts to components whose whole execution is guarded."""
    from ..primitives import of
    if not readers:
        return set(), set(), frozenset()
    layouts = {t.name: t.physical_layout for t in graph.tensors.values()
             if t.producer is None and t.physical_layout is not None}
    references = defaultdict(set)
    edges = _dependencies(graph)
    needed = _connected(edges, (op.output for op in readers))
    _, tables = snapshot([op.attrs for op in graph.ops if op.output in needed])
    watch(tables)
    unplaced, missing = set(), set()
    dimensions = TupleIndex()
    levels, stored = {}, {}
    for op in graph.ops:
        if op.output not in needed:
            continue
        try:
            d = term_for(of(op), op)
            if d is None:
                unplaced.add(op.output)
                missing.add(op.output)
                continue
            # A simplified value with a retained domain need not expose
            # every operation that the executor still evaluates.
            if d.domain:
                missing.add(op.output)
            # Shape.size resolves each feature by name in graph.dims, not
            # by the Dim object still attached to a tensor or parameter.
            attached = [*op.output.dims, *(dim for x in op.inputs for dim in x.dims),
                        *(op.param.shape if op.param is not None else ())]
            # Include dimensions occurring only inside movement counts.
            if (not _images(op, d, dimensions, unplaced=unplaced, runtime=(layouts, references[op.output], graph.dims))
                    or "parameter_map" in op.attrs):
                # A recorded view exposes its axes but not a uniform range proof.
                missing.add(op.output)
            if not _registered(dimensions, attached, graph.dims):
                unplaced.add(op.output)
            if op.param is not None and not _storage(graph, op, stored, dimensions):
                unplaced.add(op.output)
            nodes = _carriers(op, d)
            if not _compatible(op, nodes) or not _partitions(op, d, {}, None):
                unplaced.add(op.output)
            if (joined := _feature_join(d)) is not None and not _total(joined):
                missing.add(op.output)
            for fits, bounded in _tables(op, nodes, d.out.labels):
                if not fits:
                    unplaced.add(op.output)
                if not bounded:
                    missing.add(op.output)
        except (ImportError, NotImplementedError, TypeError, ValueError, ArithmeticError, core.CoreError):
            # A missing shape witness invalidates even the symbolic adjoint.
            unplaced.add(op.output)
            missing.add(op.output)
            continue
        try:
            if op.output in missing or any(t in missing for t in op.inputs):
                missing.add(op.output)
                continue
            # A Fac leaf must be nonexpanding on every nonnegative growth ray,
            # as well as at the base build. No such certificate for free factors.
            if any(isinstance(n, term.Fac) for n in nodes) and (
                    not op.has_factor or op.factor is None or core.le(op.factor, Mono()) is not True):
                missing.add(op.output)
                continue
            constants = [op.attrs.get("base_factor", 1)]
            if op.param is not None:
                if (op.param.pretrained is not None or op.param.init_law == "rescaled" or
                        any(isinstance(n, term.Param) and n.differential is not None for n in nodes)):
                    missing.add(op.output)
                    continue
                if op.param.init_constant is not None:
                    constants.append(op.param.init_constant)
            # A sibling contraction may read a producer which was not
            # visited while binding either join. Reconstruct every such
            # input frame before supplying its width to the range proof.
            frames = _shapes(op)
            if any(t in frames["conflicts"] for t in op.inputs):
                missing.add(op.output)
                continue
            gains = sequence(map(scalar._number, constants))
            views = _view_ids(d.out, dimensions)
            chain = len(op.inputs) == 1 and isinstance(d.out, term.Move) and views[d.out] is not None
            bank = transports.get(op)
            evidence = None if chain or bank else sequence(
                _range_evidence(op, term.walk(d.out, auxiliary=True), frames))
            # blocks.real screens divisors and nonexpansion; a transport
            # additionally needs the separate gain-floor certificate.
            for fmt in _PRECISIONS:
                inputs = [levels.get((t, fmt), "0") for t in op.inputs]
                if bank is not None:
                    level = bank.level(op, fmt, inputs, gains, frames)
                elif chain:
                    level = _view_level(op, d.out, views, fmt, inputs[0], gains)
                else:
                    level = _level(op, d, fmt, inputs, gains, evidence)
                if level == "?":
                    missing.add(op.output)
                    break
                levels[op.output, fmt] = level
        except (ImportError, NotImplementedError, TypeError, ValueError, ArithmeticError, core.CoreError):
            missing.add(op.output)
    ids = {x: i for i, x in enumerate((*graph.tensors.values(), *graph.params))}
    wire = sequence(f"{ids[x]} {ids[y]}" for x, y in edges)

    def approved(failed):
        marked = needed - _connected(edges, failed) if failed else needed
        claims = sequence(int(x in marked) for x in ids)
        guards = sequence(int(x in needed and x not in failed) for x in ids)
        return marked if core.ask(f"blocks.component {claims} {guards} {wire}") == "true" else set()

    seen = approved(missing | unplaced)
    pending = [ref for t in seen for ref in references.get(t, ())]
    runtime, visited = set(), set()
    while pending:
        ref = pending.pop()
        if isinstance(ref, IdentityKey):
            if ref not in visited:
                visited.add(ref)
                pending.extend(ref.value)
        else:
            runtime.add(ref)
    return seen, approved(unplaced) if missing else seen, frozenset(runtime)


class Plan(NamedTuple):
    pairs: dict
    pending: set
    forward: dict
    guarded: dict
    region: tuple
    runtime: frozenset
    carrier: frozenset
    transports: frozenset


@dependent
@scope()
@data_pass()
def _plans(graph, native, length):
    """Trace the two partitions, retaining unknown transports for explicit qualification."""
    from ..primitives import of
    joins, paths, roots = {}, [], set()
    candidates = []
    for op in graph.ops:
        if (out := _join(op)) is not None:
            joins[op.output] = (op, out)
            roots.add(op)
            continue
        parts = [joins[t] for t in op.inputs if t in joins]
        if not parts:
            continue
        d = term_for(of(op), op)
        if len(op.inputs) == 1:
            x, = op.inputs
            if x.dims == op.output.dims:
                joins[op.output] = parts[0]
                paths.append((op, d))
        elif len(parts) >= 2 and d is not None:
            candidates.append((op, d, parts))

    transports, linked, previous = {}, set(), {}
    if candidates and native:
        for bank in _gain_banks(paths, lambda op: op.attrs.get("base_factor", 1.)):
            try:
                transports.update(dict.fromkeys(bank.verify(previous), bank))
            except (ImportError, ValueError, ArithmeticError, core.CoreError):
                continue  # no certified transport from this binding
        linked = _lineage(graph, roots, transports, candidates)
    exclusive = _exclusive(graph, transports) if candidates and native else {}
    found, pending, forward = {}, set(), {}
    bindings = {}, {}
    for reader, d, parts in candidates:
        effects = None
        for i, (op, out) in enumerate(parts):
            matched = (reader in linked and len(op.inputs) == len(parts[1 - i][0].inputs)
                       and _pair(reader, d, i, parts, bindings=bindings) == "true")
            if matched and effects is None:
                nodes, wire, labels = scalar.program(reader, d)
                leaf = next(n for n in nodes if isinstance(n, term.Input) and n.index == i)
                axis = labels[_axis(op, out, leaf)]
                effects = core.ask(f"blocks.effects {axis} {wire}").split()
                pair = tuple(join for join, _ in parts)
                forward[reader] = (pair, effects)
            if matched and effects == ["true", "true"] and exclusive.get(op.output) == (reader, i):
                found[op] = parts[1 - i][0]
            else:
                pending.add(op)
    # A comparison costs k slots. Charge 2 to its input edges and k/n + k/m
    # to the two partitions (fractional shares per distinct partner). This sums
    # to at most the graph's edge count and always covers a sole reader.
    mates = defaultdict(set)
    for (a, b), _ in forward.values():
        mates[a].add(b)
        mates[b].add(a)
    for reader, ((a, b), _) in list(forward.items()):
        n, m, k = len(mates[a]), len(mates[b]), len(a.inputs)
        if k * n * m > 2 * n * m + k * (n + m):
            # Neither total adjoint can have an exclusive path. Keep the unresolved statement.
            del forward[reader]
    seen, placed, runtime = _guarded_region(graph, forward, transports)
    for join in list(found):
        if join.output not in placed:
            pending.add(join)
            del found[join]
    # Real arithmetic is required on the whole component, but only
    # propagate masks on paths into or out of a checked reader. A sibling
    # sharing a graph input has neither its operands nor its cotangent.
    seeds = {op.output for op in forward if op.output in seen}
    before = _reachable(graph, seeds, reverse=True)
    after = _reachable(graph, seeds)
    active = _reachable(graph, after, reverse=True)
    if before is None or after is None or active is None:
        seen = set()
        region = frozenset(), frozenset()
    else:
        region = (frozenset(t.name for t in before | after if not isinstance(t, str)),
                  frozenset(graph.params.keys() & active))
    # Only a used transport needs a nonzero multiplier. A downstream
    # zero gain does not invalidate a proof of disjoint support.
    used = set()
    todo = [t.producer for reader, (pair, _) in forward.items()
            if reader.output in seen or any(op in found for op in pair) for t in reader.inputs]
    while todo:
        op = todo.pop()
        if op in transports and op not in used:
            used.add(op)
            todo.extend(x.producer for x in op.inputs)
    return Plan(found, pending, {op: v for op, v in forward.items() if op.output in seen},
                {op: peer for op, peer in found.items() if op.output in seen}, region, runtime, frozenset(seen),
                frozenset(op.output.name for op in used))


class ExecutionChecks(NamedTuple):
    joins: frozenset[str]
    carrier: frozenset[str]
    parameters: frozenset[str]
    runtime: frozenset
    transports: frozenset[str] = frozenset()


class Boundary(NamedTuple):
    native: bool
    graph: tuple
    tables: tuple
    objectives: tuple
    programs: tuple
    data: tuple
    proofs: tuple
    checks: ExecutionChecks


def requires_evidence(solved):
    """Only applications that used a checked partition need the live graph."""
    return solved is not None and bool(solved.checks.joins)


class Bindings(NamedTuple):
    solved: Boundary | None
    source: Boundary | None
    requires_rebind: bool = False
    portable: bool = False

    def accepts(self, current, effective):
        if self.requires_rebind:
            return False
        if self.portable:
            return not requires_evidence(effective)
        return current in (self.solved, self.source)


@reading()
def boundary(graph, *, retain_absence=False):
    """Reconstruct the structural key at each reading, including unobserved collection edits."""
    from ..primitives import of
    revision()
    if not retain_absence and not has_candidates(graph):
        return None
    definitions = tuple(getattr(f, "__func__", f) for op in graph.ops for f in (of(op).defn,))
    records = ([(op, vars(op)) for op in graph.ops],
               [(t, vars(t)) for t in graph.tensors.values()],
               [(p, vars(p)) for p in graph.params.values()],
               graph.dims, graph.loss_inputs, graph.return_inputs, graph.unit_tensors, vars(graph.counts), definitions)
    nodes, tables = snapshot(records, structural=True)
    objectives = tuple((t.name, IdentityKey(o.law) if callable(o.law) else o.law, o.features, o.positions, o.batch)
                       for t, o in graph.objectives.items())
    # A stable factory can emit a different term. Snapshot its actual
    # labelled DAG, with one traversal across all definition roots.
    programs = [term_for(of(op), op) for op in graph.ops]
    syntax, data = snapshot(programs, syntax=True)
    plan = _current(graph)
    # Proof references are relative to the program. A structural graph copy
    # has different Python identities, not different wiring or cuts.
    ids = {op: i for i, op in enumerate(graph.ops)}
    proofs = (tuple((ids[a], ids[b]) for a, b in plan.pairs.items()), frozenset(map(ids.get, plan.pending)),
              tuple((ids[op], tuple(map(ids.get, pair)), tuple(effects)) for op, (pair, effects) in plan.forward.items()),
              tuple((ids[a], ids[b]) for a, b in plan.guarded.items()), plan.region, permanent(graph))
    # Runtime obligations belong to the solved graph, even if the source
    # also contains unreachable consumers or parameter uses.
    joins = {*plan.pairs, *plan.pairs.values(), *(op for pair, _ in plan.forward.values() for op in pair)}
    # Only parameters supplying a checked layout or carrier have storage
    # obligations. A shared allocation is identified by its parameter name.
    sources = _reachable(graph, plan.carrier | {op.output for op in joins}, reverse=True)
    parameters = graph.params.keys() if sources is None else graph.params.keys() & sources
    checks = ExecutionChecks(frozenset(op.output.name for op in joins),
                             frozenset(op.output.name for op in graph.ops if op.output in plan.carrier),
                             frozenset(parameters), plan.runtime, plan.transports)
    return Boundary(core.available(), nodes, tuple(map(table_key, tables)), objectives,
                    syntax, tuple(map(table_key, data)), proofs, checks)


def has_candidates(graph):
    plan = _current(graph)
    return bool(plan.pairs or plan.pending)


def joins(graph):
    """Recheck every surviving join on a rebind, even one whose partner disappeared."""
    return {op for op in graph.ops if _join(op) is not None}


def _current(graph):
    return _plans(graph, core.available(), len(graph.ops))


@reading()
def readers(graph):
    """Bindings in graph order, sharing a fresh support snapshot at each pass's first reader."""
    revision()
    cache = {}
    return {op: (i == 0, pair, effects, cache)
            for i, (op, (pair, effects)) in enumerate(_current(graph).forward.items())}


def _masked(binding, query, flags, effect):
    first, pair, effects, cache = binding
    if not core.available():
        cache.clear()
        return False
    if first:
        cache.clear()
    rows, signatures, verdicts = cache.setdefault(query, ({}, {}, {}))

    def row(join):
        if join not in rows:
            values = tuple(flags(t) for t in join.inputs)
            rows[join] = signatures.setdefault(values, (len(signatures), values))
        return rows[join]

    # Read each join once even for a complete bipartite graph. Compare the
    # interned support profiles, not the consumer programs or tensor pairs.
    (a, left), (b, right) = map(row, pair)
    if (a, b) not in verdicts:
        mask = sequence(f"{x} {y}" for x, y in zip(left, right, strict=True))
        verdicts[a, b] = core.ask(f"{query} {mask}") == "true"
    return verdicts[a, b] and effects[effect] == "true"


def disjoint(binding, zero):
    """The full labelled product vanishes where the nonzero blocks cannot overlap."""
    return _masked(binding, "blocks.disjoint", lambda t: int(zero(t)), 0)


def still(binding, changed, before, after):
    """Two endpoint zero facts and the motion flag for each part of each operand."""
    def flags(t):
        return f"{int(before[t.name])} {int(after[t.name])} {int(changed[t.name])}"
    return _masked(binding, "blocks.still", flags, 1)


@reading()
def peers(graph):
    """Symbolic scale readings on the stated real domain."""
    revision()
    return _current(graph).pairs


@reading()
def guarded(graph):
    """Only these restrictions may establish exact gradient cuts."""
    revision()
    return _current(graph).guarded


@reading()
def region(graph):
    revision()
    return _qualified_region(graph, len(graph.ops))


@dependent
def _qualified_region(graph, length):
    tensors, params = _current(graph).region
    dead = permanent(graph)
    if not dead:
        return tensors, params
    # A conditional zero can also remove an edge of a sibling loss.
    # Include consumers of those actual masks, not every user of their source.
    visible = _reachable(graph, {graph.tensors[t] for t in dead})
    active = _reachable(graph, visible, reverse=True)
    extra = graph.params.keys() if active is None else active & graph.params.keys()
    return tensors | dead, params | extra


@dependent
def _permanent(graph, length):
    """The same zero analysis as onset, without assuming any growing parameter still zero."""
    from ..onset import _zeros, zero_params
    frozen = zero_params(graph) - {p for p, param in graph.params.items() if param.trainable}
    zeros = _zeros(graph, {p: p in frozen for p in graph.params})
    seeds = {graph.tensors[name] for name in _current(graph).region[0]}
    gates = {t for t in graph.tensors.values() if zeros[t.name]}
    dead = _reachable(graph, seeds, gates=gates)
    return frozenset(t.name for t in dead) if dead is not None else frozenset()


@reading()
def permanent(graph):
    revision()
    return _permanent(graph, len(graph.ops)) if _current(graph).forward else frozenset()


@reading()
def stationary(graph):
    """Zero outputs, plus readers proved fixed with *all* trainable
    parameters moving. A trainable zero start is not a permanent zero."""
    dead = permanent(graph)
    if not dead:
        return dead
    return dead | _fixed_readers(graph, dead, len(graph.ops))


@dependent
def _fixed_readers(graph, dead, length):
    from ..onset import _step_changes, zero_params
    moving = {name for name, param in graph.params.items() if param.trainable}
    frozen = zero_params(graph) - moving
    endpoint = {name: name in dead for name in graph.tensors}
    changes = _step_changes(graph, {name: name in frozen for name in graph.params}, endpoint, endpoint, moving)
    return frozenset(op.output.name for op, binding in readers(graph).items()
                     if still(binding, changes, endpoint, endpoint))


@reading()
def cuts(graph, inactive):
    """Do not reuse proved cuts if the native core is no longer available."""
    revision()
    return _cuts(graph, inactive) if _current(graph).forward else {}


@dependent
def _cuts(graph, inactive):
    """Apply the existing structural zero rule per edge, before summing uses or paths."""
    from ..primitives import of
    dead = (inactive & region(graph)[0]) | permanent(graph)
    result = {}
    if dead:
        for op in graph.ops:
            flags = [t.name in dead for t in op.inputs]
            if any(flags):
                result[op] = of(op).backward_zero(op, flags, False if op.param else None)
    return result


@reading()
def stated(graph, op, premises):
    if REPRESENTATIVE_SELECTION not in premises:
        return premises
    revision()
    plan = _current(graph)
    if op.output.name in plan.region[0] and ZERO_PRODUCTS not in premises:
        premises = (*premises, ZERO_PRODUCTS)
    if op in plan.pending:
        return (*premises, UNRESOLVED)
    if op not in plan.pairs:
        return premises
    retained = tuple(s for s in premises if s not in (INPUT_PROPORTIONAL_UPDATE, REPRESENTATIVE_SELECTION))
    return retained + ((MOMENTS,) if op in plan.guarded else (MOMENTS, DOMAIN))


def keep(powers):
    """One max alternative, described by each monomial's powers of inactive inputs."""
    from ..onset import NoLimit
    wire = sequence(sequence(scalar._number(q) for q in row) for row in powers)
    result = core.ask(f"blocks.project {wire}")
    if result == "?":
        raise NoLimit("inactive block in a divisor: no verified finite limit")
    return result == "true"


def preserve_solution(e, d, *, unchanged=True):
    """Keep provenance, qualification and status on both types of reread."""
    from ..solve import _withhold_refuted

    def retained(premises):
        return premises if unchanged else tuple(s for s in premises if s not in (MOMENTS, DOMAIN))

    def merge(before, after):
        return tuple(dict.fromkeys(retained(before) + after))

    def augment(before, after):
        for name, items in before.items():
            after[name] = merge(items, after.get(name, ()))

    e.stated = merge(d.stated, e.stated)
    augment(d.param_stated, e.param_stated)
    augment(d.op_stated, e.op_stated)
    e.issues = d.issues + [issue for issue in e.issues if issue not in d.issues]
    e.unsettled = tuple(dict.fromkeys(d.unsettled + e.unsettled))
    _withhold_refuted(e, d.refuted_premises)
    if unchanged:
        e.decided = tuple(dict.fromkeys(d.decided + e.decided))
    e.diagnostic_only = d.diagnostic_only
    e.ray_limits = d.ray_limits
    e.face_readings = d.face_readings
    e.source = d.source
    e.source_block_boundary = d.source_block_boundary
    e.unstepped = d.unstepped.copy()
    e.unreached = d.unreached
    e.gradient_sized = d.gradient_sized
    e.contract = d.contract
    e.row_steps = d.row_steps
    e.eps_sized = d.eps_sized
    e.phase_solution = d.phase_solution or d


def check_binding(d, *, export=False, require_current=False):
    """Neither an exported coefficient nor a freeze survives loss of its supporting evidence."""
    from ..errors import DerivationError
    if export and d.diagnostic_only:
        raise DerivationError(d.diagnostic_only)
    if not export and not require_current and not d.unstepped:
        return
    # Premise and scale traversals already own a fresh immutable reading.
    # An independent coefficient export always rebinds both graphs.
    with scope(fresh=True) if export else reading():
        stale = (d.block_boundary != boundary(d.graph, retain_absence=d.block_boundary is not None) or
                 d.source is not None and d.source is not d.graph and d.source_block_boundary !=
                 boundary(d.source, retain_absence=d.source_block_boundary is not None))
    if stale:
        unavailable = "" if core.available() else f"{core.UNAVAILABLE.name}: "
        raise DerivationError(f"{unavailable}concat evidence changed since solving; derive again")


class RuleMap(dict):
    """Execution evidence also belongs to an empty parameter mapping."""

    def __init__(self, bindings):
        super().__init__()
        self.block_bindings = bindings

    def copy(self):
        result = RuleMap(self.block_bindings)
        result.update(self)
        return result


def bindings_for(d):
    distinct = d.source is not None and d.source is not d.graph
    return Bindings(d.block_boundary, d.source_block_boundary if distinct else d.block_boundary)


class _InstalledRule(NamedTuple):
    param: str
    status: object
    block_bindings: Bindings | None


class Installed(NamedTuple):
    """The obligations of hyperparameters already installed on a tape.
    Neither a replaced rule nor an in-place edit can rebind those values."""
    rows: tuple
    bindings: Bindings | None

    @staticmethod
    def capture(rules, derivation):
        rows = tuple((name, _InstalledRule(r.param, r.status, r.block_bindings)) for name, r in rules.items())
        binding = rules.block_bindings if isinstance(rules, RuleMap) else None
        if not rows and binding is None and derivation is not None:
            binding = bindings_for(derivation)
        return Installed(rows, binding)

    def mapping(self):
        result = RuleMap(self.bindings) if self.bindings is not None else {}
        result.update(self.rows)
        return result


def check_rules(graph, rules, derivation=None, *, executing=False, ratios=None):
    """Where the graph is supplied, bind even previously rendered in-memory rules.
    A mapping may contain rules from several readings; check each distinct key once."""
    from ..errors import DerivationError
    keys = {id(r.block_bindings): r.block_bindings for r in rules.values() if r.block_bindings}
    if isinstance(rules, RuleMap):
        keys[id(rules.block_bindings)] = rules.block_bindings
    if derivation is not None and not rules:
        keys[id(derivation)] = bindings_for(derivation)
    if not keys and (graph is None or rules):
        return None
    if graph is None:
        invalid = any(b.requires_rebind or requires_evidence(b.solved) for b in keys.values())
        checks = None
    else:
        import torch
        with reading(fresh=not executing), torch._C._DisableFuncTorch():
            retained = any(b.solved is not None or b.source is not None for b in keys.values())
            current = boundary(graph, retain_absence=retained)
            effective, revived = current, False
            if any(b.portable and not b.requires_rebind for b in keys.values()):
                from ..parameterization import Status
                live = graph.reaching()
                revived = any(r.status is Status.UNREACHED and name in live.params for name, r in rules.items())
                if live is not graph:
                    effective = boundary(live)
            solved = [b.solved.checks for b in keys.values() if b.solved is not None]
            if not keys and current is not None:
                # A plain empty dict can be a copy of parameter-free rules.
                # Reconstruct the checks even without a retained boundary.
                solved.append(current.checks)
            joins = frozenset().union(*(c.joins for c in solved))
            carrier = frozenset().union(*(c.carrier for c in solved))
            parameters = frozenset().union(*(c.parameters for c in solved))
            runtime = frozenset().union(*(c.runtime for c in solved))
            transports = frozenset().union(*(c.transports for c in solved))
            available = {op.output.name for op in graph.ops if op.output.name in joins and _join(op) is not None}
        invalid = (revived or any(not b.accepts(current, effective) for b in keys.values()) or
                   joins != available or not carrier.issubset(graph.tensors))
        checks = ExecutionChecks(joins, carrier, parameters, runtime, transports) if joins else None
    mismatched = next((name for name, r in rules.items() if r.param != name), None)
    if invalid or mismatched is not None:
        if mismatched is not None:
            reason = f"concat evidence changed: the rule for {mismatched} belongs to {rules[mismatched].param}"
        elif any(b.requires_rebind for b in keys.values()):
            reason = "concat evidence is unavailable after loading"
        elif graph is None:
            reason = "concat evidence requires the original graph"
        else:
            reason = "concat evidence changed since rule export"
        raise DerivationError(f"{reason}; derive again and supply the matching graph")
    if checks and ratios is not None:
        for op in graph.ops:
            if op.output.name in checks.carrier and op.has_factor and op.factor is not None:
                check_gain(op, op.attrs.get("base_factor", 1.0) * op.factor.factor(ratios))
    return checks


def check_gain(op, gain):
    """The range screen requires unit-bounded multipliers in this actual build."""
    from ..errors import DerivationError
    if not isinstance(gain, Real) or not abs(gain) < float("inf") or core.ask(
            f"blocks.tableValues 1 {scalar._number(gain)}") != "true":
        raise DerivationError(f"{op.output.name}: executed gain exceeds the concat range certificate")


def check_parameters(graph, params, names, ratios, transposed, base, required):
    """Check physical storage before the optimizer can skip a frozen group."""
    from ..errors import DerivationError
    from ..torch_model import Shape
    stored = {}
    for op in graph.ops:
        if op.param is not None and op.param.name not in stored:
            name = op.param.name
            layout = op.param.shape[::-1] if name in transposed else op.param.shape
            stored[name] = op.attrs.get("parameter_shape", layout)
    shape = Shape(base if base is not None else {k: d.base_size for k, d in graph.dims.items()}, ratios, {})

    def size(d):
        return shape.dim_size(graph, d) if shape.base.get(d.name) is not None else None

    for key, value in params.items():
        name = names(key)
        if name not in required:
            continue
        widths = [size(d) if isinstance(d, Dim) else d for d in stored[name]]
        if None in widths or core.ask(f"blocks.frame {sequence(widths)} {sequence(value.shape)}") != "true":
            raise DerivationError(f"{name}: parameter storage does not establish the concat evidence")


def _precisions(tensors):
    """Include the arithmetic chosen by autocast, not just storage."""
    import torch
    for x in tensors:
        if x.is_floating_point():
            yield x.dtype
            device = x.device.type
            if torch.is_autocast_enabled(device):
                yield torch.get_autocast_dtype(device)


def check_transports(graph, checks, factor, dtypes):
    """The same composed lower bound at every concrete application.
    The TP interpreter has symbolic (coefficient, power) scalars instead."""
    from ..errors import DerivationError
    from ..primitives import of
    if not checks or not checks.transports:
        return
    previous = {}
    precisions = set(dtypes) or {scalar._dtype(fmt) for fmt in _PRECISIONS[1:]}
    paths = [(op, term_for(of(op), op)) for op in graph.ops if op.output.name in checks.transports]
    for bank in _gain_banks(paths, lambda op: factor(op) if op.has_factor else 1.):
        for dtype in precisions:
            floors = bank.floors(dtype, previous) if bank.gain is not None else dict.fromkeys(bank.ops, "?")
            for op, level in floors.items():
                if level == "?":
                    raise DerivationError(f"{op.output.name}: nonzero concat transport not established in {dtype}")


def check_application(graph, rules, ratios, tensors, resolved_factor=None):
    """Bind the concrete build before changing a module or skipping optimizer groups."""
    def factor(op):
        if op.factor is not None:
            return op.attrs.get("base_factor", 1.0) * op.factor.factor(ratios)
        if resolved_factor is not None:
            return resolved_factor(op)

    with reading(fresh=True):
        checks = check_rules(graph, rules, ratios=ratios, executing=True)
        if checks and checks.transports:
            check_transports(graph, checks, factor, _precisions(tensors))
        return checks


def check_operand(graph, checks, op, xs, context):
    """Validate the path once per actual arithmetic dtype in this forward reading."""
    from .memo import table
    if op.output.name not in checks.transports:
        return
    checked = table(check_operand).setdefault(graph, set())
    needed = {context.dtype, *_precisions(xs)} - checked
    if needed:
        check_transports(graph, checks, context.factor, needed)
        checked.update(needed)


def check_runtime(checks, shapes, graph, size):
    """Bind the input axes used by movement counts to this concrete build."""
    from ..errors import DerivationError
    if not checks:
        return
    for name, rank in checks.runtime:
        shape = shapes.get(name, ())
        # The image compiler substitutes dimensions, including growing
        # ones, for these references. Never check just their base sizes.
        axes = graph.tensors[name].physical_layout
        widths = [size(d) if isinstance(d, Dim) else d if isinstance(d, int) else None for d in axes]
        expected = sequence([rank + 1, *(n + 1 if n is not None else 0 for n in widths)])
        actual = sequence([len(shape) + 1, *(n + 1 for n in shape)])
        if core.ask(f"blocks.frame {expected} {actual}") != "true":
            detail = next((f"axis {i} expected {n}, got {m}" for i, (n, m) in enumerate(zip(widths, shape))
                           if n is not None and n != m), f"expected {rank} axes, got {len(shape)}")
            raise DerivationError(f"runtime input rank or extent contradicts concat evidence: {name} {detail}")


def check_execution(op, xs, weight, checks, size, factor):
    """Recheck the actual operand frames, including broadcasts and callable
    parameter views, before executing with a previously certified partition."""
    from ..errors import DerivationError
    if weight is not None and op.param.name in checks.parameters:
        declared = sequence(map(size, op.param.shape))
        if core.ask(f"blocks.frame {declared} {sequence(weight.shape)}") != "true":
            raise DerivationError(f"{op.output.name}: executed parameter shape contradicts concat evidence")
    if op.output.name in checks.carrier:
        from ..primitives import of
        d = term_for(of(op), op)
        if d is None or not _compatible(op, _carriers(op, d), (xs, weight)):
            raise DerivationError(f"{op.output.name}: executed input shape cannot broadcast the certified labels")
        if op.has_factor and op.factor is not None:
            check_gain(op, factor(op))
        for t, value in zip(op.inputs, xs, strict=True):
            shape = t.physical_layout or t.placement
            if shape is None:
                continue
            from ..physical_layout import fixed_extent
            # Reserve zero for an unknown count, not a known empty axis.
            lengths = (size(d) if isinstance(d, Dim) else fixed_extent(d) if isinstance(d, tuple) else d
                       for d in shape)
            expected = sequence(int(n) + 1 if isinstance(n, int) else 0 for n in lengths)
            actual = sequence(n + 1 for n in value.shape)
            if core.ask(f"blocks.frame {expected} {actual}") != "true":
                raise DerivationError(f"{op.output.name}: executed input shape contradicts concat range evidence")
    if op.output.name in checks.joins:
        # A tensor can occur more than once. Bind every actual operand
        # at its slot, even in a direct execute call with different sizes.
        frames = [tuple(x.shape) for _, x in zip(op.inputs, xs, strict=True)]
        if _wire(op, _join(op), {}, frames, resolve=size) is None:
            raise DerivationError(f"{op.output.name}: executed input shape contradicts concat evidence")


def _comparison(x, whole):
    if x is None or whole is None:
        return "undecided"
    try:
        answer = core.ask(f"blocks.alike {core.encode(representation(x))} {core.encode(representation(whole))}")
    except core.CoreError:
        return "undecided"  # outside the scale codec's limits
    return answer if answer == "undecided" else f"{x} vs {whole}: {answer}"


def whole(join, values):
    """Drop zero energies, not their places in the denominator (CONCAT_FORWARD)."""
    total = join.output.size
    return mono_max(x + (t.size - total) / 2 for t, x in zip(join.inputs, values, strict=True) if x is not None)


def _profile(peer, scale, dead):
    values = [None if t.name in dead else scale(t.name) for t in peer.inputs]
    total = whole(peer, values)
    return ["zero" if x is None else _comparison(x, total) for x in values]


def readings(d):
    """Compare at the actual init, not the steady forward stand-ins of zero starts."""
    from ..errors import DerivationError
    from ..onset import init_forward
    paired = peers(d.graph)
    if not paired:
        return
    try:
        forward = init_forward(d)
    except DerivationError:
        forward = None
    dead = permanent(d.graph)
    exact = guarded(d.graph)
    reasons, unresolved = [], []
    for op, peer in paired.items():
        initial = (_profile(peer, forward.__getitem__, ()) if forward is not None
                   else ["undecided"] * len(peer.inputs))
        training = _profile(peer, d.trained, dead) if op in exact else ["undecided"] * len(peer.inputs)
        parts = [f"{t.name} paired with {other.name} (init {init}, training {trained})"
                 for t, other, init, trained in zip(op.inputs, peer.inputs, initial, training, strict=True)]
        (unresolved if "undecided" in initial + training else reasons).append(
            f"{op.output.name}: " + ", ".join(parts))
    yield Decided("concat block restriction", Decision.DERIVED,
                  "Adjoints restrict to matching blocks: " + ", ".join(op.output.name for op in paired))
    for comparisons, outcome in ((reasons, Decision.DERIVED), (unresolved, Decision.UNDECIDED)):
        if comparisons:
            yield Decided("concat block scales", outcome,
                          f"Formal comparisons to the whole for defined executions under {MOMENTS.name}: "
                          + "; ".join(comparisons))


def pull(peer, scale, g, inactive, *, reported=False):
    """G = gain + RMS(peer), including dilution (CONCAT_FORWARD); the same sum on block i reads RMS(peer_i).
    The core proves restriction commutes with the VJP, not the normalized gain law (MOMENTS)."""
    # The reader used its operand scale (including any zero stand-in); a replay of
    # the reported gradient starts instead from the reassembled, live whole.
    values = [None if t.name in inactive else scale(t) for t in peer.inputs]
    total = whole(peer, values) if reported else scale(peer.output)
    return [None if x is None or total is None else g + (x - total) for x in values]
