"""Population projection of a labelled law. Keep the operands and premises with the law, and the write
with its scale: these are what the depth join uses, not necessarily every input to the computation."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

from ..assumptions import JOINT_CAPTURE_INDEPENDENCE, JointLaw
from ..capture import (BOUNDED_LOGITS, Law, averaged, factor_scale, join, join_scaled, leading_indices,
                       renormalized, shifted)
from ..exponents import ONE, mono_max
from ..primitives.base import term_for
from . import contractions, fold, movement, normalise, pointwise, scan, selection, structure, term as t
from .key_sum import over_keys
from .laws import Law as TensorLaw


@dataclass(frozen=True)
class Population:
    law: Law
    inputs: tuple[int, ...]
    scale: object = None
    stated: tuple = ()
    write: Population | None = None

    def average(self, joint=None):
        value = averaged(self.law)
        if joint is JointLaw.UNKNOWN:
            value = Law.UNKNOWN
        stated = self.stated
        if joint is not None and value is not Law.UNKNOWN:
            stated += (JOINT_CAPTURE_INDEPENDENCE,)
        return replace(self, law=value, stated=stated)


def _sum(terms, sizes=None):
    """For concatenation compare total energies. For a sum compare entry scales."""
    powers = [x.scale for x in terms]
    if any(p is None for p in powers):
        return Population(Law.UNKNOWN, tuple(i for x in terms for i in x.inputs))
    if sizes is not None:
        powers = [size + p * 2 for size, p in zip(sizes, powers)]
    leading = [terms[i] for i in leading_indices(powers)]
    return Population(join_scaled([x.law for x in terms], powers),
                      tuple(dict.fromkeys(i for x in leading for i in x.inputs)),
                      mono_max([x.scale for x in terms]),
                      tuple(dict.fromkeys(s for x in leading for s in x.stated)))


def _powers(x, seen):
    """Exponents of the tensor leaves of a pointwise product, retaining shared factors."""
    from ..primitives import of
    if x not in seen:
        seen[x] = Counter({x: 1})
        if (op := x.producer) is not None:
            out = term_for(of(op), op).out
            if (args := pointwise.binary_inputs(out)) and out.fn == "mul":
                seen[x] = sum((_powers(op.inputs[a.index], seen) for a in args), Counter())
    return seen[x]


def _product(op, xs, scales):
    inputs = tuple(i for x in xs for i in x.inputs)
    laws = [x.law for x in xs]
    if Law.UNKNOWN in laws:
        return Population(Law.UNKNOWN, inputs)
    if Law.DIFFUSE not in laws:
        return Population(Law.MEAN if Law.MEAN in laws else Law.FRAME, inputs)
    seen = {}
    powers = sum((_powers(op.inputs[i], seen) for i in inputs), Counter())
    if max(powers.values()) > 1:
        return Population(Law.MEAN if all(k % 2 == 0 for k in powers.values()) else Law.UNKNOWN, inputs)
    if scales.assumptions.capture_joint_law is JointLaw.INDEPENDENT:
        return Population(Law.DIFFUSE, inputs, stated=(JOINT_CAPTURE_INDEPENDENCE,))
    return Population(Law.UNKNOWN, inputs)


def centred(a):
    """A homogeneous image of a centred entry has mean (phi(1)+phi(-1)) E|x|/2."""
    if a and a.scale == "homogeneous" and a.numpy(1.0) + a.numpy(-1.0) != 0:
        return "claims.ACT_HOMOGENEOUS_MEAN"
    return None


def _image(a, x):
    if x.law is not Law.DIFFUSE or a.odd:
        return x
    if a.scale == "homogeneous":
        return replace(x, law=Law.MEAN if centred(a) else Law.DIFFUSE)
    return replace(x, law=Law.MEAN if x.scale == ONE and a.gaussian_mean_nonzero else Law.UNKNOWN)


def _step_scale(op, scales):
    params = getattr(scales, "params", None)
    if params is None or op.param.name not in params:
        raise ValueError(f"{op.output.name}: capture-law propagation needs the derived scale of {op.param.name}")
    return params[op.param.name]


def _fold(node, read, op, scales):
    step = node.step
    if step is node.stream:
        return read(step)
    if isinstance(step, t.Move) and isinstance(step.ix, t.Bc) and step.args == (node.stream,):
        return read(node.stream)
    if isinstance(step, t.Input):
        return replace(read(step), inputs=tuple(range(len(op.inputs))))
    if (isinstance(step, t.Move) and isinstance(step.ix, t.Cat) and step.ix.out.sort == t.ENTRIES
            and node.stream in step.args and len(step.args) == 2):
        value = read(step)
        added = next((read(a) for a in step.args if a is not node.stream), None)
        if value and added:
            return replace(value, write=replace(added, law=value.law))
        return None
    if write := fold.write(node):
        branch, weight = write
        x, y = read(node.stream), read(branch)
        if not x or not y:
            return None
        if scales is None:
            return replace(x, write=replace(y, inputs=y.inputs if weight is None else x.inputs + y.inputs))
        k = factor_scale(scales, op)
        if weight is None:
            added = replace(y, scale=y.scale + k)
            return replace(_sum((x, added)), write=added)
        both = x.inputs + y.inputs
        power = x.scale.max(y.scale) + k + _step_scale(op, scales)
        added = Population(join(y.law, x.law), both, power)
        value = _sum((x, added))
        return replace(value, law=renormalized(value.law), inputs=both, write=added)
    if isinstance(step, t.Co) and step.fn == "add":
        carrier, update = step.args
        if isinstance(carrier, t.Ein) and carrier.args[0] is node.stream:
            x, y = read(node.stream), read(update)
            if x and y:
                value = _sum((x, y))
                return replace(value, write=replace(y, law=value.law))
    return None


def capture(op, out, laws, scales):
    """The trained population law. A missing transfer cannot establish a mean, frame or diffuse law."""
    def leaf(i):
        power = scales.get(op.inputs[i].name) if scales is not None else None
        return Population(laws[i] if laws is not None else Law.UNKNOWN, (i,), power)

    def transfer(y, read):
        if isinstance(y, t.Input):
            return leaf(y.index)
        if isinstance(y, t.Const) and y.like and y.value == 0:
            return read(y.like)
        if isinstance(y, t.Stop):
            return read(y.arg)
        if isinstance(y, t.Fold):
            return _fold(pointwise.implicit(y), read, op, scales)
        if isinstance(y, t.Rec):
            transition = scan.rank_one(y)
            if transition:
                return read(y.args[transition.slots.index("v")]).average(scales.assumptions.capture_joint_law)
        if isinstance(y, t.Move):
            if movement.view(op, y) and not movement.physical(op, y):
                return None if movement.selects_positions(y) else read(y.args[0])
            if isinstance(y.ix, t.Mod) and isinstance(y.ix.extent, tuple) and y.ix.extent[0] == "broadcast":
                return read(y.args[0])
            if isinstance(y.ix, t.Radix) and structure.matrix(y):
                return read(y.args[0])
            if movement.copies(y) is not None:
                return read(y.args[0])
            if isinstance(y.ix, t.Cat):
                xs = [read(a) for a in y.args]
                if None not in xs:
                    sizes = None if y.ix.out.sort == t.ENTRIES else [op.inputs[x.inputs[0]].size for x in xs]
                    return _sum(xs, sizes)
            if isinstance(y.ix, t.Bc) and y.ix.axis.sort == t.ENTRIES:
                return read(y.args[0])
            if isinstance(y.ix, t.Bc) and y.ix.extent == 1 and isinstance(y.args[0], (t.Move, t.Red)):
                return read(y.args[0])
        if isinstance(y, t.Ein):
            return _contract(y, read)
        if isinstance(y, t.Red):
            if y.how in ("mean", "sum") and isinstance(y.arg, t.Input) and all(
                    lab.sort == t.POSITION for lab in y.over):
                return read(y.arg).average()
            if contractions.mixture_axis(y) and isinstance(y.arg, t.Co):
                weights, values = y.arg.args
                if contractions.window(weights, values):
                    sources = {i.index for i in t.walk(values) if isinstance(i, t.Input)}
                    if len(sources) == 1:
                        return leaf(sources.pop()).average(scales.assumptions.capture_joint_law)
        if isinstance(y, t.Co):
            from .step_moves import rotated_axis
            if rotated_axis(y):
                x = read(y.args[0].args[0])
                return x if x.law is Law.DIFFUSE else None
            if (parts := selection.parts(y)) and selection.matches(None, parts):
                return read(parts[1]).average(scales.assumptions.capture_joint_law)
            if contractions.balancing(y):
                return Population(Law.MEAN, (), stated=(BOUNDED_LOGITS,))
            if a := structure.activation(y):
                return _image(a, read(y.args[0]))
            if parts := normalise.parts(y):
                x = read(parts[0])
                return replace(x, law=renormalized(x.law)) if x and parts[1] == "layer" else x
            if (y.fn == "where" and isinstance(y.args[1], t.Input) and isinstance(y.args[2], t.Const)
                    and y.args[2].value == -float("inf")):
                return read(y.args[1])
            if args := pointwise.binary_inputs(y):
                xs = [read(a) for a in args]
                return _sum(xs) if y.fn == "add" else _product(op, xs, scales)
            if y.fn == "add":
                a, b = pointwise.implicit(y).args
                if isinstance(b, (t.Const, t.Buf, t.Param)) or isinstance(b, t.Move) and isinstance(b.args[0], t.Param):
                    x = read(a)
                    return replace(x, law=shifted(x.law)) if x else None
                if isinstance(b, t.Co) and b.fn == "mul" and isinstance(b.args[0], t.Param):
                    diff = b.args[1]
                    if isinstance(diff, t.Co) and diff.fn == "sub" and diff.args[1] is a:
                        b = diff.args[0]
                xs = read(a), read(b)
                return _sum(xs) if None not in xs else None
            if y.fn in ("mul", "div"):
                a, b = y.args
                if (isinstance(b, t.Co) and b.fn == "rsqrt" and isinstance(b.args[0], t.Co)
                        and b.args[0].fn == "add" and isinstance(b.args[0].args[0], t.Buf)
                        and isinstance(b.args[0].args[1], t.Const)):
                    return read(a)
                if isinstance(b, (t.Fac, t.Param, t.Const, t.Buf)):
                    return read(a)
                if isinstance(a, t.Fac) and (x := read(b)):
                    return x if x.scale is None else replace(x, scale=x.scale + factor_scale(scales, op))
                if isinstance(b, t.Draw) and isinstance(a, t.Input):
                    return read(a).average()
                if y.fn == "mul" and isinstance(a, t.Input) and isinstance(b, t.Input):
                    if not any(l.sort == t.FEATURE and l in b.labels for l in a.labels):
                        x, w = read(b), read(a)
                        power = None if w.scale is None or x.scale is None else w.scale + x.scale
                        return replace(x, scale=power)
        return None

    value = TensorLaw.project(out, transfer)
    return value or Population(Law.UNKNOWN, tuple(range(len(op.inputs))))


def _contract(y, read):
    if len(y.args) != 2:
        return None
    a, b = y.args
    if isinstance(b, t.Param):
        if isinstance(a, t.Input):
            return read(a)
        if isinstance(a, t.Move) and movement.window(a):
            sources = [x for x in t.walk(a) if isinstance(x, t.Input)]
            if len(sources) == 1:
                x = read(sources[0])
                return x if structure.matrix(y) else x.average()
    if isinstance(a, t.Input) and isinstance(b, t.Input):
        if over_keys(y, a, b):
            return read(b).average()
        over = contractions.summed(y)
        if (over and not contractions.pairwise(y) and all(l in a.labels and l in b.labels and l.sort == t.FEATURE
                                                        for l in over)):
            x = read(b)
            return x.average() if any(l.sort == t.KEY for l in b.labels) else x
    if isinstance(a, t.Const) and isinstance(b, t.Input) and all(l.sort == t.POSITION for l in contractions.summed(y)):
        return read(b).average()
    if contractions.mixture_axis(y) and contractions.normalized(a):
        return read(b)
    return None
