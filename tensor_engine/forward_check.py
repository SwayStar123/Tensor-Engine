"""The target module's forward checked against the traced graph at the target's scale, before setup changes it.

`trace` records each build's FX operations (`entries`) and, per literal number they read, the exponents its builds
follow (`TracedForward`). At setup the target is FX-traced once more (no forward pass), folded to one block per stack,
and must run the same operations, read every number on its traced law at the target's scale (a number that is no power
law over the builds, e.g. inside a timestep feature map, is read by no derivation step and not compared), and repeat
its stacks' first block in every later one. A module call reads its configuration and a scalar buffer its value as
arguments.
"""
from __future__ import annotations

import itertools
import math
import numbers
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Mapping

import torch
import torch.fx as fx
import torch.nn as nn
from torch.fx.node import _get_qualified_name
from torch.nn.utils import parametrize

from .errors import FrontendError

NUMBER = "<number>"     # the slot of a literal number in an operation's form
REMEDY = ("the coefficients are for the traced function: build the target with the forward the traced builds ran (e.g. "
          "a gain or size policy fixed across proxy and target), or trace and tune a proxy in the target's regime")


@dataclass(frozen=True)
class Ref:
    """A node an operation reads: ``kind`` "node" (its index); in a later stack block "local" (index in the block),
    "back" ((blocks back, index in that block)) or "out" (index in the folded graph)."""
    kind: str
    index: Any


@dataclass(frozen=True)
class Entry:
    """One FX operation: what it runs, its arguments' ``form`` (numbers as `NUMBER`, nodes as `Ref`), the ``numbers``,
    the (stack, block) it runs in, and its node's name and inputs (for messages)."""
    op: str
    target: str
    form: tuple
    numbers: tuple
    block: tuple[str, str] | None
    name: str
    reads: tuple[str, ...]

    def described(self) -> str:
        return f"{self.name} ({self.target}{' of ' + ', '.join(self.reads) if self.reads else ''})"


def rounds_power_law(values, scales) -> bool:
    """Whether integer ``values`` are one rounding (floor, ceiling or nearest) of a single ``c * scale`` at ``scales``
    (a builder may write ``int(8 * width / 3)``)."""
    return any(max((value + low) / scale for value, scale in zip(values, scales))
               < min((value + high) / scale for value, scale in zip(values, scales))
               for low, high in ((0, 1), (-1, 0), (-0.5, 0.5)))


@dataclass(frozen=True)
class Rounded:
    """A number that is an exact ``power`` of an integer ``extent`` (its values at the axis values ``along``, base, pair
    and third; its own ``exponent``), off one power law by the extent's rounding (`_Builder.rounded_power`)."""
    extent: tuple[int, int, int]
    along: tuple
    exponent: Fraction
    power: float

    def factors(self, target: float) -> list[float]:
        """``(n / extent base) ** power`` for each integer n the extent continues to at axis value ``target``."""
        scales = [(v / self.along[0]) ** float(self.exponent) for v in (*self.along, target)]
        low = max((v - 1) / scale for v, scale in zip(self.extent, scales)) * scales[-1]
        high = min((v + 1) / scale for v, scale in zip(self.extent, scales)) * scales[-1]
        return [(n / self.extent[0]) ** self.power for n in range(max(1, math.floor(low)), math.ceil(high) + 1)
                if rounds_power_law((*self.extent, n), scales)]


@dataclass(frozen=True)
class Law:
    """A literal number's value in each build (base first), the exponent per axis the trace read from them, and the
    axes along which it is a power of a rounded extent."""
    values: tuple
    exponents: Mapping[str, Fraction]
    rounded: Mapping[str, Rounded]

    def scale(self, point: Mapping[str, float], base: Mapping[str, float]) -> float:
        return math.prod((point[axis] / base[axis]) ** float(e) for axis, e in self.exponents.items())

    def holds(self, actual, points: list[Mapping[str, float]], target: Mapping[str, float]) -> bool:
        """Whether ``actual`` continues the law at ``target`` (integers within one rounding, else to 1e-6, the trace's
        reading tolerance, up to a rounded extent's rounding)."""
        scales = [self.scale(point, points[0]) for point in (*points, target)]
        if all(isinstance(v, numbers.Integral) for v in self.values):
            return float(actual).is_integer() and rounds_power_law((*self.values, actual), scales)
        exact = self.values[0] * math.prod((target[axis] / points[0][axis]) ** float(e)
                                           for axis, e in self.exponents.items() if axis not in self.rounded)
        return any(math.isclose(actual, exact * math.prod(factors), rel_tol=1e-6) for factors in
                   itertools.product(*(rounded.factors(target[axis]) for axis, rounded in self.rounded.items())))


@dataclass(frozen=True)
class TracedForward:
    """The base build's operations, each number's `Law`, the builds' axis values (base first), and how to bind a
    target: its ``example`` inputs and the trace's ``use_export``."""
    entries: tuple[Entry, ...]
    laws: tuple[tuple[Law | None, ...], ...]      # None: no power law over the builds, not compared
    points: tuple[Mapping[str, float], ...]
    example: Callable[[nn.Module], tuple]
    use_export: bool

    @property
    def axes(self) -> set[str]:
        """The axes some number's law reads."""
        return {axis for laws in self.laws for law in laws if law is not None for axis in law.exponents}


def _qualified(value) -> str:
    if isinstance(value, (torch.dtype, torch.device, torch.layout, torch.memory_format)) or value is Ellipsis:
        return repr(value)
    name = getattr(value, "__qualname__", None)
    return f"{value.__module__}.{name}" if name is not None else type(value).__qualname__


def _configuration(gm: fx.GraphModule, node) -> Any:
    """What a node reads besides its arguments: a module call its module's class and plain attributes, a scalar (0-d)
    buffer its value."""
    if node.op == "call_module":
        module = gm.get_submodule(node.target)
        return (_qualified(parametrize.type_before_parametrizations(module)),
                tuple(sorted((key, value) for key, value in vars(module).items()
                             if not key.startswith("_") and key != "training")))
    if node.op == "get_attr":
        value = gm
        for atom in node.target.split("."):
            value = getattr(value, atom)
        if isinstance(value, torch.Tensor) and not isinstance(value, nn.Parameter) and value.dim() == 0:
            return value.item()
    return None


def entries(gm: fx.GraphModule, block_of: Callable, rename: Callable[[str], str] = lambda name: name) -> list[Entry]:
    """``gm``'s operations (``block_of``: a node's (stack, block) or None; ``rename``: a module or attribute path's
    traced name)."""
    index = {node: k for k, node in enumerate(gm.graph.nodes)}
    out = []
    for node in gm.graph.nodes:
        found = []

        def form(value):
            if isinstance(value, fx.Node):
                return Ref("node", index[value])
            if isinstance(value, numbers.Real) and not isinstance(value, bool):
                found.append(value)
                return NUMBER
            if isinstance(value, (tuple, list)):
                return type(value).__name__, tuple(map(form, value))
            if isinstance(value, dict):
                return "dict", tuple((key, form(item)) for key, item in value.items())
            if isinstance(value, slice):
                return "slice", form(value.start), form(value.stop), form(value.step)
            return value if value is None or isinstance(value, (bool, str)) else _qualified(value)

        target = node.target if isinstance(node.target, str) else _get_qualified_name(node.target)
        if node.op in ("call_module", "get_attr"):
            target = rename(target)
        shape = form((node.args, node.kwargs, _configuration(gm, node)))
        out.append(Entry(node.op, target, shape, tuple(found), block_of(node), node.name,
                         tuple(m.name for m in node.all_input_nodes)))
    return out


def traced_forward(builds: list[list[Entry]], points: list[Mapping[str, float]],
                   read: Callable[[str, tuple], Law | None], example, use_export: bool) -> TracedForward:
    """The base build's operations with each number's law (``read``: from its node's name and value in each build)."""
    base = builds[0]
    for build in builds[1:]:
        differ = next((b for b, e in zip(base, build) if (b.op, b.target, b.form) != (e.op, e.target, e.form)), None)
        if differ is not None or len(build) != len(base):
            raise FrontendError(f"the builds trace to different operations at {(differ or base[-1]).described()}")
    laws = tuple(tuple(read(entry.name, values) for values in zip(*(build[k].numbers for build in builds)))
                 for k, entry in enumerate(base))
    return TracedForward(tuple(base), laws, tuple(points), example, use_export)


def _relative(form, encode: Callable[[Ref], Ref]):
    if isinstance(form, Ref):
        return encode(form)
    if isinstance(form, tuple):
        return tuple(_relative(item, encode) for item in form)
    return form


def _reads(form) -> list[int]:
    if isinstance(form, Ref):
        return [form.index]
    return [k for item in form for k in _reads(item)] if isinstance(form, tuple) else []


def _same_block(first, other, stream: tuple[Ref, Ref]) -> bool:
    """Whether a later block's form is its stack's first block's, the first block's stream input read as the later
    block's (``stream``: the two, as each block's form reads them)."""
    if first == stream[0]:
        return other == stream[1]
    if isinstance(first, tuple) and isinstance(other, tuple) and len(first) == len(other):
        return all(_same_block(a, b, stream) for a, b in zip(first, other))
    return first == other


def check(forward: TracedForward, target: list[Entry], streams: Mapping[tuple[str, str], int],
          scale: Mapping[str, float]) -> None:
    """Raise unless ``target`` (`entries` of the target module; ``streams``: each block's stream input, by index) is
    the traced forward at ``scale``."""
    def refuse(problem: str):
        raise FrontendError(f"at {dict(scale)}, the target's forward is not the traced graph: {problem}; {REMEDY}")

    members: dict[tuple[str, str], list[int]] = {}
    for k, entry in enumerate(target):
        if entry.block is not None:
            members.setdefault(entry.block, []).append(k)
    first_block: dict[str, list[int]] = {}
    counterpart: dict[int, int] = {}             # a later block's operation -> its stack's first block's
    for (stack, block), indices in members.items():
        first = first_block.setdefault(stack, indices)
        if len(indices) != len(first):
            refuse(f"block {block!r} of stack {stack!r} runs {len(indices)} operations, its first block "
                   f"{len(first)}")
        counterpart.update((k, f) for k, f in zip(indices, first) if k != f)
    kept = [k for k in range(len(target)) if k not in counterpart]
    folded = {k: position for position, k in enumerate(kept)}
    folded.update((k, folded[f]) for k, f in counterpart.items())
    if len(kept) != len(forward.entries):
        refuse(f"it runs {len(kept)} operations outside its stacks' later blocks, the trace {len(forward.entries)}")

    position = {k: i for indices in members.values() for i, k in enumerate(indices)}     # index in its block
    order = {block: sum(b[0] == block[0] for b in list(members)[:i]) for i, block in enumerate(members)}

    def block_ref(block, ref: Ref) -> Ref:
        read = target[ref.index].block
        if read == block:
            return Ref("local", position[ref.index])
        if read is not None and read[0] == block[0]:
            return Ref("back", (order[block] - order[read], position[ref.index]))
        return Ref("out", folded[ref.index])

    last = {block[0]: block for block in members}     # each stack's last block
    points = list(forward.points)
    entered: dict[str, Ref] = {}       # per stack, where a later block's stream comes from

    def wired(stack, stream: tuple[Ref | None, Ref | None]) -> bool:
        """A later block's stream is one fixed node of the block before it, as its first block's is a node outside."""
        if stream == (None, None):
            return True
        return None not in stream and stream[1].kind == "back" and stream[1].index[0] == 1 \
            and entered.setdefault(stack, stream[1]) == stream[1]

    for k, entry in enumerate(target):
        base = forward.entries[folded[k]]
        stack = entry.block and entry.block[0]
        if k in counterpart:
            first = target[counterpart[k]]
            stream = tuple(block_ref(block, Ref("node", streams[block])) if block in streams else None
                           for block in (first.block, entry.block))
            same = wired(stack, stream) and _same_block(_relative(first.form, lambda ref: block_ref(first.block, ref)),
                                                        _relative(entry.form, lambda ref: block_ref(entry.block, ref)),
                                                        stream)
        else:
            same = _relative(entry.form, lambda ref: Ref("node", folded[ref.index])) == base.form
        # read from outside its own stack, a stack is its last block
        same = same and all((read := target[r].block) is None or read[0] == stack or read == last[read[0]]
                            for r in _reads(entry.form))
        if not same or (entry.op, entry.target, stack) != (base.op, base.target, base.block and base.block[0]):
            refuse(f"{entry.described()} runs where the trace has {base.described()}")
        for slot, (actual, law) in enumerate(zip(entry.numbers, forward.laws[folded[k]])):
            if law is not None and not law.holds(actual, points, scale):
                traced = "; ".join(f"{axis} = {', '.join(f'{v:g}' for v in sorted({p[axis] for p in forward.points}))}"
                                   for axis in forward.points[0])
                predicted = law.values[0] * law.scale(scale, forward.points[0])
                refuse(f"{entry.described()} reads {actual!r} (number {slot + 1} of its arguments and configuration), "
                       f"where the trace predicts {predicted:.6g} from {traced}")
