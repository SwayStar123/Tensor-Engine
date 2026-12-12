"""The target module's forward checked against the traced graph at the target's scale, before setup changes it.

`trace` records the base build's FX operations (`entries`). At setup the target is FX-traced once more: it must run
the same operations, wired the same way, run every block it registers exactly once and repeat its stacks' first
block in every later one (`check`). The values the trace's builder consumes are then compared on the target folded
to one block per stack (`Fold`; `Traced.check_forward` appends each distinct fold to the builder as a build whose
readings must continue the probes' power laws, `Law`).
"""
from __future__ import annotations

import itertools
import math
import numbers
import re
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
# a constant the tracer stores on the traced module (FX's tensor constants, `frontend.EXPORT_CONSTANT`)
GENERATED_CONSTANT = re.compile(r"(_tensor_constant|_tensor_engine_export_constant_)\d+")
TRACER_MARKS = frozenset({"_is_torch_compile"})     # what Dynamo writes on a module it traces, whatever its values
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
    """A quantity's value in each probe build (base first), the exponent per axis the builder read from them, and the
    axes along which it is a power of a rounded extent."""
    values: tuple
    exponents: Mapping[str, Fraction]
    rounded: Mapping[str, Rounded]

    def scale(self, point: Mapping[str, float], base: Mapping[str, float]) -> float:
        return math.prod((point[axis] / base[axis]) ** float(e) for axis, e in self.exponents.items())

    def predicted(self, points: list[Mapping[str, float]], target: Mapping[str, float]) -> float:
        return self.values[0] * self.scale(target, points[0])

    def holds(self, actual, points: list[Mapping[str, float]], target: Mapping[str, float],
              observed: Mapping[str, int] | None = None) -> bool:
        """Whether ``actual`` continues the law at ``target`` (integers exactly where the probes are an exact power,
        else within one rounding; others to 1e-6, the trace's reading tolerance, a rounded extent's power taken at
        the extent the target is ``observed`` to have, else at any one rounding of it)."""
        if isinstance(actual, bool) or not isinstance(actual, numbers.Real):
            return False
        scales = [self.scale(point, points[0]) for point in (*points, target)]
        if all(isinstance(v, numbers.Integral) for v in self.values):
            if not float(actual).is_integer():
                return False
            if all(v == round(self.values[0] * scale) and math.isclose(v, self.values[0] * scale, rel_tol=1e-12)
                   for v, scale in zip(self.values, scales)):
                exact = self.values[0] * scales[-1]       # exact over the probes: continued exactly
                noise = 1e-12 * max(1.0, abs(exact))
                return math.floor(exact + noise) <= actual <= math.ceil(exact - noise)
            return rounds_power_law((*self.values, actual), scales)
        exact = self.values[0] * math.prod((target[axis] / points[0][axis]) ** float(e)
                                           for axis, e in self.exponents.items() if axis not in self.rounded)
        observed = observed or {}
        return any(math.isclose(actual, exact * math.prod(factors), rel_tol=1e-6) for factors in itertools.product(
            *([(observed[axis] / rounded.extent[0]) ** rounded.power] if axis in observed else rounded.factors(
                target[axis]) for axis, rounded in self.rounded.items())))


@dataclass(frozen=True)
class Unscaled:
    """A forward number (``where``) that changes with the build size (``law``) while the graph holds its base value (a
    rule takes the base build's and no lowering carries it); ``tensors``: those of the nodes that read it."""
    where: str
    tensors: tuple[str, ...]
    law: Law


@dataclass(frozen=True)
class TracedForward:
    """The base build's operations, where a deeper build's later blocks read earlier ones (`links`), the builder's
    inputs from the probe builds (`Probes`, kept unconsumed), and how to bind a target: its ``example`` inputs and the
    trace's ``use_export``."""
    entries: tuple[Entry, ...]
    links: Mapping[str, Mapping[int, tuple[Ref, ...]]]
    probes: Any
    example: Callable[[nn.Module], tuple]
    use_export: bool


@dataclass(frozen=True)
class Fold:
    """The target's operations on the traced graph: ``position`` maps each to its base-build entry; ``blocks`` lists
    each stack's executed blocks in order, ``members`` each block's operations and ``streams`` each block's stream
    input (indices into the target's operations)."""
    position: Mapping[int, int]
    blocks: Mapping[str, tuple[str, ...]]
    members: Mapping[tuple[str, str], tuple[int, ...]]
    streams: Mapping[tuple[str, str], int]


def qualified(value) -> str:
    if isinstance(value, (torch.dtype, torch.device, torch.layout, torch.memory_format)) or value is Ellipsis:
        return repr(value)
    name = getattr(value, "__qualname__", None)
    module = getattr(value, "__module__", None) or type(value).__module__
    return f"{module}.{name}" if name is not None else type(value).__qualname__


def _configuration(gm: fx.GraphModule, node) -> Any:
    """What a module call runs besides its arguments: its module's class (the settings its rule reads are held to every
    build by `_Builder.check_reads`)."""
    if node.op == "call_module":
        return qualified(parametrize.type_before_parametrizations(gm.get_submodule(node.target)))
    return None


def entries(gm: fx.GraphModule, block_of: Callable, rename: Callable[[str], str] = lambda name: name) -> list[Entry]:
    """``gm``'s operations (``block_of``: a node's (stack, block) or None; ``rename``: a module or attribute path's
    traced name; a constant the tracer registered, its kind and order, the tracer numbering its names as it goes)."""
    index = {node: k for k, node in enumerate(gm.graph.nodes)}
    constants: dict[str, int] = {}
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
            return value if value is None or isinstance(value, (bool, str)) else qualified(value)

        target = node.target if isinstance(node.target, str) else _get_qualified_name(node.target)
        if node.op in ("call_module", "get_attr"):
            target = rename(target)
        generated = GENERATED_CONSTANT.fullmatch(target)
        if node.op == "get_attr" and generated:
            target = f"{generated[1]}#{constants.setdefault(target, len(constants))}"
        shape = form((node.args, node.kwargs, _configuration(gm, node)))
        out.append(Entry(node.op, target, shape, tuple(found), block_of(node), node.name,
                         tuple(m.name for m in node.all_input_nodes)))
    return out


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


def _backs(form) -> list[Ref]:
    if isinstance(form, Ref):
        return [form] if form.kind == "back" else []
    return [ref for item in form for ref in _backs(item)] if isinstance(form, tuple) else []


def _members(operations: list[Entry]) -> dict[tuple[str, str], list[int]]:
    """Each block's operations (indices into ``operations``), blocks in the order they first run."""
    members: dict[tuple[str, str], list[int]] = {}
    for k, entry in enumerate(operations):
        if entry.block is not None:
            members.setdefault(entry.block, []).append(k)
    return members


def _block_refs(operations: list[Entry], members: Mapping[tuple[str, str], list[int]],
                outside: Callable[[int], Ref]) -> Callable[[tuple[str, str], Ref], Ref]:
    """A read by an operation of a block, relative to it: "local", "back" or, outside its stack, ``outside``."""
    position = {k: i for indices in members.values() for i, k in enumerate(indices)}
    order, counts = {}, {}         # a block's index among its stack's blocks
    for block in members:
        counts[block[0]] = counts.get(block[0], -1) + 1
        order[block] = counts[block[0]]

    def block_ref(block, ref: Ref) -> Ref:
        read = operations[ref.index].block
        if read == block:
            return Ref("local", position[ref.index])
        if read is not None and read[0] == block[0]:
            return Ref("back", (order[block] - order[read], position[ref.index]))
        return outside(ref.index)
    return block_ref


def links(operations: list[Entry]) -> dict[str, dict[int, tuple[Ref, ...]]]:
    """Per stack, per operation of a block past the first (its index in the block), the earlier blocks' operations it
    reads ("back" `Ref`s), as ``operations`` (a deeper build's) wire them; refused where its later blocks differ."""
    members = _members(operations)
    block_ref = _block_refs(operations, members, lambda k: Ref("out", None))
    found: dict[str, dict[int, tuple[Ref, ...]]] = {}
    firsts: dict[str, tuple[str, str]] = {}
    for block, indices in members.items():
        if firsts.setdefault(block[0], block) != block:
            for i, k in enumerate(indices):
                backs = tuple(_backs(_relative(operations[k].form, lambda ref: block_ref(block, ref))))
                if found.setdefault(block[0], {}).setdefault(i, backs) != backs:
                    raise FrontendError(f"stack {block[0]!r}: the deeper build's later blocks read earlier ones "
                                        f"differently at {operations[k].described()}")
    return found


def _outputs(base: tuple[Entry, ...]) -> dict[str, set[int]]:
    """Per stack, the positions in the traced block of the operations read outside it."""
    position = {k: i for indices in _members(base).values() for i, k in enumerate(indices)}
    out: dict[str, set[int]] = {}
    for entry in base:
        for k in _reads(entry.form):
            read = base[k].block
            if read is not None and (entry.block is None or entry.block[0] != read[0]):
                out.setdefault(read[0], set()).add(position[k])
    return out


def _same_block(first, other, stream: tuple[Ref, Ref]) -> bool:
    """Whether a later block's form is its stack's first block's, the first block's stream input read as the later
    block's (``stream``: the two, as each block's form reads them)."""
    if first == stream[0]:
        return other == stream[1]
    if isinstance(first, tuple) and isinstance(other, tuple) and len(first) == len(other):
        return all(_same_block(a, b, stream) for a, b in zip(first, other))
    return first == other


def check(base: tuple[Entry, ...], carried: Mapping[str, Mapping[int, tuple[Ref, ...]]], target: list[Entry],
          streams: Mapping[tuple[str, str], int], registered: Mapping[str, tuple[str, ...]],
          refuse: Callable[[str], None]) -> Fold:
    """``target`` (`entries` of the target module; ``streams``: each block's stream input, by index; ``registered``:
    each stack's blocks) folded onto the base build's operations ``base``, its later blocks reading earlier ones where
    a deeper build's do (``carried``, `links`); ``refuse`` where it is not the traced graph."""
    members = _members(target)
    for stack, blocks in registered.items():
        idle = sorted(set(blocks) - {block for s, block in members if s == stack})
        if idle:
            refuse(f"stack {stack!r} registers blocks {idle} its forward never runs")
    first_block: dict[str, list[int]] = {}
    counterpart: dict[int, int] = {}             # a later block's operation -> its stack's first block's
    for (stack, block), indices in members.items():
        first = first_block.setdefault(stack, indices)
        if len(indices) != len(first):
            refuse(f"block {block!r} of stack {stack!r} runs {len(indices)} operations, its first block "
                   f"{len(first)}: each block runs once and repeats the first")
        counterpart.update((k, f) for k, f in zip(indices, first) if k != f)
    kept = [k for k in range(len(target)) if k not in counterpart]
    folded = {k: position for position, k in enumerate(kept)}
    folded.update((k, folded[f]) for k, f in counterpart.items())
    if len(kept) != len(base):
        refuse(f"it runs {len(kept)} operations outside its stacks' later blocks, the trace {len(base)}")
    block_ref = _block_refs(target, members, lambda k: Ref("out", folded[k]))
    position = {k: i for indices in members.values() for i, k in enumerate(indices)}     # index in its block
    last = {block[0]: block for block in members}     # each stack's last block
    outputs = _outputs(base)

    def reads_back(stack: str, at: int, backs: tuple[Ref, ...]) -> bool:
        """Whether a later block's operation ``at`` reads earlier blocks where the deeper build's does, or, with no
        deeper build, the traced block's one output read outside it (the stream, by `_same_block`)."""
        if stack in carried:
            return carried[stack][at] == backs
        read = sorted(outputs.get(stack, ()))
        if len(read) != 1:
            refuse(f"stack {stack!r}: no deeper build shows which of its traced block's outputs read outside it "
                   f"({read}) a later block reads; trace its depth axis")
        return all(ref.index == (1, *read) for ref in backs)

    for k, entry in enumerate(target):
        expected = base[folded[k]]
        stack = entry.block and entry.block[0]
        if k in counterpart:
            first = target[counterpart[k]]
            stream = tuple(block_ref(block, Ref("node", streams[block])) if block in streams else None
                           for block in (first.block, entry.block))
            relative = _relative(entry.form, lambda ref: block_ref(entry.block, ref))
            same = (stream == (None, None) or None not in stream) \
                and _same_block(_relative(first.form, lambda ref: block_ref(first.block, ref)), relative, stream) \
                and reads_back(stack, position[k], tuple(_backs(relative)))
        else:
            same = _relative(entry.form, lambda ref: Ref("node", folded[ref.index])) == expected.form
        # a read of another stack must be of its last block
        same = same and all((read := target[r].block) is None or read[0] == stack or read == last[read[0]]
                            for r in _reads(entry.form))
        if not same or (entry.op, entry.target, stack) != (expected.op, expected.target,
                                                           expected.block and expected.block[0]):
            refuse(f"{entry.described()} runs where the trace has {expected.described()}")
    blocks: dict[str, list[str]] = {}
    for stack, block in members:
        blocks.setdefault(stack, []).append(block)
    return Fold(folded, {stack: tuple(names) for stack, names in blocks.items()},
                {block: tuple(indices) for block, indices in members.items()}, dict(streams))
