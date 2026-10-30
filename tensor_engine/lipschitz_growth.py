"""How a Lipschitz certificate's constants grow along the scaling axes (`exponents`).

A size factor in a `lipschitz.Bound` is a constant recording its monomial; weight-norm symbols grow as `weight_scales`
derives from the rules; premises are stated Theta(1). `growth` composes these by `claims.GROWTH_ALGEBRA` over a bound
fixed along the axis. Along an axis that grows a stream's block count, the certificate is a recurrence instead
(`Stack`, built by `lipschitz.certify` through `collapse`), whose product of the blocks' factors 1 + c is bounded or
faster than every power by `claims.RESIDUAL_PRODUCT`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping

from .claims import GROWTH_ALGEBRA, RESIDUAL_PRODUCT
from .exponents import Mono, Scale, mono_max
from .lipschitz import (FLOOR, ONE, SPREAD, UNIT, ZERO, Bound, Measured, _postorder, product, symbol, total,
                        weight_symbol)

ASSUMED = (
    "weight norms grow as `weight_scales` derives: i.i.d. centred (sub-)Gaussian init entries, a fixed number of steps "
    "with entries O(the derived step), no cancellation between the init and the trained part",
    "along depth, every layer's weight norms are in the same Theta class",
    "dense inputs' magnitudes and the normalisers' floors are Theta(1); the head spreads are too where `typical`",
    "exponents ignore log factors (the measured spread grows like sqrt(log heads)); a product of blocks at total "
    "exponent 0 is bounded only if the blocks' factors carry none",
    "constants whose growth is not derived (unit scaling's op constants, fixed tables) are reported open",
)


@dataclass(frozen=True)
class Growth:
    """How a bound grows along one scaling axis n, the others at the certified shape: "power", at most like
    n^``exponent`` (an upper exponent, exact where every leaf's is); "faster" than every power (with the leaves growing
    as stated); "open" (not derived); "infinite" (an unstated premise leaves it infinite at every shape), with ``why``;
    or "zero" at every shape."""
    kind: str
    exponent: Fraction = Fraction(0)
    why: str = ""

    def __str__(self) -> str:
        return f"n^{self.exponent}" if self.kind == "power" else f"{self.kind}: {self.why}"


def power(exponent) -> Growth:
    return Growth("power", Fraction(exponent))


# which non-power growth a combination takes first: a product with a not-derived factor is not derived (that factor
# may decay), a sum with a term faster than every power is too
_FIRST = {"product": ("infinite", "open", "faster"), "sum": ("infinite", "faster", "open"),
          "max": ("infinite", "faster", "open")}


def combine(kind: str, gs: list[Growth]) -> Growth:
    """The growth of a sum / product / min / max of bounds with these growths (`claims.GROWTH_ALGEBRA` on powers)."""
    zero = [g for g in gs if g.kind == "zero"]
    if zero and (kind in ("product", "min") or len(zero) == len(gs)):
        return zero[0]
    gs = [g for g in gs if g.kind != "zero"]
    if kind == "min":
        held = [g for g in gs if g.kind != "infinite"]          # a bound that holds makes the min finite
        gs, order = (held, ("open",)) if held else (gs, ("infinite",))
    else:
        order = _FIRST[kind]
    for k in order:
        hit = sorted({g.why for g in gs if g.kind == k})
        if hit:
            return Growth(k, why="; ".join(hit))
    powers = [g.exponent for g in gs if g.kind == "power"]
    if powers:
        return power(GROWTH_ALGEBRA.formula(kind, powers))
    return Growth("faster", why="; ".join(sorted({g.why for g in gs})))


def growths(bound: Bound, axis: str, leaf) -> dict[int, Growth]:
    """Every node's growth along ``axis``; ``leaf(name)``: a symbol's."""
    out: dict[int, Growth] = {}
    for node in _postorder(bound):
        if node.kind == "const":
            g = Growth("zero") if not node.value else Growth("open", why=node.scale) if isinstance(node.scale, str) \
                else power(node.scale.get(axis))
        elif node.kind == "symbol":
            g = leaf(node.name)
        elif node.kind == "unbounded":
            g = Growth("infinite", why="; ".join(sorted(node.reasons)))
        else:
            g = combine(node.kind, [out[id(a)] for a in node.args])
        out[id(node)] = g
    return out


def growth(bound: Bound, axis: str, leaf) -> Growth:
    return growths(bound, axis, leaf)[id(bound)]


# ----- the recurrence of a stream's blocks ----------------------------------------------------------------------------

STREAM, LAYER, STACK = "S", "layer", "stack|"     # a block's symbolic stream input and the stacks' symbols' prefix


@dataclass(frozen=True)
class Stack:
    """A stream's ``blocks`` blocks (their count growing like ``depth``) as a recurrence: the stream's state before the
    first (``entry``) and one block's output (``exit``) on a symbolic input of magnitude ``STREAM`` carrying every
    source with constant ``LAYER`` (`collapse`); ``own``: its block's parameters, a new source at every layer (layer 0's
    symbols); ``symbols``: the symbols standing for the last layer's magnitude ("size") and constants (by source)."""
    name: str
    depth: Mono
    blocks: int
    entry: Measured
    exit: Measured
    own: frozenset
    symbols: Mapping[str, str]


def collapse(model, run, states) -> tuple[dict[str, Stack], str]:
    """`GraphModel._walk` with each stream's block run once (as layer 0) on its symbolic input, and the ops after it
    reading its `Stack`'s symbols. Returns the stacks and why the outputs do not read only those ("" if they do): an
    op reads a tensor inside another stream's blocks, whose state here is its first layer's."""
    from .primitives import of
    stacks, done, inner = {}, set(), {}

    def refused(op) -> str:
        read = [t for t in op.inputs if t in inner]
        return f"{op.output.name} reads {read[0].name}, inside the blocks of stream {inner[read[0]]}" if read else ""

    for op in model.graph.ops:
        if op in done:
            continue
        if op not in model.in_block:
            if refused(op):
                return stacks, refused(op)
            run(op, 0)
            continue
        name = model.in_block[op]
        block, start = model.blocks[name], model.graph.tensors[name].producer
        entry = states[block.stream]
        states[block.stream] = Measured(entry.norm, symbol(STREAM), entry.numel, entry.keys, {LAYER: ONE})
        for block_op in block.ops:
            if refused(block_op):
                return stacks, refused(block_op)
            run(block_op, 0)
        exit = states[block.output]
        keys = sorted((set(entry.sources) | set(exit.sources)) - {LAYER})
        symbols = {"size": f"{STACK}{name}|size", **{k: f"{STACK}{name}|{k}" for k in keys}}
        own = frozenset(weight_symbol(model._key(o, 0), o) for o in block.ops
                        if o.param is not None and o.param.name not in model.graph.depth_tied)
        stacks[name] = Stack(name, of(start).stream_depth(start), model.shape.blocks(model.graph, name), entry, exit,
                             own, symbols)
        states[block.stream] = states[block.output] = Measured(
            exit.norm, symbol(symbols["size"]), entry.numel, entry.keys, {k: symbol(symbols[k]) for k in keys})
        inner.update({o.output: name for o in block.ops if o.output is not block.output})
        done.update(block.ops)
    return stacks, ""


class _NotDerived(Exception):
    """A stack whose blocks are not a recurrence of the form `stack_growths` reads."""


def _is_zero(b: Bound) -> bool:
    return b.kind == "const" and b.value == 0


def _affine(bound: Bound) -> tuple[Bound, Bound]:
    """(a, b) with ``bound`` = a S + b in the symbolic stream input's magnitude S (``STREAM``)."""
    out: dict[int, tuple[Bound, Bound]] = {}
    for node in _postorder(bound):
        parts = [out[id(a)] for a in node.args]
        linear = [i for i, (a, _) in enumerate(parts) if not _is_zero(a)]
        if node.kind == "symbol" and node.name == STREAM:
            part = (ONE, ZERO)
        elif not linear:
            part = (ZERO, node)
        elif node.kind == "sum":
            part = (total(*(a for a, _ in parts)), total(*(b for _, b in parts)))
        elif node.kind == "product" and len(linear) == 1:
            (i,) = linear
            others = [b for j, (_, b) in enumerate(parts) if j != i]
            part = (product(parts[i][0], *others), product(parts[i][1], *others))
        else:
            raise _NotDerived(f"its bounds are not affine in its stream input's magnitude (it enters a {node.kind}"
                              f"{' twice' if node.kind == 'product' else ''})")
        out[id(node)] = part
    return out[id(bound)]


def _part(bound: Bound, axis: str, leaf) -> tuple[float | None, Growth | None]:
    """(c, R) with ``bound`` = c + R along ``axis``: c its exact part constant along the axis (None: a Theta(1) part of
    undetermined constant, as a weight norm), R's growth (None: no other part)."""
    gs = growths(bound, axis, leaf)
    out: dict[int, tuple] = {}
    for node in _postorder(bound):
        parts, g = [out[id(a)] for a in node.args], gs[id(node)]
        cs, rests = [c for c, _ in parts], [r for _, r in parts]
        if node.kind == "const" and not isinstance(node.scale, str) and node.scale.get(axis) == 0:
            part = (node.value, None)
        elif node.kind == "sum":
            kept = [r for r in rests if r is not None]
            part = (None if None in cs else math.fsum(cs), combine("sum", kept) if kept else None)
        elif node.kind == "product":
            whole = [gs[id(a)] for a in node.args]
            kept = [combine("product", [r, *whole[:i], *whole[i + 1:]]) for i, r in enumerate(rests) if r is not None]
            part = (0.0 if 0.0 in cs else None if None in cs else math.prod(cs),
                    combine("sum", kept) if kept else None)
        elif node.kind in ("min", "max") and all(r is None for r in rests):
            part = (None if None in cs else (min if node.kind == "min" else max)(cs), None)
        elif (g.kind == "power" and g.exponent == 0) or g.kind == "open":
            part = (None, None if g.kind == "power" else g)      # Theta(1), its constant undetermined
        else:
            part = (0.0, g)
        out[id(node)] = part
    return out[id(bound)]


def blocks_product(factor: Bound, stack: Stack, axis: str, leaf) -> Growth:
    """The growth of the product of the blocks' factors (each ``factor``, one block's): fixed in number along an axis
    that does not grow the stack, else by `claims.RESIDUAL_PRODUCT` from factor = 1 + c."""
    d = stack.depth.get(axis)
    whole = growth(factor, axis, leaf)
    if not d or whole.kind in ("infinite", "open", "zero"):
        return combine("product", [whole] * stack.blocks)
    c, rest = _part(factor, axis, leaf)
    if c is None:
        return Growth("open", why=f"{stack.name}: a block multiplies by a factor of undetermined Theta(1) constant, "
                                  "whose product over the blocks is polynomial only if it is at most 1")
    if c > 1:
        return Growth("faster", why=f"{stack.name}: every block multiplies by more than {c:g}")
    if c == 0:
        return Growth("open", why=f"{stack.name}: a block's factor has no part constant along {axis} (no identity "
                                  "path through the block): its product over the blocks is not derived")
    if c < 1:
        return Growth("open", why=f"{stack.name}: the blocks contract (factor {c:g} < 1): their decay is not derived")
    if rest is None or rest.kind == "zero":
        return power(0)
    if rest.kind != "power":
        return rest
    total_exponent = d + rest.exponent
    e = RESIDUAL_PRODUCT.formula(total_exponent)
    return power(e) if e is not None else Growth(
        "faster", why=f"{stack.name}: the blocks' factors 1 + c multiply to exp(Theta(sum c)), sum c ~ {axis}^"
                      f"{total_exponent}")


def stack_growths(stack: Stack, axis: str, leaf) -> dict[str, Growth]:
    """Growth along ``axis`` of the symbols standing for the stack's last layer. With x_l the magnitude (or a source's
    constant), x_(l+1) = a x_l + b (a, b: one block's, free of x): x_L is a^L x_0 + sum_j a^j b, Theta of the product
    of the blocks' a's times (x_0 + L b) when a = 1 + c; a block parameter's constant is the largest layer's, b a^(L-1)."""
    try:
        if stack.entry.also or stack.exit.also or stack.entry.norm != stack.exit.norm:
            raise _NotDerived("its block's output is not in its stream input's norm and bounds")
        a, b = _affine(stack.exit.size)
        sources = dict(stack.exit.sources)
        lipschitz = sources.pop(LAYER, ZERO)
        for what, x in (("Lipschitz constant", lipschitz), *((f"constant in {k}", v) for k, v in sources.items())):
            if not _is_zero(_affine(x)[0]):
                raise _NotDerived(f"its {what} depends on its stream input's magnitude")
    except _NotDerived as e:
        return {s: Growth("open", why=f"{stack.name}: {e}") for s in stack.symbols.values()}
    d = stack.depth.get(axis)

    def g(x):
        return growth(x, axis, leaf)

    def through(factor, start, per_block):
        if _is_zero(factor):
            return g(per_block)                  # a block's output forgets its input
        if d:
            return combine("product", [blocks_product(factor, stack, axis, leaf),
                                       combine("sum", [g(start), combine("product", [power(d), g(per_block)])])])
        gf = g(factor)
        return combine("sum", [combine("product", [gf] * stack.blocks + [g(start)]),
                               *(combine("product", [gf] * j + [g(per_block)]) for j in range(stack.blocks))])

    def last(per_block):         # a block parameter: its largest layer's, through the blocks after it
        if _is_zero(lipschitz):
            return g(per_block)
        if d:                        # the factors are at least 1: the first layer's
            return combine("product", [blocks_product(lipschitz, stack, axis, leaf), g(per_block)])
        gl = g(lipschitz)
        return combine("max", [combine("product", [gl] * j + [g(per_block)]) for j in range(stack.blocks)])

    out = {stack.symbols["size"]: through(a, stack.entry.size, b)}
    for k, s in stack.symbols.items():
        if k != "size":
            out[s] = last(sources[k]) if k in stack.own else \
                through(lipschitz, stack.entry.sources.get(k, ZERO), sources.get(k, ZERO))
    return out


# ----- weight norms and the certificate's exponents --------------------------------------------------------------------

def weight_scales(certificate, derivation, init: bool = True, steps: bool = True) -> dict[str, Scale | str | None]:
    """Each weight symbol's growth under the derived rules (a `solve.Derivation`; a str: why none is derived; None:
    zero): the larger of its ``init`` part, the effective init entry scale times a random block's gain in the use's
    norm (`param_geometry.use_norm`), and its ``steps`` part, a step's entry scale times fan-in for operator and row
    norms (attained by an aligned rank-one step), else 1. Assumed: `ASSUMED`'s first entry."""
    from .param_geometry import use_norm

    def scale(op):
        result = derivation.params.get(op.param.name)
        if result is None:
            return f"{op.param.name}: no derived rule"
        if "parameter_map" in op.attrs:
            return f"{op.param.name}: used through a parameter map, whose norm's growth is not derived"
        norm = use_norm(op)
        if norm.kind is None:
            return f"{op.param.name}: {norm.reason}"
        fan_in, fan_out = norm.fan_in, norm.fan_out
        # a Gaussian block's operator norm is Theta(sqrt(rows) + sqrt(cols)) with high probability
        random = {"spectral": (fan_in - fan_out / 2).max(fan_in / 2), "rows": fan_in}.get(norm.kind, UNIT)
        step = fan_in if norm.kind in ("spectral", "rows") else UNIT
        parts = [s + gain for s, gain in ((result.sigma if init else None, random), (result.mu if steps else None, step))
                 if s is not None]
        return mono_max(parts) if parts else None
    return {name: scale(op) for name, (_, op, _) in certificate.weights.items()}


@dataclass(frozen=True)
class Exponents:
    """`exponents`' result: per loss input, {"size" or a source's `lipschitz.Certificate.label`: {axis: `Growth`}}, and
    what the growths rest on (``assumed``, with the premises stated Theta(1))."""
    outputs: Mapping[str, Mapping[str, Mapping[str, Growth]]]
    assumed: tuple[str, ...]


def exponents(certificate, scales: Mapping[str, Scale | str | None], typical: bool = False) -> Exponents:
    """How each loss input's magnitude and its constant in each source (a block parameter's: its largest layer's) grow
    along each scaling axis alone, the others at the certified shape. ``scales``: each weight symbol's (`weight_scales`).
    The floors are stated Theta(1), the head spreads too if ``typical`` (else unstated: the worst case). Along a depth
    axis (one that grows a stream's block count) it reads the recurrence (`Stack`) instead of the unrolled outputs."""
    out: dict[str, dict] = {name: {} for name in certificate.outputs}
    for axis in certificate.axes:
        depth = any(s.depth.get(axis) for s in certificate.stacks.values())
        outputs = certificate.folded if depth and not certificate.unfolded else certificate.outputs
        for name, m in outputs.items():
            bounds = {"size": [m.size]}
            for k, b in m.sources.items():
                bounds.setdefault(certificate.label(k), []).append(b)
            if axis in certificate.fixed or (depth and certificate.unfolded):
                why = certificate.unfolded or "the positions are fixed by the certificate's seq_len"
                grown = {label: Growth("open", why=why) for label in bounds}
            else:
                gs = growths(Bound("sum", args=tuple(b for bs in bounds.values() for b in bs)), axis,
                             leaves(certificate, axis, scales, typical, depth))
                grown = {label: combine("max", [gs[id(b)] for b in bs]) for label, bs in bounds.items()}
            for label, g in grown.items():
                out[name].setdefault(label, {})[axis] = g
    stated = [f"premise {s} is Theta(1): {text}" for s, text in certificate.premises.items()
              if s.startswith(FLOOR) or typical]
    return Exponents(out, ASSUMED + tuple(stated))


def leaves(certificate, axis: str, scales, typical: bool, depth: bool):
    """A symbol's growth along ``axis``: weights by ``scales``, premises and inputs Theta(1) (spreads only if
    ``typical``), a stack's by its recurrence (`stack_growths`, on a depth axis)."""
    known: dict[str, Growth] = {}

    def leaf(name: str) -> Growth:
        if name in known:
            return known[name]
        if name in certificate.weights:
            if name not in scales:
                raise ValueError(f"no growth given for weight symbol {name}")
            spec = scales[name]
            return Growth("zero") if spec is None else Growth("open", why=spec) if isinstance(spec, str) else \
                power(spec.get(axis))
        if name.startswith(SPREAD):
            return power(0) if typical else Growth("infinite", why=f"premise {name} not stated")
        if name.startswith((FLOOR, "|")):
            return power(0)
        raise ValueError(f"no growth for symbol {name}")
    if depth:
        for stack in certificate.stacks.values():
            known.update(stack_growths(stack, axis, leaf))
    return leaf
