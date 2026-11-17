"""Init moments of a matrix use reading its weight's own rows: a tied head on a stream holding its token's embedding.

A linear use T of a weight W, summing over a growing side of n entries, whose input carries W's own values
(`provenance.source`'s own key) from W's one use S in the other orientation (a lookup: y = W e_x) holds h = c y + z at
init: z uncorrelated with W's rows (a fresh matrix's output in the width limit), c deterministic, carried by the ops
between (`Primitive.own_gains`: sums and fixed multipliers add and scale it, a norm over a growing count divides it by
its input's RMS). Output i of T then reads c_i = c u_i times its own row (u: S's input) plus a remainder independent of
that row, so its mean square is `claims.LINEAR_INIT_COHERENT`'s E[y_i^2] at the entries' fourth moment, averaged over
the outputs at E[c_i^2] = c^2 ms(u) (ms(u) = 1/V for a one-hot over V); across positions the same identity read
bilinearly: the own part at u's correlation, the rest at h's.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .assumptions import Stated
from .claims import LINEAR_INIT_COHERENT
from .errors import DerivationError
from .graph import Graph, Op
from .init_law import ENTRY_KURTOSIS, InitLaw
from .param_geometry import is_lookup_input
from .position_cov import PositionCov
from .primitives import of
from .primitives.base import Passes, init_value, unknown_value, weight_std
from .primitives.linear import Linear, summed_side
from .provenance import OWN, InitProvenance, grows
from .roles import blocks, per_block_copy

OWN_ROW = Stated(
    "own-row readout",
    "a linear use whose input carries its weight's own rows from the weight's use in the other orientation (a tied "
    "head on a stream holding its token's embedding, `own_rows`): its input read as c times that use's output plus "
    "parts uncorrelated with the rows, c deterministic (exact in the width limit; a norm's spread and LayerNorm's "
    "centring are O(1/n)); its init mean square is `claims.LINEAR_INIT_COHERENT`'s, averaged over the outputs",
    consequence=("linear_init_coherent",))


@dataclass(frozen=True)
class OwnNumbers:
    """`primitives.base.OwnGains`'s algebra on coefficients at ``ctx``'s shape."""
    ctx: object
    one = 1.0

    def factor(self, op: Op) -> float:
        return self.ctx.factor(op)

    def param(self, op: Op) -> float:
        return init_value(op, self.ctx)

    def sign(self, gain: float) -> float:
        return math.copysign(1.0, gain)

    def blocks(self, op: Op) -> float:
        return 1.0      # the model runs each block, its writes adding one by one (`_missing` refuses per-block copies)

    def mul(self, *gains: float | None) -> float | None:
        return None if None in gains else math.prod(gains)

    def div(self, gain: float | None, by: float | None) -> float | None:
        return None if gain is None or by is None else gain / by if by else 0.0


@dataclass(frozen=True)
class OwnRow:
    """A use ``target`` whose input carries its weight's own values; ``source``: the weight's one use in the other
    orientation (None: not one); ``missing``: why its init moment has no rule (None: derived)."""
    target: Op
    source: Op | None
    missing: str | None = None

    def refusal(self) -> str:
        p = self.target.param.name
        return (f"{self.target.output.name}: its init moment reads {p}'s own rows, but {self.missing}: untie {p} for "
                "init predictions and unit scaling (the derived rules and the mup gauge's execution do not read it)")

    def moments(self, x: PositionCov, c: float, u: PositionCov, law: InitLaw, ctx) -> PositionCov:
        """The target's output covariance from its input's ``x``, that input's coefficient ``c`` on the source's output
        and the source's input's ``u``: the CLT part plus the own-row part, which follows u position by position (its
        mean square at the input's mean power is the mean over the positions)."""
        t, s = self.target, self.source
        sigma = weight_std(t, ctx)
        clt = of(t).predict(t, [x], ctx)
        if sigma == 0 or x.rms == 0 or u.rms == 0:
            return clt
        # E y^2 is affine in the input's power (`LINEAR_INIT_COHERENT`): the own part is the same at every position
        if len(set(u.power)) > 1:
            raise DerivationError(f"{t.output.name}: its own-row moment reads one power of its source's input, whose "
                                  "powers differ across positions")
        n = ctx.numel(summed_side(t))
        row = c * ctx.factor(s) * weight_std(s, ctx) / sigma     # the input's coefficient on the target's own row
        per_entry = u.rms ** 2 / ctx.numel(s.inputs[0].dims) if is_lookup_input(s.inputs[0]) else u.rms ** 2  # ms(u)
        own = row ** 2 * per_entry                                # E[c_i^2] over the outputs
        ms = LINEAR_INIT_COHERENT.evaluate(k=ctx.factor(t), c=math.sqrt(own), n=n, s=sigma,
                                           m4=ENTRY_KURTOSIS[law] * sigma ** 4, z=n * (x.rms ** 2 - own * sigma ** 2))
        return clt.plus(u, (ms - clt.rms ** 2) / u.rms ** 2)


def own_rows(graph: Graph, prov: InitProvenance) -> dict[str, OwnRow]:
    """Every linear use summing over a growing side whose input carries its weight's own values from an upstream use in
    the other orientation, by output name."""
    out = {}
    for t in graph.ops:
        p = t.param
        if t.kind != Linear.kind or p is None or not grows(summed_side(t)):
            continue
        key = p.name + OWN
        if key not in prov.parity[t.inputs[0].name]:
            continue
        sources = [o for o in Graph.upstream_ops(t.inputs)
                   if o.param is p and o.attrs.get("transpose") != t.attrs.get("transpose")]
        if sources:                     # a use in the same orientation meets no own row (E[W_ij W_ji] = 0)
            out[t.output.name] = OwnRow(t, sources[0] if len(sources) == 1 else None,
                                        _missing(graph, t, sources, key, prov))
    return out


def _missing(graph: Graph, t: Op, sources: list[Op], key: str, prov: InitProvenance) -> str | None:
    """Why the input's coefficient on the source's output has no rule: the ops carrying ``key`` between them without
    an own rule (a tensor even in ``key`` has coefficient exactly 0), no single source, or a use reading a per-block
    copy of the rows (`roles.per_block_copy`; stricter than `solve._own_component`: the model keys coefficients by op,
    not by layer, so earlier blocks' copies the stream carries would count as this block's)."""
    p = t.param
    if p.pretrained or p.group_dims or any(o.attrs.get("kernel") is not None for o in (t, *sources)):
        return f"{p.name} is pretrained, convolutional or grouped (its rows are not i.i.d. vectors)"
    stream_blocks = blocks(graph)
    uses = [t, *(o for o in Graph.upstream_ops(t.inputs) if o.param is p and key in prov.parity[o.output.name])]
    if copy := next((c for o in uses if (c := per_block_copy(graph, o, stream_blocks))), None):
        return f"{p.name} has a copy per block of stream {copy}"
    if len(sources) > 1:
        return f"{p.name} has {len(sources)} upstream uses in the other orientation, not one"
    (s,) = sources
    seen, todo = set(), [t.inputs[0]]
    while todo:
        x = todo.pop()
        if x is s.output or x.name in seen or key not in prov.parity[x.name]:
            continue
        seen.add(x.name)
        op = x.producer
        if op.param is p:
            return f"its input reads {p.name} again through {op.output.name}"
        rule = of(op).own_gains(op)
        if rule is None or rule.inexact:
            why = "has no own-component rule" if rule is None else f"has an exponent reading only: {rule.inexact}"
            return f"its input carries {s.output.name} through {op.kind} {op.output.name}, which {why}"
        read = Passes()
        rule.gains([read.one] * len(op.inputs), read.one, read)
        if read.read and (unknown := unknown_value(op)):
            return (f"its input carries {s.output.name} through {op.kind} {op.output.name}, whose {op.param.name} is "
                    f"a {unknown} at init (no known coefficient)")
        todo += op.inputs
    return None
