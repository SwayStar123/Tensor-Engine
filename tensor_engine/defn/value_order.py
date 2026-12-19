"""Finite values at two endpoints, and variation on one affine slice of a Defn.

An order of one requires the local noncancellation premise in ValueOrder.Law.
The all-input slice is for affinity only, not a simultaneous-change order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from numbers import Real

from .. import core
from ..errors import DerivationError
from . import term
from .memo import dependent, term_for
from .scalar import _list


@dataclass(frozen=True)
class Reply:
    zero: bool = False
    changes: bool = True
    affine: bool = False
    order: float | None = None
    reason: str | None = None

    def required(self, op):
        """Onset may not interpret a missing judgement as activity."""
        if self.reason:
            raise DerivationError(f"{op.output.name}: value order: {self.reason}")
        return self


def _extent(label):
    # Positive runtime extents are a domain premise; do not use a growing dimension's base.
    if isinstance(label.extent, int):
        return label.extent
    if label.dim is not None and label.dim.extent is not None:
        return label.dim.extent
    return 1


@dependent
def program(out):
    nodes = term.walk(out, auxiliary=True)
    offsets = {t: i for i, t in enumerate(nodes)}
    labels = {}

    def axis(label):
        return labels.setdefault(label, len(labels))

    def literal(tag, value):
        if not math.isfinite(value):
            return "unknown 0"
        return f"{tag} 0 {core._fraction(Fraction(value))}"

    def instruction(t):
        if isinstance(t, term.Input):
            return f"input 2 {t.index + 1} {int(t.one_hot)}"
        if isinstance(t, term.Param):
            return "param 1 0"   # the parameter port precedes input ports
        if isinstance(t, term.Const):
            if isinstance(t.value, Real):
                return literal("literal", t.value)
            if isinstance(t.value, term.FixedRead):
                return "fixed 0"
            if not callable(t.value):
                import torch
                return f"table 1 {int(torch.as_tensor(t.value, dtype=torch.float64).isfinite().all())}"
        if isinstance(t, term.Buf):
            return f"buffer 1 {int(t.moving)}"
        if isinstance(t, (term.Fac, term.Draw)):
            return "fixed 0"
        if isinstance(t, term.Pred):
            match t.pred:
                case ("<=", term.Label() as i, term.Label() as j):
                    return f"le 2 {axis(i)} {axis(j)}"
                case ("size", term.Label() as i):
                    return f"size 1 {_extent(i)}"
            return "fixed 0"
        if isinstance(t, term.Co):
            return f"co:{core._name(t.fn)} 0"
        if isinstance(t, term.Move):
            if isinstance(t.ix, term.Aff):
                return literal("window", t.ix.fill)
            return "cat 0" if isinstance(t.ix, term.Cat) else "move 0"
        if isinstance(t, term.Red):
            data = [*map(_extent, t.over)]
            if t.how == "prod":
                data = [*map(axis, t.over), t.groups, *data]
            return f"red:{core._name(t.how)} {_list(data)}"
        if isinstance(t, term.Ein):
            return "ein 0"
        if isinstance(t, term.Stop):
            return "stop 0"
        if isinstance(t, term.Fold):
            return "fold 0"
        return "unknown 0"

    return _list(f"{instruction(t)} {_list(offsets[x] for x in term.children(t, auxiliary=True))}" for t in nodes)


@dependent
def _read(out, ports, single):
    reply = core.ask(f"value.order {_list(ports)} {program(out)}")
    if reply == "_":
        return Reply(reason="unsupported finite-value program")
    zero, same, degree = reply.split()
    order = {"1": 1, "inf": math.inf, "?": None}[degree]
    return Reply(zero == "1", same == "0", not single and order is not None, order if single else None)


def read(primitive, op, z=(), pz=None, d=(), z1=(), dp=True, *, slot="all"):
    """slot=None selects the parameter. Missing step observations give no zero or constancy premise."""
    from ..primitives.base import visible_keys
    if not core.available():
        return Reply(reason=core.UNAVAILABLE.name)
    definition = term_for(primitive, op)
    if definition is None:
        return Reply(reason="no definition")
    n = len(op.inputs)
    single = slot != "all"
    active = None if slot in ("all", None) else op.inputs[slot]
    ports = [f"{int(bool(pz))} 0 {int(dp)} {int(slot is None)} _"]
    for x, before, after, moved in zip(op.inputs, z or [False] * n, z1 or [False] * n, d or [True] * n, strict=True):
        restriction = visible_keys(x)
        hidden = "_" if restriction is None else core._name(restriction.hidden)
        ports.append(f"{int(before)} {int(after)} {int(moved)} {int(not single or x is active)} {hidden}")
    return _read(definition.out, tuple(ports), single)
