"""A primitive's `Rescaling`, decided from its term by the verified core (`Core/Rescale.lean`) over the scalar program
(`defn.scalar`): degrees, ties, and the slots whose identity holds only where the divisor's floor is negligible."""
from __future__ import annotations

from fractions import Fraction

from .. import core
from ..activations import ACTIVATIONS
from ..assumptions import NORM_EPS_NEGLIGIBLE
from ..primitives import base
from . import term
from .memo import dependent
from .scalar import _encode, _function, _list


def _homogeneous(nodes) -> list[int]:
    """Nodes applying an activation positively homogeneous of degree one (`activations.SCALE_CLASSES`)."""
    return [j for j, t in enumerate(nodes) if isinstance(t, term.Co) and t.fn.partition("@")[0] in ACTIVATIONS
            and _function(t) != "?" and ACTIVATIONS[t.fn].scale == "homogeneous"]


def _pinned(op, defn):
    return base.rescaled(op, {})


@core.verified(_pinned)
def rescaling(op, defn) -> base.Rescaling:
    """The core's answer, every slot pinned where it derives none. A floor-bound divisor keeps its floor (pinning what
    it reads); otherwise the floor is erased and the slots it moves are stated (`NORM_EPS_NEGLIGIBLE`)."""
    return _rescaling(op, defn.out, not base.floor_bound(op))


@dependent
def _rescaling(op, out, erase):
    nodes, wire, _ = _encode(op, out, (), (), "exact")
    reply = iter(core.ask(f"scalar.rescale {int(erase)} {_list(_homogeneous(nodes))} {wire}").split())
    if next(reply) == "0":
        return base.rescaled(op, {})
    coordinates = [*range(len(op.inputs)), base.PARAM]

    def form():
        values = {s: Fraction(int(next(reply)), int(next(reply))) for s in coordinates}
        return {s: x for s, x in values.items() if x}

    degrees = form()
    ties = tuple(form() for _ in range(int(next(reply))))
    premises = [form() for _ in range(int(next(reply)))]
    present = base.slots(op)
    pinned = {s for t in ties for s in t if t == {s: 1}}
    return base.Rescaling({s: degrees.get(s, Fraction(0)) for s in present if s not in pinned},
                          tuple(t for t in ties if t),
                          {s: (NORM_EPS_NEGLIGIBLE,) for s in present if any(p.get(s) for p in premises)})
