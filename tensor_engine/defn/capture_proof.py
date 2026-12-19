"""Population evidence for one read or write. CP supplies the upstream ledger and scale observations."""
from __future__ import annotations

from dataclasses import dataclass

from .. import core
from ..assumptions import JOINT_CAPTURE_INDEPENDENCE, JointLaw, Stated
from ..capture import Law
from ..errors import DerivationError
from ..exponents import Scale
from . import alternating, fold, term
from .memo import dependent, term_for
from .reads import valued
from .scalar import _list

CONTEXTS = Stated(
    "finite joint capture contexts",
    "At every size on every ray, the local input environments and row addresses seen across the population "
    "(including all history entries and supplied leaves) come from a uniformly bounded number of templates.")
PAIR = Stated(
    "paired capture response",
    "At every size on every ray the finite population of executed rows admits a measure-preserving pairing. "
    "At all signal ports of the reported law, paired inputs are negatives for diffuse, or sum to twice one "
    "common reference input for mean. The two executions and the reference have identical layout and row "
    "address and agree on every listed multiplier. Total energy is positive. For mean the reference response "
    "is common, with average energy at most a uniform constant times its squared norm (no cancellation).")
SPREAD = Stated(
    "spread capture entries",
    "At every size on every ray the entries of the executed finite projection, after the last division with "
    "its actual epsilon, have positive total energy and lie in [b, K b] for a common b > 0 at that size and a uniform K.")
_EVIDENCE = {"unknown": (Law.UNKNOWN, ()), "frame": (Law.FRAME, (CONTEXTS,)),
             "mean": (Law.MEAN, (PAIR,)), "diffuse": (Law.DIFFUSE, (PAIR,)), "spread": (Law.MEAN, (SPREAD,))}


@dataclass(frozen=True)
class Value:
    law: Law
    uses: frozenset[int] = frozenset()
    stated: tuple[Stated, ...] = ()
    scale: Scale | None = None
    attained: bool = False
    gates: tuple[tuple[int, int], ...] = ()
    reason: str = ""

    def require(self):
        if self.law is Law.UNKNOWN:
            raise DerivationError(f"capture certificate required: {self.reason}")
        return self


def _decode(reply, count):
    try:
        tag, ports, gates = reply.split("|")
        law, premises = _EVIDENCE[tag]
        uses = frozenset(map(int, ports.split(","))) if ports else frozenset()
        held = tuple(tuple(map(int, pair.split(":"))) for pair in gates.split(",")) if gates else ()
        if uses == frozenset(range(count)) and all(len(p) == 2 and 0 <= p[1] < p[0] for p in held):
            return law, uses, premises, held
    except (ValueError, KeyError):
        pass
    raise core.CoreError("invalid capture evidence")


def _resource(t):
    if isinstance(t, term.Fac):
        return "factor"
    if isinstance(t, term.Red) and t.first is not None:
        return "first"
    if isinstance(t, term.Param) and t.differential is not None:
        return "differential"
    if isinstance(t, term.Buf) and t.moving:
        return "moving"
    return "_"


@dependent
def _program(op, definition):
    ids = {}
    wire, _ = valued(op, definition, "capture.law")
    nodes = term.walk(definition.out)
    return wire, _list(ids.setdefault(id(t), len(ids)) for t in op.inputs), _list(map(_resource, nodes))


def read(op, inputs: tuple[Value, ...], *, joint=JointLaw.UNKNOWN, factor: Scale | None = None,
         scale: Scale | None = None, attained=False, write=False, ask=core.ask) -> Value:
    """Scale and attainment are observations for this exact site, never inferred from its marginal laws."""
    from ..claims import SINKHORN_EXECUTED
    from ..primitives import of

    upstream = tuple(s for x in inputs for s in x.stated)

    def unknown(*extra):
        return Value(Law.UNKNOWN, frozenset(range(len(op.inputs))),
                     tuple(dict.fromkeys((*upstream, JOINT_CAPTURE_INDEPENDENCE, *SINKHORN_EXECUTED.rests, *extra))),
                     reason=extra[0].name if extra else "unsupported population law")

    if not core.available():
        return unknown(core.UNAVAILABLE)
    primitive = of(op)
    definition = term_for(primitive, op)
    if definition is None:
        return unknown()
    projection = alternating.read(primitive, op)
    scope = fold.update(primitive, op) if write else None
    if write and scope is None:
        return unknown()
    wire, identities, resources = _program(op, definition)
    request = " ".join((wire, _list(x.law.value for x in inputs), identities,
                        str(int(joint is JointLaw.INDEPENDENT)), str(int(projection is not None)),
                        str(int(factor is not None)), resources,
                        "0" if scope is None else f"1 {_list(scope.subjects)} {_list(scope.coefficients)}"))
    law, uses, premises, gates = _decode(ask(request), len(op.inputs))
    if law is Law.UNKNOWN:
        return unknown()
    independent = (JOINT_CAPTURE_INDEPENDENCE,) if joint is JointLaw.INDEPENDENT else ()
    rests = SINKHORN_EXECUTED.rests if projection else ()
    held = ()
    if PAIR in premises and gates:
        site = "write" if write else "output"
        held = (Stated(f"capture coupling at {op.output.name} ({site})",
                       f"Follow the {site} signal paths, holding these product:multiplier Defn node pairs "
                       f"fixed within each population pair: {gates}."),)
    stated = tuple(dict.fromkeys((*upstream, *independent, *rests, *premises, *held)))
    return Value(law, uses, stated, scale, attained, gates)
