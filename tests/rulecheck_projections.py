"""Source specifications of the four derived RuleCheck inputs.

These fields are results of lower-level certificates, not general exemptions for the functions that
read them. Trace the certificate operands independently and charge any other lookup to the calling rule.
"""
from functools import partial
import contextlib
import sys

from tensor_engine import Mono, primitives
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.primitives import act, base, keymask


class CoverageError(AssertionError):
    """An observation failure is never an expected rule refusal."""


def _range(regime, env):
    op = env.op
    x, = op.inputs
    if ACTIVATIONS[op.attrs["fn"]].on_range is None:
        return False
    activation = ACTIVATIONS[op.attrs["fn"]]
    tail = base.entry_tail(x)
    if base.bounded(tail):
        return False
    if activation.nonpositive is not None and base.entry_ceiling(x) == base.NONPOSITIVE:
        return regime == act.NONPOSITIVE_RANGE
    return (regime == act.SUBGAUSSIAN_LAW and base.subgaussian(tail)
            and activation.subgaussian_claims is not None)


def _floor(env):
    op = env.op
    from tensor_engine.defn import laws, normalise, queries
    # The unpremised side, not the under-premises side of the upstream proof.
    bounds = [base._bases(t, None)[0] for t in op.inputs]
    rule = primitives.of(op)
    d = normalise.divisor_term(rule, op)
    if d is None:
        return False
    sizes = [Mono()] * len(bounds)
    if radial := laws.radial(d.out):
        moment = queries.eps_moment(radial, op, sizes, bounds) if rule.floored(op) else None
    else:
        moment = queries.composed_moment(d.out, op, sizes)
    if moment is None:
        return False
    _, ratio, side, *_ = moment
    return ratio >= 1 and side in (base.EXACT, base.AT_MOST)


def diagonal(op, assumptions):
    # A single blocking mask above a contraction of two views of the same source.
    from tensor_engine import overlap
    from tensor_engine.defn import term
    rule = primitives.of(op)
    scores, = rule.carried(op)
    maps = rule.index_map(op).inputs
    live = tuple(t for t, port in zip(op.inputs, maps, strict=True) if not port.detached)
    if live != (scores,):
        raise CoverageError("score port differs from the carried input")
    # Selection evidence is detached; each input occurrence outside a selection is live.
    # An index appearing in both roles cannot be certified by either one alone.
    pending = [(rule.defn(op).out, False)]
    seen, roles = set(), set()
    for node, detached in pending:
        if (id(node), detached) not in seen:
            seen.add((id(node), detached))
            if isinstance(node, term.Input):
                roles.add((node.index, detached))
            pending.extend((child, detached or isinstance(node, (term.Stop, term.Sel)))
                           for child in term.children(node))
    if roles != {(i, port.detached) for i, port in enumerate(maps)}:
        raise CoverageError("unbound mask port or role")
    pair = overlap.producer(overlap.through(scores), overlap.Role.QUERIES, overlap.Role.KEYS)
    if pair is None:
        return None
    contraction, *_ = pair
    a, b = contraction.inputs
    if (overlap.through(a) is overlap.through(b) and keymask.own_position(op) is False
            and assumptions is not None):
        return dict(assumptions.hidden_diagonals or ()).get(contraction.output.name)
    return None


FLAGS = {"subgaussian_input": partial(_range, act.SUBGAUSSIAN_LAW),
         "nonpositive_input": partial(_range, act.NONPOSITIVE_RANGE),
         "floor_bound": _floor}

@contextlib.contextmanager
def observe_bypasses(active, wrapper):
    """Catch rejected native dictionary operations even if the caller swallows their TypeError."""
    failures = []

    def raised(code, offset, exc):
        if active[0] is not None and isinstance(exc, (TypeError, AttributeError)) and wrapper.__name__ in str(exc):
            failures.append(exc)

    if hasattr(sys, "monitoring"):
        mon = sys.monitoring
        tool = next(i for i in range(6) if mon.get_tool(i) is None)
        mon.use_tool_id(tool, "rulecheck reads")
        try:
            mon.register_callback(tool, mon.events.RAISE, raised)
            mon.set_events(tool, mon.events.RAISE)
            yield failures
        finally:
            mon.set_events(tool, 0)
            mon.register_callback(tool, mon.events.RAISE, None)
            mon.free_tool_id(tool)
    else:
        def trace(frame, event, arg):
            if event == "exception":
                raised(frame.f_code, frame.f_lasti, arg[1])
            return trace
        old = sys.gettrace()
        try:
            sys.settrace(trace)
            yield failures
        finally:
            sys.settrace(old)
