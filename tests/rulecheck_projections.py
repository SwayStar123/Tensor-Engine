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


def _source_bases(op, inputs):
    """The pair of unconditional and lower-bound readings at an upstream proof node.

    The flag can use only the former. Account for the extra operands used to construct
    the latter (including the leave-one-premise-out checks), without calling _bases.
    """
    def evaluate(values):
        reading = primitives.of(op).base_value(op, values, None)
        if reading is not None:
            return reading.scaled(abs(op.attrs.get("base_factor", 1.0)))
        return None

    def lower(value):
        return value.premised() if value is not None else None

    plain = [p for p, _ in inputs]
    premises = [q for _, q in inputs]
    result = evaluate(plain)
    unconditioned = None if result is None or result.side == base.PREMISED else result
    bound = lower(result)
    if plain == premises or bound is not None and bound.side in (base.EXACT, base.AT_LEAST):
        return unconditioned, bound

    candidate = lower(evaluate(premises))
    if candidate is None or candidate.side not in (base.EXACT, base.AT_LEAST):
        return unconditioned, bound
    for i, original in enumerate(plain):
        if premises[i] != original:
            trial = premises.copy()
            trial[i] = original
            without = lower(evaluate(trial))
            if (without is not None and without._replace(premises=frozenset())
                    == candidate._replace(premises=frozenset())):
                premises = trial
    needed = frozenset().union(*(value.premises for value, (_, q) in zip(premises, inputs)
                                 if value is not None and value is q))
    return unconditioned, candidate._replace(premises=candidate.premises | needed)


def _unpremised(t, cache):
    """Independent post-order fold over the certificate inputs."""
    stack = [(t, False)]
    while stack:
        x, returning = stack.pop()
        if x in cache:
            continue
        op = x.producer
        if op is None:
            value = base._input_base(x)
            cache[x] = value, value
        elif returning:
            cache[x] = _source_bases(op, [cache[y] for y in op.inputs])
        else:
            stack.append((x, True))
            stack.extend((y, False) for y in op.inputs if y not in cache)
    return cache[t][0]


def _floor(env):
    op = env.op
    from tensor_engine.defn import laws, normalise, queries
    # The unpremised side, not the under-premises side of the upstream proof.
    cache = {}
    bounds = [_unpremised(t, cache) for t in op.inputs]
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

    from tensor_engine.attributes import Attributes
    storage = {method.__code__ for method in vars(Attributes).values() if hasattr(method, "__code__")}

    def native(code, offset, fn, receiver):
        if type(receiver) is Attributes and active[0] is not None and code not in storage:
            if getattr(fn, "__objclass__", None) is dict:
                failures.append(CoverageError(("native storage bypass", fn)))

    if hasattr(sys, "monitoring"):
        mon = sys.monitoring
        tool = next((i for i in range(6) if mon.get_tool(i) is None), None)
        if tool is None:
            raise CoverageError("no monitoring tool available for the storage audit")
        mon.use_tool_id(tool, "rulecheck reads")
        try:
            mon.register_callback(tool, mon.events.RAISE, raised)
            mon.register_callback(tool, mon.events.CALL, native)
            mon.set_events(tool, mon.events.RAISE | mon.events.CALL)
            yield failures
        finally:
            mon.set_events(tool, 0)
            mon.register_callback(tool, mon.events.RAISE, None)
            mon.register_callback(tool, mon.events.CALL, None)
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
