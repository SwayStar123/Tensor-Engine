"""Affine scans: a transition certificate, then separate write and read equations."""
from dataclasses import dataclass, replace
from functools import reduce
from typing import NamedTuple

from .. import claims as claim_registry, coordinates, core
from ..errors import DerivationError
from ..exponents import ONE
from ..graph import Op, Tensor, total_size
from ..primitives.base import backward_cuts, kept_inputs, read_through, upstream_fact
from ..assumptions import ACTIVATION_ALIGNMENT, CONTRACTION_PREMISE, EFFECTIVE_MEMORY, Decided, Decision, Stated
from ..primitives.delta_rule import (SPAN, HORIZON,
                                     UNCORRELATED_SCORES, FIRST_ORDER_CHANGE, INTEGRABLE_READ, GRADIENT_INDEPENDENCE,
                                     TRAINED_MEMORY)
from ..rulelang import (COHERENT_AVERAGE, G, NOTHING, ONE_, Bound, ByPort, Cat, Claim, Do, Each, Else, Expr, Flag, If,
                        Item, Let, Need, Or, Port, Ref, Regime, Require, Str, Sub, Sum, Term, Under,
                        activation_gain, aligned_gain, claim, present, present_, str_eq)
from . import evidence, term
from .memo import dependent, fact, scope, term_for
from .program import Reading, dims, require
from .rules import JointCapture, Transfer


@dataclass(frozen=True)
class Transition:
    """The ports of the unroll theorem, in theorem order, and its checked representative."""
    equation: term.Rec
    erase: bool
    probe: term.Slot
    key: term.Slot
    value: term.Slot
    strength: term.Slot | None
    decay: term.Slot | None

    @property
    def per(self):
        if self.decay is not None:
            return "channel" if self.decay.labels == self.equation.state.labels[:-1] else "head"

    def index(self, slot):
        if slot is not None:
            return self.equation.args[self.equation.at.index(slot)].index

    def bind(self, xs):
        return {slot: xs[x.index] for slot, x in zip(self.equation.at, self.equation.args, strict=True)}


def _layout(t):
    if (t.reverse or not t.args or len(t.args) != len(t.at) or len(t.labels) < 2
            or t.labels[0] != term.B or t.labels[1].sort != term.POSITION
            or not all(type(a) is term.Slot for a in (t.state, *t.at))
            or len(set((t.state, *t.at))) != len(t.at) + 1):
        return False
    return (set(t.next.labels) == set(t.state.labels) and t.labels == (*t.labels[:2], *t.out.labels[1:])
            and all(x.labels and x.labels[0] == term.B and len(set(x.labels)) == len(x.labels)
                    and all(not l.packed and (l.sort in (term.BATCH, term.POSITION) or l.sort == term.FEATURE and l.dim is not None)
                            for l in x.labels[1:])
                    for x in (t.state, *t.at, t.out))
            and all(a.labels == (*t.labels[:2], *at.labels[1:]) for a, at in zip(t.args, t.at)))


def _equations(t, following, read):
    """Check both equations for arbitrary incoming state and independent at-position ports.
    TermEval's arithmetic has no binders: open the scope once with fresh, distinct inputs."""
    from .canonical import rebuild
    from .correspondence import labelled
    from .reads import valued
    slots = (t.state, *t.at)
    ports = {x: term.Input(x.labels, i) for i, x in enumerate(slots)}
    inputs = tuple(Tensor(str(i), dims(x)) for i, x in enumerate(slots))
    axes = dict.fromkeys(l for x in slots for l in x.labels)
    for root in (t.next, t.out, following, read):
        for x in term.walk(root):
            if x in ports:
                continue
            if (type(x) not in (term.Co, term.Ein, term.Red) or not labelled(x)
                    or isinstance(x, term.Co) and x.attr is not None
                    or isinstance(x, term.Red) and x.first is not None
                    or any(l not in axes for l in x.labels)):
                return False
            ports[x] = rebuild(x, ports)

    if not core.available():
        # Exact equations suffice for inspecting the existing primitive's stated premises, never for define.
        from .correspondence import agrees
        args = tuple(Reading(ports[x]) for x in slots)
        return all(agrees(Reading(ports[a], args), ports[b], Op("", inputs, Tensor("", dims(a))))
                   for a, b in ((t.next, following), (t.out, read)))

    def wire(x):
        op = Op("", inputs, Tensor("", dims(x)))
        return valued(op, term.Defn(x), "", axes=axes)[0]

    def state(x):
        # The Rec interpreter aligns the next state by label, even when the outer product was reversed.
        if t.next.labels != t.state.labels:
            return term.ein(t.state.labels, ports[x], term.Const((), 1))
        return ports[x]

    try:
        return (core.equivalent(wire(state(t.next)), wire(state(following)))
                and core.equivalent(wire(ports[t.out]), wire(ports[read])))
    except (core.CoreError, DerivationError):
        return False


@fact
def rank_one(t) -> Transition | None:
    """Propose roles from free axes and incidence. Only the two equations license DELTA_RULE_UNROLL."""
    if (not _layout(t) or len(t.state.labels) < 3
            or any(l.sort != term.FEATURE for l in t.state.labels[-2:])):
        return None
    lead = t.state.labels[:-2]
    rows, columns = t.state.labels[:-1], (*lead, t.state.labels[-1])
    if t.out.labels != columns:
        return None
    # The probe carries the contracted row axis into the read, never the state update.
    ports = set(t.at)
    update = set(term.walk(t.next))
    probes = [a for a in term.walk(t.out) if a in ports and a not in update and a.labels == rows]
    values = [a for a in t.at if a.labels == columns]
    if len(probes) != 1 or len(values) != 1:
        return None
    q, v = probes[0], values[0]
    others = [a for a in t.at if a not in (q, v)]
    if len(others) > 3 or any(a.labels not in (lead, rows) for a in others):
        return None
    # A pointwise product with the state may feed a contraction, not a decay.
    # Try the bounded set of axis-compatible bindings; only the equations decide.
    args = dict(zip(t.at, t.args))
    for decay in (None, *others):
        keys = [a for a in others if a is not decay and a.labels == rows]
        gates = [a for a in others if a is not decay and a.labels == lead]
        if len(keys) != 1 or len(gates) > 1:
            continue
        k, = keys
        order = (q, k, v, *gates) if decay is None else (q, k, v, *gates, decay)
        z = t.state if decay is None else term.co("mul", decay, t.state)
        w = term.co("mul", gates[0], k) if gates else k
        for erase in (False, True):
            base = term.co("sub", z, term.co("mul", w, term.ein(columns, k, z))) if erase else z
            y = term.co("add", base, term.co("mul", w, v))
            read = term.ein(columns, q, y)
            if _equations(t, y, read):
                eq = replace(t, at=order, args=tuple(args[x] for x in order), next=y, out=read)
                return Transition(eq, erase, q, k, v, next(iter(gates), None), decay)
    return None


def physical_axes(rec, xs):
    """Match the equation's external ports in storage order, before using any fibre evidence."""
    for arg in rec.args:
        if not isinstance(arg, term.Input) or not 0 <= arg.index < len(xs):
            return False
        x = xs[arg.index]
        features = tuple(l for l in arg.labels if l.sort == term.FEATURE)
        if tuple(l.dim for l in features) != x.dims:
            return False
        for layout in (x.physical_layout, x.placement):
            if layout is None:
                continue
            if len(layout) != len(arg.labels):
                return False
            try:
                axes = term.bind_axes(layout, x.dims, features)
            except ValueError:
                return False
            if any(a.sort != b.sort or a.dim != b.dim or a.packed or b.packed
                   for a, b in zip(axes, arg.labels, strict=True)):
                return False
    return True


def fixed_trace_length(xs, counts):
    """If no port carries an extent, execution may enforce the trace's unique fixed count."""
    if counts is None or any(x.physical_layout is not None for x in xs):
        return None
    sizes = set(counts.position_extents.values())
    if len(sizes) == 1:
        (n, scale), = sizes
        if scale == ONE:
            return n


def position_span(t, xs, counts):
    """Only a common attained physical count licenses the graph's sequence horizon."""
    from ..counts import CountAnalysis
    analysis = CountAnalysis(counts)
    span = None
    for arg, x in zip(t.args, xs, strict=True):
        layout = x.physical_layout
        axis = arg.labels.index(t.labels[1])
        # A trace can place an axis without recording its extent. Execution checks
        # exact length equality, so another argument can supply its count.
        if layout is None and x.placement is not None and len(x.placement) == len(arg.labels):
            continue
        if layout is None or len(layout) != len(arg.labels):
            return None
        powers = analysis.positive(layout[axis])
        if not powers or reduce(core.scale_max, powers) != counts.seq:
            return None
        span = counts.seq
    if span is None and counts.seq == ONE and fixed_trace_length(xs, counts) is not None:
        return ONE
    return span


def certified_memory(t, xs, counts, decay=None):
    """Match the readout's RMS gains to T4.1's two MS powers. Erasure alone never shortens L."""
    ports = tuple(term.Input(a.labels, i) for i, a in enumerate(t.args))
    require(physical_axes(replace(t, args=ports), xs), t, "the physical operand axes of the recurrence")
    op = Op("", xs, Tensor("", dims(t)), counts=counts)
    radius = core.transition_radius(op, term.Defn(replace(t, args=ports)))
    require(radius is not None, t, "a certified non-expansive affine transition")
    gap = decay is not None and contraction_certificate(decay) is not None
    # Real arithmetic alone cannot establish a gap after rounding.
    span = position_span(t, xs, counts)
    require(span is not None, t, "a common executed position extent matching the sequence")
    length = ONE if gap else span
    # TRANSITION_PROPAGATION for aligned writes, TRANSITION_ENERGY under its own cross term.
    coherent, = claim_registry.TRANSITION_PROPAGATION.exponent(write=ONE, length=length)
    powers = claim_registry.TRANSITION_MEMORY.exponent(write=ONE, length=length)
    memory = length if t.memory is None else t.memory
    gains = claim_registry.DELTA_RULE_READOUT_MOMENT.exponent(size=memory, weight=ONE, value=ONE)
    # Refuse inconsistent gain readings; neither upper bound proves tightness.
    require(coherent == gains[0] and powers == [2 * gain for gain in gains], t,
            "a certified horizon for the declared transition memory")
    return length


@dataclass(frozen=True, eq=False, kw_only=True)
class _Unrolled(Reading):
    """Compare the local kernel to the checked unroll, keeping the Rec as the port of any consumer."""
    representative: term.Term

    def local_inputs(self):
        # The builder consumes theorem order. A bound equation can project from a permutation.
        ports = {a.node.index: a for a in self.operands if isinstance(a.node, term.Input)}
        if set(ports) != set(range(len(self.operands))):
            return ()
        return tuple(ports[i] for i in range(len(ports)))

    def corresponds(self, actual, op):
        from .correspondence import agrees
        return agrees(replace(self, original=self.representative), actual, op)


def _prefix(source, t, visit):
    require(_layout(t) and len(t.at) == 1 and t.at[0].labels == t.state.labels == t.out.labels,
            t, "a write and read law for this transition")
    u, = t.at
    y = term.co("add", t.state, u)
    require(_equations(t, y, y), t, "a write and read law for this transition")

    def build(g, name, factor, x):
        require(certified_memory(t, (x,), g.counts) == ONE, t, "a fixed prefix memory")
        require(x.physical_layout is not None, t, "a verified physical layout for the prefix axis")
        return g.scan(x, name, "sum", 1)

    # From zero, the additive recurrence reads exactly the lower triangular sum.
    x, = t.args
    position = x.labels[1]
    row = term.Label(position.name + "/prefix", term.POSITION)
    mask = term.pred(("<=", position, row))
    selected = term.Co((term.B, row, *x.labels[1:]), "where", (mask, x, term.Const((), 0.)))
    prefix = term.red("sum", (position,), selected, axes=(1,))
    return _Unrolled(source, (visit(x),), build, representative=prefix)


def _lift(t):
    """Commute pointwise maps with slicing at a position. Leave the state slot bound."""
    from .canonical import rebuild
    if not _layout(t):
        return t
    lifted = dict(zip(t.at, t.args))
    nodes = term.walk(t.next) + term.walk(t.out)
    for x in nodes:
        if (type(x) is term.Co and len(x.args) == 1 and x.args[0] in lifted
                and x.labels == x.args[0].labels and x.attr is None):
            lifted[x] = term.co(x.fn, lifted[x.args[0]])
    if len(lifted) == len(t.at) or not set(t.at) <= set(nodes):
        return t
    ports, body = {}, {}
    for x in nodes:
        if x not in lifted and x not in body:
            for a in x.operands:
                if a in lifted and a not in body:
                    body[a] = term.Slot(a.labels)
                    ports[body[a]] = lifted[a]
            body[x] = rebuild(x, body)
    if t.next not in body or t.out not in body:
        return t
    return replace(t, next=body[t.next], out=body[t.out], at=tuple(ports), args=tuple(ports.values()))


def reading(t, visit):
    from ..primitives import of
    from .program import unroll as emit
    from .rules import summary
    require(core.available() and not t.reverse, t, "the verified forward transition certificate")
    step = _lift(t)
    transition = rank_one(step)
    if transition is None:
        return _prefix(t, step, visit)
    eq = transition.equation
    operands = tuple(map(visit, eq.args))

    def domain(op):
        # Compare with the registered kernel's own equations, not a second attribute decoder.
        p = of(op)
        declared = type(p).defn(p, op)
        local = cell.local_inputs()
        if (declared is None or len(local) != len(op.inputs)
                or not replace(cell, operands=local).corresponds(declared.out, op)):
            return False
        from ..rulelang.semantics import quantity
        # Compare the projections themselves, independently of any diagnostic input names.
        actual = rank_one(declared.out)
        if actual is None or any(transition.index(get(transition)) != actual.index(get(actual))
                                 for get in _PROJECTIONS):
            return False
        if actual.erase != transition.erase or actual.per != transition.per:
            return False
        try:
            span, memory = quantity(SPAN, op), quantity(MEMORY, op)
            if op.counts is not None and position_span(eq, tuple(op.inputs[a.index] for a in eq.args), op.counts) != span:
                return False
            return eq.labels[1].count == span and eq.memory in (span, memory) and declared.coherence == memory
        except KeyError:
            return False

    cell = _Unrolled(t, operands, emit(step, transition), summary(unroll, 0), representative=eq, domain=domain)
    return cell


@dependent
def _bound(op):
    from ..primitives import of
    rec = term_for(of(op), op).out
    require(physical_axes(rec, op.inputs), rec, "the physical operand axes of the recurrence")
    return require_transition(rec)


class _Roles(NamedTuple):
    probe: Port
    key: Port
    value: Port
    strength: Port
    decay: Port


def _port(role, project):
    def index(op):
        transition = _bound(op)
        return transition.index(project(transition))
    return Port(role, index)


_PROJECTIONS = (lambda t: t.probe, lambda t: t.key, lambda t: t.value, lambda t: t.strength, lambda t: t.decay)
PORTS = _Roles(*(_port(i, project) for i, project in enumerate(_PROJECTIONS)))
ERASE = Bound(0, lambda op: _bound(op).erase)
CHANNEL_DECAY = Bound(1, lambda op: _bound(op).per == "channel")


def _slot(port: Port) -> Need:
    return Need(Item("input", port), f"missing equation port {port.role}")


QUERY, KEY, VALUE = _slot(PORTS.probe), _slot(PORTS.key), _slot(PORTS.value)
WRITE = Else(Item("input", PORTS.strength), ONE_)           # beta, or 1 for an op without one
KEY_SIZE, VALUE_SIZE = Item("feature_size", PORTS.probe), Item("feature_size", PORTS.value)
MEMORY = Need(HORIZON, "attrs[memory]")
# the memory's sum (claims.DELTA_RULE_READOUT_MOMENT at weight and value 1): its count aligned, its root independent
MOMENT = claim("DELTA_RULE_READOUT_MOMENT", size=MEMORY, weight=ONE_, value=ONE_)


def _memory_gain(how) -> If:
    """The memory's sum at coherence ``how``; aligned, over a growing memory, under `TRAINED_MEMORY`."""
    return If(str_eq(how, "aligned"), Under((TRAINED_MEMORY,), Term(MOMENT, 0, 2), over=MEMORY), Term(MOMENT, 1, 2))


def _contraction(beta: Expr, k: Expr) -> Require:
    return Require(present("DELTA_RULE_CONTRACTION", beta=beta, k=k, size=KEY_SIZE),
                   "{name}: beta ||k||^2 = O(1) keeps the delta rule's transition a contraction "
                   "(claims.DELTA_RULE_CONTRACTION)")


# the erasure beta ||k||^2 reads the write strength and the key's length against O(1), not saturating (`_contraction`
# bounds their product): either vanishing makes the erasure vanish, so each is a nondegeneracy desideratum
# (`EFFECTIVE_MEMORY`). ||k|| = entry scale x dk^(1/2), the root of an aligned sum of dk squares, written with the
# independent sum's gain, whose literal is dk^(1/2).
# The key is a divisor: `KEY_STEP` reads its forward scale negatively.
ERASURE = Do(Regime(PORTS.key, "key length", False, aligned_gain(KEY_SIZE, "independent"), divisor=True, desideratum=True),
             If(present_(Item("input", PORTS.strength)), Regime(PORTS.strength, "write strength", False, desideratum=True), NOTHING))


def _self_contraction(op):
    tr, inputs = binding(op)
    return inputs[tr.probe] is inputs[tr.key]


COHERENT = Or(Bound(2, _self_contraction), Flag("init_coherent"))
FORWARD = Do(
    If(present_(Item("input", PORTS.decay)), Regime(PORTS.decay, "decay"), NOTHING),
    Do(If(ERASE, Do(ERASURE, _contraction(WRITE, KEY)), NOTHING),
       claim("DELTA_RULE_UNROLL", beta=WRITE, q=QUERY, k=KEY, v=VALUE,
             key_sum=If(COHERENT, aligned_gain(KEY_SIZE, "aligned"), aligned_gain(KEY_SIZE, "independent")),
             # the memory sum: CLT at init, the Cauchy-Schwarz bound where scores and values meet
             # (`rules.average_coherence`)
             memory_sum=If(COHERENT_AVERAGE, Term(MOMENT, 0, 2),
                           Under(claim_registry.TRANSITION_ENERGY.rests, Term(MOMENT, 1, 2), over=MEMORY)))))


def _change(port: Port) -> Item:
    return Item("change", port)


def _unroll(**changed) -> Claim:
    """The read's product with one input's change in place of its value (no such change: no term)."""
    args = dict(beta=WRITE, q=QUERY, k=KEY, v=VALUE, key_sum=Ref("key"), memory_sum=Ref("memory"))
    return present("DELTA_RULE_UNROLL", **{**args, **changed})


# first order in the inputs' changes, learned ones aligned with what the sums read; the state's scale is memory x write
STATE = Term(claim("DELTA_RULE_STATE_BOUND", memory=Ref("memory"), write=Sum(WRITE, KEY, VALUE)), 0, 1)
# the trained transition stays a contraction: (beta + dbeta) ||k + dk||^2 = O(1) term by term (the forward's at init)
TRAINED_CONTRACTION = Do(_contraction(WRITE, _change(PORTS.key)),
                         Do(_contraction(_change(PORTS.strength), KEY), _contraction(_change(PORTS.strength), _change(PORTS.key))))
# the erasing key moves by at most its own scale: `FIRST_ORDER_CHANGE`'s premise (the key a divisor: `ERASURE`). Only
# the erasure is nonlinear in k (beta k k^T in every transition), so only there does dk > k leave the first-order
# reading
KEY_STEP = Require(Sub(_change(PORTS.key), KEY), "{name}: the delta rule's erasing key changes by at most its own scale")
CHANGE = Let("key", activation_gain(KEY_SIZE),
            Let("memory", Under((ACTIVATION_ALIGNMENT,), _memory_gain(Str("activation_alignment")), over=MEMORY),
                Let("state", STATE, Cat(
                    _unroll(q=_change(PORTS.probe)), _unroll(k=_change(PORTS.key)),
                    _unroll(v=_change(PORTS.value)), _unroll(beta=_change(PORTS.strength)),
                    # a decay change rescales the state at each step, summed over the memory and read by q
                    Sum(QUERY, Ref("key"), Ref("memory"), _change(PORTS.decay), Ref("state")),
                    # the erasure beta k (k . S) changes with k (either factor) and with beta
                    If(ERASE, Cat(
                        Sum(QUERY, Ref("key"), Ref("memory"), _change(PORTS.key), WRITE, KEY, Ref("key"), Ref("state")),
                        Sum(QUERY, Ref("key"), Ref("memory"), _change(PORTS.strength), KEY, KEY, Ref("key"), Ref("state"))),
                        NOTHING)))))
DELTA = Do(If(ERASE, Do(KEY_STEP, TRAINED_CONTRACTION), NOTHING), CHANGE)


# the count of each sum a gradient claim's argument reads
SUMMED = dict(key_sum=KEY_SIZE, value_sum=VALUE_SIZE, memory_sum=MEMORY, channel_sum=If(CHANNEL_DECAY, ONE_, KEY_SIZE))


def _summed(name: str, paths: int) -> Expr:
    """The count the first ``paths`` terms of gradient claim ``name`` sum over: a product of counts grows iff one of
    them does."""
    terms = getattr(claim_registry, name).terms[:paths]
    read = [SUMMED[s] for s in SUMMED if any(arg == s and coef for term in terms for arg, coef in term)]
    return Sum(*read) if read else ONE_


def _gradient(name: str, **args) -> Under:
    """A gradient's claim, read under the scan's gradient independence (CLT at init, aligned in training)."""
    return Under((GRADIENT_INDEPENDENCE,), claim(name, **args), _summed(name, 1))


def _paths(name: str, **args) -> Under:
    """A gradient's write path, and its erasure path when the op erases."""
    return Under((GRADIENT_INDEPENDENCE,), Let("paths", claim(name, **args),
                                               Cat(Term(Ref("paths"), 0, 2),
                                                   If(ERASE, Term(Ref("paths"), 1, 2), NOTHING))),
                 If(ERASE, _summed(name, 2), _summed(name, 1)))


_GRADIENT = dict(beta=WRITE, q=QUERY, k=KEY, v=VALUE, g=G, key_sum=Ref("key"), value_sum=Ref("value"),
                 memory_sum=Ref("memory"))
# q and k one tensor (or coherent at init): the key sum is aligned at every gradient scale, as in the forward (the
# score of a position's own key is |k|^2, claims.DELTA_RULE_SELF_READ)
GRADIENT = Let("key", If(COHERENT, aligned_gain(KEY_SIZE, "aligned"),
                         aligned_gain(KEY_SIZE, Str("gradient_coherence"))),
               Let("value", aligned_gain(VALUE_SIZE, Str("gradient_coherence")),
                   Let("memory", _memory_gain(Str("gradient_coherence")),
                       ByPort((
                           (PORTS.probe, _gradient("DELTA_RULE_BACKWARD_QUERY", **_GRADIENT)),
                           (PORTS.key, _paths("DELTA_RULE_BACKWARD_KEY", **_GRADIENT)),
                           (PORTS.value, _gradient("DELTA_RULE_BACKWARD_VALUE", **_GRADIENT)),
                           (PORTS.strength, _paths("DELTA_RULE_BACKWARD_BETA", **_GRADIENT)),
                           (PORTS.decay, _paths("DELTA_RULE_BACKWARD_DECAY", **_GRADIENT,
                                                channel_sum=If(CHANNEL_DECAY, ONE_, Ref("key")))))))))


def require_transition(rec):
    transition = rank_one(rec)
    require(transition, rec, "the rank-one write and bilinear read equations")
    return transition


def binding(op):
    transition = _bound(op)
    return transition, transition.bind(op.inputs)


def memory_certificate(rec, xs):
    """Only a certified gap shortens memory. The full span still reads the erasure certificate."""
    transition = rank_one(rec)
    if transition is None or not physical_axes(rec, xs):
        return None
    inputs = transition.bind(xs)
    safe = not transition.erase or erasure_contracts(inputs[transition.key], inputs.get(transition.strength))
    if safe and transition.decay is not None:
        return contraction_certificate(inputs[transition.decay])


def _other_sources(inputs, slot):
    from ..solve import upstream_params
    return upstream_params([t for name, t in inputs.items() if name != slot])

def gate_laws(op) -> dict:
    """The gates whose per-channel law the init energy reads (the decay; with erasure the write strength, whose energy
    is then nonlinear in it), each its `channel_law`; None where not derived or not independent of the other inputs'
    laws: its chain shares a parameter with another slot other than a widening map before its last (whose O(1 / n)
    correlation `NORM_LIMIT` drops)."""
    from ..channel_law import channel_law
    transition, inputs = binding(op)
    out = {}
    gates = (transition.decay, transition.strength) if transition.erase else (transition.decay,)
    for slot in gates:
        if slot is not None:
            law = channel_law(inputs[slot])
            if law is not None and not law.directional:
                others = _other_sources(inputs, slot)
                last = () if law.last is None else (law.last,)
                if evidence.proves("gate", *evidence.supports(law.params, law.grown, last, others)):
                    out[transition.index(slot)] = law
                    continue
            out[transition.index(slot)] = None
    return out


def independent_inputs(inputs, key) -> bool:
    """Check all slot supports, including dense origins and every shared parameter.
    Widening alone does not make two readings of the same draw independent."""
    from ..channel_law import channel_law
    laws = {slot: channel_law(t) for slot, t in inputs.items()}
    if None in laws.values():
        return False
    groups = [((t, "tensor"), (laws[slot].origin, "source"),
               *((p, "parameter") for p in laws[slot].params)) for slot, t in inputs.items()]
    fans = [evidence.powers(total_size(ds)) for ds in laws[key].fan_ins]
    return evidence.proves("scan", evidence.sequence(evidence.supports(*groups)), evidence.sequence(fans))


def _kept_path(tensor: Tensor) -> tuple[list[tuple], Tensor]:
    """The (producer, held input) pairs from ``tensor`` up its first held inputs (`kept_inputs`), and the tensor held."""
    path = []
    while tensor.producer is not None and (kept := kept_inputs(tensor.producer)):
        path.append((tensor.producer, kept[0]))
        tensor = tensor.producer.inputs[kept[0]]
    return path, tensor


def held(tensor: Tensor) -> tuple[Tensor, tuple, bool] | None:
    """The tensor whose values ``tensor`` holds, followed up value-preserving primitive rules, the root coordinate each
    of its feature coordinates holds (`coordinates`, composed from the rules' exact index maps), and whether the loss
    gradient passes back along the path (each op's `backward_zero`: an exact map's transpose, or cut); None where a rule
    on the path has no exact map (not guessed)."""
    from ..primitives import of
    path, tensor = _kept_path(tensor)
    held, passes = coordinates.source(tensor.name, tensor.dims), True
    for op, index in reversed(path):
        if (held := of(op).held_coordinates(op, held)) is None:
            return None
        zero, _ = backward_cuts(op)
        passes = passes and not zero[index]
    return tensor, held, passes


def unit_premises(k: Tensor) -> tuple[Stated, ...] | None:
    """What a key's unit L2 norm over its last axis rests on (none: exactly); None unless that axis holds exactly a
    unit-L2 root's normalised axes (`Primitive.unit_l2_over`, followed up exact maps)."""
    from ..primitives import of
    root_read = held(k)
    if root_read is None or root_read[0].producer is None:
        return None
    root, coords, _ = root_read
    unit = of(root.producer).unit_l2_over(root.producer)
    if unit is None:
        return None
    axes = range(len(root.dims) - len(unit[0]), len(root.dims))
    if not coordinates.covers(coords[-1], tuple(coordinates.Root(root.name, a) for a in axes)):
        return None
    read_through((*(producer for producer, _ in _kept_path(k)[0]), root.producer))
    return unit[1]


@dependent
def transition_source(x):
    """Use a held producer only in the same verified coordinate frame."""
    frame = held(x)
    if frame is not None:
        root, axes, _ = frame
        if x.dims == root.dims and axes == coordinates.source(root.name, root.dims):
            return root
    return x


def erasure_contracts(key, strength):
    with scope():
        evidence_path = _erasure_evidence(key, strength)
    if evidence_path is None:
        return False
    read_through(evidence_path)
    return True


@dependent
def _erasure_evidence(key, strength):
    """Test the isolated erasure, never a composition with a shrinking diagonal.
    On a nonzero k the eigenvalue is 1 − β‖k‖². At k=0 the sign needs separate evidence."""
    xs = (key,) if strength is None else (key, strength)
    lead = term.leading(key)[2:]
    args = tuple(term.Input((term.B, term.P, *lead, *term.features(x.dims)), i) for i, x in enumerate(xs))

    def step(state, k, *gates):
        w = term.co("mul", gates[0], k) if gates else k
        y = term.co("sub", state, term.co("mul", w, term.ein(k.labels[:-1], k, state)))
        return y, y

    k, *gates = args
    rec = term.recurrence(args, (term.B, *k.labels[2:]), k.labels, ONE, step, "erasure")
    request = (k.index, gates[0].index if gates else None)
    if core.transition_radius(Op("", xs, Tensor("", key.dims)), term.Defn(rec), request) is None:
        return None
    # Failed proposals must not suppress the producers' unit-scaling constants.
    path = []
    for x in xs:
        source = transition_source(x)
        if source is not x:
            path.extend(op for op, _ in _kept_path(x)[0])
        if source.producer is not None:
            path.append(source.producer)
    return tuple(path)


def contraction_certificate(tensor: Tensor):
    """A rule upstream that establishes a uniform executed gap."""
    return upstream_fact(tensor, lambda primitive, op: primitive.contraction_certificate(op))


def _rounding_contract(producer):
    from ..primitives import of
    if producer is not None and (d := term_for(of(producer), producer)) is not None and d.l2_rounding is not None:
        return producer, d.l2_rounding


def rounding_source(transition, inputs):
    """Erasure needs the rounding guard even at full memory."""
    if not transition.erase:
        return None
    key = inputs[transition.key]
    # A previous derivation may have used this guard even if the core is now unavailable.
    contract = _rounding_contract(transition_source(key).producer)
    if contract is not None:
        return contract
    # Without verified transport a missing contract may be hidden behind a held-value map.
    require(core.available() or key.producer is None, transition.equation,
            "verified producer transport for the erasure rounding guard")
    # Keep the short-memory guard even for floors outside the real certificate.
    if (transition.decay is not None and contraction_certificate(inputs[transition.decay]) is not None
            and unit_premises(key) is not None):
        return _rounding_contract(held(key)[0].producer)


def _stated(self, op, assumptions=None):
    from ..primitives.delta_rule import (POOLED_GATE_ENERGY, WRITE_ERASURE_NONCANCELLATION,
                                          INDEPENDENT_INPUTS, CHANNEL_COUPLING)
    from ..channel_law import ISOTROPIC_SOURCE, NORM_LIMIT
    transition, inputs = binding(op)
    decay = transition.decay is not None
    laws = gate_laws(op)
    pooled = None in laws.values()
    chained = not pooled and any(law.fan_ins or law.sphere for law in laws.values())
    limit = chained and any(law.sphere or not evidence.proves(
        "apart", *evidence.supports(law.params, _other_sources(dict(enumerate(op.inputs)), i)))
        for i, law in laws.items())
    coupled = (chained and transition.erase and decay and transition.per == "channel"
               and bool(laws[transition.index(transition.decay)].fan_ins))
    return (tuple(a for a in self.assumes if transition.erase or decay or a is not EFFECTIVE_MEMORY)
            + ((WRITE_ERASURE_NONCANCELLATION,) if transition.erase else ())
            + ((CONTRACTION_PREMISE,) if transition.erase and not erasure_contracts(
                inputs[transition.key], inputs.get(transition.strength)) else ())
            + ((POOLED_GATE_ENERGY,) if pooled else ()) + ((ISOTROPIC_SOURCE,) if chained else ())
            + ((NORM_LIMIT,) if limit else ()) + (() if independent_inputs(inputs, transition.key) else (INDEPENDENT_INPUTS,))
            + ((CHANNEL_COUPLING,) if coupled else ()))


def _decided(op, assumptions):
    """The isolated erasure contracts and its strength is nonnegative."""
    transition, inputs = binding(op)
    if not (transition.erase and erasure_contracts(inputs[transition.key], inputs.get(transition.strength))):
        return ()
    return (Decided(CONTRACTION_PREMISE.name, Decision.DERIVED,
                    f"{op.output.name}: for the executed key's squared-norm cap c, "
                    "the write strength (default 1) satisfies beta >= 0 and beta c <= 2"),)


def unroll():
    """The write has one path per factor. The transition adds the erasure and decay paths."""
    return Transfer(FORWARD, DELTA, lambda g: Each(GRADIENT),
                   (UNCORRELATED_SCORES, EFFECTIVE_MEMORY, FIRST_ORDER_CHANGE, INTEGRABLE_READ), stated=_stated,
                   decided=_decided, joint=JointCapture.KNOWN)


def _self_read_issues(op, transition, inputs):
    # The radial gradient cancels only with both paths intact (claims.DELTA_RULE_SELF_READ).
    k = inputs[transition.key]
    q_held, k_held = held(inputs[transition.probe]), held(k)
    if not (transition.erase and transition.strength is None and None not in (q_held, k_held)
            and q_held[0] is k_held[0] and q_held[1] == k_held[1] and q_held[2] and k_held[2]):
        return ()
    stated = unit_premises(k)
    if stated is None:
        return ()
    read_through(producer for producer, _ in _kept_path(inputs[transition.probe])[0])       # q holds k's values
    rests = "".join(f" under `{s.name}`" for s in stated)
    return (f"{op.output.name}: delta_rule reads its unit key {k.name} as its query with no write strength: "
            f"theta = ||k||^2 = 1{rests}, so o_t = v_t and the read does not depend on the keys "
            f"(claims.DELTA_RULE_SELF_READ): their gradient is {'negligible' if stated else 'zero'}, and what only "
            "they read is degenerate",)


def _decay_issues(op, gate, memory):
    if gate is None:
        return ()
    certificate = contraction_certificate(gate)
    if memory.le(ONE):
        return () if certificate is not None else (
            f"{op.output.name}: delta_rule reads a fixed memory {memory} next to a decay gate whose primitive rule "
            "establishes no contraction gap: the Theta(1) decay horizon (`EFFECTIVE_MEMORY`) is not certified",)
    if certificate is not None and certificate.execution_dtype == "float32":
        return (f"{op.output.name}: delta_rule declares growing memory {memory} next to a decay gate "
                f"whose primitive rule establishes the float32 contraction gap {certificate.gap:g}",)
    return (f"{op.output.name}: delta_rule growing memory {memory} is unresolved: the decay gate's "
            "primitive rule does not establish a contraction gap",)


def issues(op, definition, transition):
    rec = definition.out
    inputs = transition.bind(op.inputs)
    # A cached binding skips the fact reads of its declaration. Replay dependencies on every audit.
    if transition.erase:
        key, strength = inputs[transition.key], inputs.get(transition.strength)
        erasure_contracts(key, strength)
        # Keep the separate unit and interval contracts intact even when the joint verdict is unknown.
        if unit_premises(key) is not None and strength is not None:
            upstream_fact(strength, lambda p, producer: p.value_bounds(producer))
    memory = rec.memory if definition.coherence is None else definition.coherence
    return _self_read_issues(op, transition, inputs) + _decay_issues(op, inputs.get(transition.decay), memory)
