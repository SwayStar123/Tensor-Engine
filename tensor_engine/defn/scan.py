"""Recurrent writes: translations and rank-one updates with bilinear readout."""
from dataclasses import dataclass
from functools import lru_cache

from .. import claims as claim_registry, coordinates
from ..graph import Tensor, total_size
from ..primitives.base import backward_cuts, kept_inputs, read_through, upstream_fact
from ..assumptions import ACTIVATION_ALIGNMENT, CONTRACTION_PREMISE, EFFECTIVE_MEMORY, Decided, Decision, Stated
from ..primitives.delta_rule import (UNCORRELATED_SCORES, FIRST_ORDER_CHANGE, INTEGRABLE_READ, GRADIENT_INDEPENDENCE,
                                     TRAINED_MEMORY)
from ..rulelang import (COHERENT_AVERAGE, G, NOTHING, ONE_, Attr, Case, Cat, Claim, Do, Each, Else, Expr, Flag, If,
                        Item, Let, Need, Or, Ref, Regime, Require, Str, Sub, Sum, Term, Under,
                        activation_gain, aligned_gain, claim, present, present_, str_eq)
from . import evidence, term
from .memo import fact, term_for
from .rules import JointCapture, Transfer


def write_stream(t, lifted):
    """Propose one shared write. Duplicating its nonlinear pull can change rounding."""
    if (len(t.args) != len(t.at) or not isinstance(t.next, term.Co)
            or any(x.labels != t.labels for x in t.args)):
        return None
    streams = lifted.setdefault((t.at, t.args), dict(zip(t.at, t.args)))

    def lift(x):
        if x not in streams:
            streams[x] = None
            if type(x) is term.Co and x.attr is None:
                args = tuple(map(lift, x.args))
                if None not in args:
                    streams[x] = term.co(x.fn, *args)
        return streams[x]

    for x in t.next.args:
        if x in t.out.operands and (write := lift(x)) is not None:
            return write
    return None


def translation(t, write):
    """Check both complete step programs against state + write(current inputs), pointwise.

    Only the original bodies can address the state port. The candidate binds the graph
    operands to the corresponding time slots; no state test or coefficient arithmetic in Python.
    """
    from .. import core
    from ..exponents import ONE
    from .reads import SORTS
    from .run import is_run

    if (not core.available() or write is None or t.reverse or t.memory != ONE or not t.args
            or len(t.args) != len(t.at) or len(set(t.labels)) != len(t.labels)
            or len(set((t.state, *t.at))) != len(t.at) + 1 or len(set(t.args)) != len(t.args)
            or write.labels != t.labels or any(x.labels != t.labels for x in t.args)):
        return None
    axis = next((i for i, l in enumerate(t.labels) if l.sort == term.POSITION), None)
    if axis is None or sum(map(is_run, t.labels)) > 1:
        return None
    row = t.labels[:axis] + t.labels[axis + 1:]
    slots = (t.state, *t.at)
    if (any(type(x) is not term.Slot or x.labels != row for x in slots)
            or any(l.packed or l.width not in (None, 1) or l.sort not in SORTS
                   or l.sort == term.FEATURE and (l.dim is None or not l.dim.name) for l in t.labels)):
        return None

    if _certified(t.labels, row, slots, t.next, t.out, t.args, write):
        return axis
    return None


@lru_cache(maxsize=256)
def _certified(labels, row, slots, following, out, args, write):
    from types import SimpleNamespace
    from .. import core
    from .correspondence import _local
    from .reads import valued

    # Batch the scalar steps: every instruction is pointwise on the same row, with no broadcasts.
    state, *inputs = [term.Input(labels, i) for i in range(len(slots))]
    body = dict(zip(slots, (state, *inputs)))
    for y in (following, out):
        for x in term.walk(y):
            if x in body:
                continue
            if type(x) is not term.Co or x.attr is not None or not x.fn or x.labels != row:
                return False
            body[x] = term.Co(labels, x.fn, tuple(body[a] for a in x.args))

    candidate = _local(write, dict(zip(args, inputs)))
    if candidate is None:
        return False
    nodes = set(term.walk(candidate))
    if not nodes.issuperset(inputs) or any(
            type(x) is not term.Co or x.attr is not None or not x.fn or x.labels != labels
            for x in nodes.difference(inputs)):
        return False
    port = SimpleNamespace(dims=tuple(l.dim for l in row if l.sort == term.FEATURE))
    op = SimpleNamespace(inputs=(port,) * len(slots), output=port, attrs={})

    def wire(y):
        return valued(op, term.Defn(y), "", axes=labels)[0]

    # Canonical.equivalent_sound: value and VJP for every incoming state and every write input.
    target = wire(term.co("add", state, candidate))
    return all(core.equivalent(wire(body[y]), target) for y in {following, out})


@dataclass(frozen=True)
class Transition:
    slots: tuple[str, ...]
    erase: bool
    per: str | None = None

    def bind(self, op, rec):
        return {slot: op.inputs[x.index] for slot, x in zip(self.slots, rec.args, strict=True)}

    def matches(self, op, rec):
        return (op.attrs.get("slots") == self.slots and op.attrs.get("erase") == self.erase
                and op.attrs.get("per") == self.per and rec.labels[1].count == op.attrs.get("span")
                and rec.memory in (op.attrs.get("span"), op.attrs.get("memory")))


@fact
def rank_one(t) -> Transition | None:
    """S' = A S + w vᵀ, y = qᵀ S'. An erasure uses the same write w and the same decayed state."""
    if t.reverse or len(t.at) < 3 or len(t.args) != len(t.at):
        return None
    q, k, v, *gates = t.at
    if (len(t.labels) < 3 or t.labels[1].sort != term.POSITION
            or len(set((t.state, *t.at))) != len(t.at) + 1
            or any(a.labels != (term.B, t.labels[1], *at.labels[1:]) for a, at in zip(t.args, t.at))
            or not q.labels or not v.labels or q.labels[0] != term.B or q.labels[-1].sort != term.FEATURE
            or v.labels[-1].sort != term.FEATURE or t.next.labels != t.state.labels
            or q.labels[-1] == v.labels[-1] or q.labels != k.labels or q.labels[:-1] != v.labels[:-1]
            or t.state.labels != (*k.labels, v.labels[-1]) or t.labels != t.args[2].labels):
        return None
    match t.out, t.next:
        case (term.Ein(args=(probe, state)), term.Co(fn="add", args=(
                carried, term.Co(fn="mul", args=(write, value))))):
            if probe is not q or state is not t.next or value is not v or t.out.labels != v.labels:
                return None
        case _:
            return None
    slots = ("q", "k", "v")
    match write:
        case term.Co(fn="mul", args=(strength, key)):
            slots += ("beta",)
            if not gates or gates.pop(0) is not strength or key is not k or strength.labels != q.labels[:-1]:
                return None
        case _ if write is not k:
            return None
    erase = False
    match carried:
        case term.Co(fn="sub", args=(base, term.Co(fn="mul", args=(w, term.Ein(args=(key, prev)) as erased)))):
            if w is not write or prev is not base or key is not k or erased.labels != v.labels:
                return None
            erase = True
            carried = base
    if not gates:
        return Transition(slots, erase) if carried is t.state else None
    match carried:
        case term.Co(fn="mul", args=(decay, old)):
            if gates == [decay] and old is t.state and decay.labels in (q.labels, q.labels[:-1]):
                return Transition((*slots, "decay"), erase, "channel" if decay.labels == q.labels else "head")
    return None


def _slot(name: str) -> Need:
    return Need(Item("input", name), f"slot {name}")


QUERY, KEY, VALUE = _slot("q"), _slot("k"), _slot("v")
WRITE = Else(Item("input", "beta"), ONE_)           # beta, or 1 for an op without one
KEY_SIZE, VALUE_SIZE = Item("feature_size", "q"), Item("feature_size", "v")
MEMORY = Need(Attr("memory"), "attrs[memory]")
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
ERASURE = Do(Regime("k", "key length", False, aligned_gain(KEY_SIZE, "independent"), divisor=True, desideratum=True),
             If(present_(Item("input", "beta")), Regime("beta", "write strength", False, desideratum=True), NOTHING))


COHERENT = Or(Flag("same_inputs"), Flag("init_coherent"))      # q and k are one tensor, or coherent at init
FORWARD = Do(
    If(present_(Item("input", "decay")), Regime("decay", "decay"), NOTHING),
    Do(If(Flag("erase"), Do(ERASURE, _contraction(WRITE, KEY)), NOTHING),
       claim("DELTA_RULE_UNROLL", beta=WRITE, q=QUERY, k=KEY, v=VALUE,
             key_sum=If(COHERENT, aligned_gain(KEY_SIZE, "aligned"), aligned_gain(KEY_SIZE, "independent")),
             # the memory sum: CLT at init, the Cauchy-Schwarz bound where scores and values meet
             # (`rules.average_coherence`)
             memory_sum=If(COHERENT_AVERAGE, Term(MOMENT, 0, 2), Term(MOMENT, 1, 2)))))


def _change(name: str) -> Item:
    return Item("change", name)


def _unroll(**changed) -> Claim:
    """The read's product with one input's change in place of its value (no such change: no term)."""
    args = dict(beta=WRITE, q=QUERY, k=KEY, v=VALUE, key_sum=Ref("key"), memory_sum=Ref("memory"))
    return present("DELTA_RULE_UNROLL", **{**args, **changed})


# first order in the inputs' changes, learned ones aligned with what the sums read; the state's scale is memory x write
STATE = Term(claim("DELTA_RULE_STATE_BOUND", memory=Ref("memory"), write=Sum(WRITE, KEY, VALUE)), 0, 1)
# the trained transition stays a contraction: (beta + dbeta) ||k + dk||^2 = O(1) term by term (the forward's at init)
TRAINED_CONTRACTION = Do(_contraction(WRITE, _change("k")),
                         Do(_contraction(_change("beta"), KEY), _contraction(_change("beta"), _change("k"))))
# the erasing key moves by at most its own scale: `FIRST_ORDER_CHANGE`'s premise (the key a divisor: `ERASURE`). Only
# the erasure is nonlinear in k (beta k k^T in every transition), so only there does dk > k leave the first-order
# reading
KEY_STEP = Require(Sub(_change("k"), KEY), "{name}: the delta rule's erasing key changes by at most its own scale")
CHANGE = Let("key", activation_gain(KEY_SIZE),
            Let("memory", Under((ACTIVATION_ALIGNMENT,), _memory_gain(Str("activation_alignment")), over=MEMORY),
                Let("state", STATE, Cat(
                    *(_unroll(**{name: _change(name)}) for name in ("q", "k", "v", "beta")),
                    # a decay change rescales the state at each step, summed over the memory and read by q
                    Sum(QUERY, Ref("key"), Ref("memory"), _change("decay"), Ref("state")),
                    # the erasure beta k (k . S) changes with k (either factor) and with beta
                    If(Flag("erase"), Cat(
                        Sum(QUERY, Ref("key"), Ref("memory"), _change("k"), WRITE, KEY, Ref("key"), Ref("state")),
                        Sum(QUERY, Ref("key"), Ref("memory"), _change("beta"), KEY, KEY, Ref("key"), Ref("state"))),
                        NOTHING)))))
DELTA = Do(If(Flag("erase"), Do(KEY_STEP, TRAINED_CONTRACTION), NOTHING), CHANGE)


# the decay carries the key channel axis (its dims are q's, recorded by the builder as attrs[per]); else one per head
CHANNEL_DECAY = str_eq(Str("per"), "channel")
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
                                                   If(Flag("erase"), Term(Ref("paths"), 1, 2), NOTHING))),
                 If(Flag("erase"), _summed(name, 2), _summed(name, 1)))


_GRADIENT = dict(beta=WRITE, q=QUERY, k=KEY, v=VALUE, g=G, key_sum=Ref("key"), value_sum=Ref("value"),
                 memory_sum=Ref("memory"))
# q and k one tensor (or coherent at init): the key sum is aligned at every gradient scale, as in the forward (the
# score of a position's own key is |k|^2, claims.DELTA_RULE_SELF_READ)
GRADIENT = Let("key", If(COHERENT, aligned_gain(KEY_SIZE, "aligned"),
                         aligned_gain(KEY_SIZE, Str("gradient_coherence"))),
               Let("value", aligned_gain(VALUE_SIZE, Str("gradient_coherence")),
                   Let("memory", _memory_gain(Str("gradient_coherence")),
                       Case(Str("slot"), (
                           (("q",), _gradient("DELTA_RULE_BACKWARD_QUERY", **_GRADIENT)),
                           (("k",), _paths("DELTA_RULE_BACKWARD_KEY", **_GRADIENT)),
                           (("v",), _gradient("DELTA_RULE_BACKWARD_VALUE", **_GRADIENT)),
                           (("beta",), _paths("DELTA_RULE_BACKWARD_BETA", **_GRADIENT)),
                           (("decay",), _paths("DELTA_RULE_BACKWARD_DECAY", **_GRADIENT,
                                               channel_sum=If(CHANNEL_DECAY, ONE_, Ref("key")))))))))


def binding(op):
    from ..primitives import of
    rec = term_for(of(op), op).out
    transition = rank_one(rec)
    return transition, transition.bind(op, rec)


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
    for slot in ("decay", "beta") if transition.erase else ("decay",):
        if slot in inputs:
            law = channel_law(inputs[slot])
            if law is not None and not law.directional:
                others = _other_sources(inputs, slot)
                last = () if law.last is None else (law.last,)
                if evidence.proves("gate", *evidence.supports(law.params, law.grown, last, others)):
                    out[slot] = law
                    continue
            out[slot] = None
    return out


def independent_inputs(inputs) -> bool:
    """Check all slot supports, including dense origins and every shared parameter.
    Widening alone does not make two readings of the same draw independent."""
    from ..channel_law import channel_law
    laws = {slot: channel_law(t) for slot, t in inputs.items()}
    if None in laws.values():
        return False
    groups = [((t, "tensor"), (laws[slot].origin, "source"),
               *((p, "parameter") for p in laws[slot].params)) for slot, t in inputs.items()]
    fans = [evidence.powers(total_size(ds)) for ds in laws["k"].fan_ins]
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


def _unit_key(k: Tensor) -> tuple[Stated, ...] | None:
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


def erasure_contracts(inputs) -> bool:
    """Whether every erasure step's I - beta k k^T has norm at most 1, 0 <= beta ||k||^2 <= 2: unit-L2 keys
    (`_unit_key`; in exact arithmetic both executed l2 forms give ||k|| <= 1 at any eps, their rounding is checked at
    execution, `_rounds_to_unit`) and a write strength within [0, 2] (`Primitive.value_bounds` along held values;
    none: 1)."""
    if _unit_key(inputs["k"]) is None:
        return False
    bounds = (1, 1) if "beta" not in inputs else upstream_fact(
        inputs["beta"], lambda primitive, producer: primitive.value_bounds(producer))
    return bounds is not None and evidence.proves("erasure", *map(evidence.number, bounds))


def contraction_certificate(tensor: Tensor):
    """A rule upstream that establishes a uniform executed gap."""
    return upstream_fact(tensor, lambda primitive, op: primitive.contraction_certificate(op))


def _stated(self, op, assumptions=None):
    from ..primitives.delta_rule import (POOLED_GATE_ENERGY, WRITE_ERASURE_NONCANCELLATION,
                                          INDEPENDENT_INPUTS, CHANNEL_COUPLING)
    from ..channel_law import ISOTROPIC_SOURCE, NORM_LIMIT
    transition, inputs = binding(op)
    decay = "decay" in inputs
    laws = gate_laws(op)
    pooled = None in laws.values()
    chained = not pooled and any(law.fan_ins or law.sphere for law in laws.values())
    limit = chained and any(law.sphere or not evidence.proves(
        "apart", *evidence.supports(law.params, _other_sources(inputs, slot))) for slot, law in laws.items())
    coupled = (chained and transition.erase and decay and transition.per == "channel"
               and bool(laws["decay"].fan_ins))
    return (tuple(a for a in self.assumes if transition.erase or decay or a is not EFFECTIVE_MEMORY)
            + ((WRITE_ERASURE_NONCANCELLATION,) if transition.erase else ())
            + ((CONTRACTION_PREMISE,) if transition.erase and not erasure_contracts(inputs) else ())
            + ((POOLED_GATE_ENERGY,) if pooled else ()) + ((ISOTROPIC_SOURCE,) if chained else ())
            + ((NORM_LIMIT,) if limit else ()) + (() if independent_inputs(inputs) else (INDEPENDENT_INPUTS,))
            + ((CHANNEL_COUPLING,) if coupled else ()))


def _decided(op, assumptions):
    """An erasing scan's contraction premise, derived for a unit-L2 key and a write strength within [0, 2] (or none)."""
    transition, inputs = binding(op)
    if not (transition.erase and erasure_contracts(inputs)):
        return ()
    beta = "no write strength" if "beta" not in inputs else "a write strength in [0, 2]"
    return (Decided(CONTRACTION_PREMISE.name, Decision.DERIVED,
                    f"{op.output.name}: a unit-L2 key (||k||^2 <= 1) and {beta}: 0 <= beta ||k||^2 <= 2"),)


def unroll():
    """The write has one path per factor. The transition adds the erasure and decay paths."""
    return Transfer(FORWARD, DELTA, lambda g: Each(GRADIENT),
                   (UNCORRELATED_SCORES, EFFECTIVE_MEMORY, FIRST_ORDER_CHANGE, INTEGRABLE_READ), stated=_stated,
                   decided=_decided, joint=JointCapture.KNOWN)


def _self_read_issues(op, transition, inputs):
    # The radial gradient cancels only with both paths intact (claims.DELTA_RULE_SELF_READ).
    k = inputs["k"]
    q_held, k_held = held(inputs["q"]), held(k)
    if not (transition.erase and "beta" not in inputs and None not in (q_held, k_held)
            and q_held[0] is k_held[0] and q_held[1] == k_held[1] and q_held[2] and k_held[2]):
        return ()
    stated = _unit_key(k)
    if stated is None:
        return ()
    read_through(producer for producer, _ in _kept_path(inputs["q"])[0])       # q holds k's values
    rests = "".join(f" under `{s.name}`" for s in stated)
    return (f"{op.output.name}: delta_rule reads its unit key {k.name} as its query with no write strength: "
            f"theta = ||k||^2 = 1{rests}, so o_t = v_t and the read does not depend on the keys "
            f"(claims.DELTA_RULE_SELF_READ): their gradient is {'negligible' if stated else 'zero'}, and what only "
            "they read is degenerate",)


def _decay_issues(op, inputs, memory):
    from ..exponents import ONE
    if "decay" not in inputs:
        return ()
    gate = inputs["decay"]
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
    inputs = transition.bind(op, rec)
    memory = rec.memory if definition.coherence is None else definition.coherence
    return _self_read_issues(op, transition, inputs) + _decay_issues(op, inputs, memory)
