"""The verified core: the scale order and arithmetic computed by Lean code (`formal/TensorEngine/Core`), compiled
into a shared library (`tools/build_core.py`) and called through ctypes. `proved` lists theorems for properties of
typed replies. They do not cover the text protocol, parser or decoding here. The certificate checker's LP layer
is also proved, but not its rule replay. The onset recurrence's state is echoed as the core wrote it, and that round
trip is proved down to the tokens (`round_roundTrip`).

ctypes, not an extension module: the library has no Python ABI, so one build serves every Python version on its
platform. A request is text (`Core/Api.lean` dispatches it; scales as `Core/ScaleApi.lean` encodes them); replies are
cached per process, by the scales as written (equal scales written differently are separate entries), and read at every
call. With ``TE_CORE_LOG`` set to a path, every request appends itself and its reply to that file as a tab-separated
line; ``python -m tensor_engine.core replay <log>`` re-runs a log in the core and in `exponents`.

Without the library (decided once at import) a core call refuses or uses its conservative fallback (`verified`).
A fallback proves less (an order is `UNKNOWN`, an update structure the largest-gain `ALIGNED`, which reads no
rank), and every derivation run without the core states `UNAVAILABLE`."""
from __future__ import annotations

import ctypes
import math
import operator
import os
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache, wraps
from numbers import Real
from pathlib import Path

from .activations import ACTIVATIONS as _ACTIVATIONS
from .assumptions import Stated, Structure
from .errors import DerivationError, UnsupportedMeasurementError
from .exponents import Mono, Scale, _exact, is_mono, normal, representation

LIBRARY = Path(__file__).parent / "_core" / {"win32": "tecore.dll", "darwin": "libtecore.dylib"}.get(
    sys.platform, "libtecore.so")

NOT_BUILT = "in the verified core, which is not built"
UNAVAILABLE = Stated("verified core unavailable",
                     "the verified core (tensor_engine.core) is not built: product comparisons and nontrivial "
                     "exposure shifts are refused. Conservative fallbacks leave orders unknown and read "
                     "every update structure as aligned, the largest gain (`rules.update_gains`), which reads no "
                     "update rank, so a flat or sign-like update's coefficients can differ from the core's, and "
                     "a normalising term outside `norm` as having no floor")
REQUIRED = f"{UNAVAILABLE.name}: product comparisons and nontrivial exposure shifts require the compiled core"


class CoreError(Exception):
    """The core refused a request (a malformed scale, or a search that found neither a ray nor a certificate)."""


class Unknown:
    """A fallback's answer to a question it cannot decide: neither proven nor refuted, so it has no truth value."""

    def __bool__(self):
        raise TypeError("an order the verified core did not decide is unknown: neither proven nor refuted")

    def __repr__(self) -> str:
        return "UNKNOWN"


UNKNOWN = Unknown()


def _load():
    if not LIBRARY.exists():
        return None
    try:
        lib = ctypes.PyDLL(str(LIBRARY))    # PyDLL keeps the GIL: one request at a time per process
    except OSError as e:
        raise CoreError(f"the core at {LIBRARY} does not load (rebuild it with tools/build_core.py): {e}") from e
    lib.te_core_request.restype = ctypes.c_void_p
    lib.te_core_request.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.te_core_text.restype = ctypes.c_char_p
    lib.te_core_text.argtypes = [ctypes.c_void_p]
    lib.te_core_release.argtypes = [ctypes.c_void_p]
    if lib.te_core_init():
        raise CoreError("the core's initialisation failed")
    return lib


_LIB = _load()
FALLBACKS: dict[str, Callable] = {}     # each core function's conservative fallback, by name


def available() -> bool:
    return _LIB is not None


def verified(fallback: Callable):
    """The decorated function runs in the core, ``fallback`` (conservative by construction) where it is not built."""
    def wrap(f):
        FALLBACKS[f.__name__] = fallback

        @wraps(f)
        def run(*args):
            return f(*args) if _LIB is not None else fallback(*args)
        return run
    return wrap


def request(text: str) -> str:
    """The core's raw reply to a protocol request; raises `CoreError` where the core is not built."""
    if _LIB is None:
        raise CoreError(f"{UNAVAILABLE.name}: {LIBRARY} is not built (tools/build_core.py)")
    data = text.encode()
    handle = _LIB.te_core_request(data, len(data))
    try:
        reply = _LIB.te_core_text(handle).decode()
    finally:
        _LIB.te_core_release(handle)
    if log := os.environ.get("TE_CORE_LOG"):
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{text}\t{reply}\n")
    return reply


def ask(text: str) -> str:
    """The core's answer to ``text``; its refusal raises, named by the request's op."""
    return decode_reply(text, request(text))


def equivalent(a: str, b: str) -> bool:
    """Two valued wires in common label and leaf coordinates. Unknown is not permission."""
    return available() and ask(f"equivalent {a} {b}") == "1"


def decode_reply(text: str, reply: str) -> str:
    """Decode a raw core reply, live or tabled."""
    status, _, answer = reply.partition(" ")
    if status != "ok":
        raise CoreError(f"{text.split(maxsplit=1)[0]}: {answer}")
    return answer


@lru_cache(maxsize=None)
def proved() -> dict[str, tuple[str, ...]]:
    """Only the conclusions listed in `Core/Queries.lean` are guaranteed. Empty without the core."""
    if _LIB is None:
        return {}
    return {op: tuple(theorems) for op, *theorems in (line.split() for line in ask("proved").split("\n"))}


@dataclass(frozen=True)
class FloorDegree:
    """Signal degree after adjusting the additive floor edges, not an exact character."""
    degree: Fraction


@dataclass(frozen=True)
class Degrees:
    inputs: tuple[Fraction | FloorDegree | None, ...]
    parameter: Fraction | FloorDegree | None


@verified(lambda op, defn: None)
def degrees(op, defn) -> Degrees | None:
    """Positive homogeneity of the term's value, one slot at a time; parameter occurrences scale together.
    One linear DAG scan per slot, excluding rational arithmetic and reply size.
    For well-labelled programs on the declared input grid, at fixed draws, routing and context.
    Every operand and intermediate uses finite real arithmetic (not bool or integer arithmetic).
    Requires nonzero divisors, real roots/powers on their domains and nonempty mean/max boxes
    in the compared programs. No derivative claim. None per undecided slot, or without the core."""
    from .defn.reads import valued

    wire, _ = valued(op, defn, "degrees")
    tokens = iter(ask(wire).split())

    def number():
        return Fraction(int(next(tokens), 0), int(next(tokens), 0))

    def slot():
        token = next(tokens)
        if token == "floor":
            return FloorDegree(number())
        return None if token == "_" else Fraction(int(token, 0), int(next(tokens), 0))

    return Degrees(tuple(slot() for _ in op.inputs), slot())


@verified(lambda op, defn, slot, keep: False)
def ray(op, defn, slot, keep) -> bool:
    """Value invariant under independent positive dilations per fibre of keep.
    Same domain as degrees. Only the scaled input can introduce a kept axis, so broadcasts
    preserve these coordinates. Does not certify nonzero radii, bounds or a backward convention."""
    from .defn.reads import valued

    wire, labels = valued(op, defn, "degrees")
    ids = {lab: i for i, lab in enumerate(labels)}
    if slot < 0 or not all(lab in ids for lab in keep):
        return False
    scope = " ".join(map(str, (slot, len(keep), *(ids[lab] for lab in keep))))
    return ask(f"ray {wire.partition(' ')[2]} {scope}") == "1"


def _name(axis: str) -> str:
    if not axis:
        raise CoreError("an empty axis name has no token")
    return "".join(chr(b) if 32 < b < 127 and b != 37 else f"%{b:02X}" for b in axis.encode())


def _unname(token: str) -> str:
    out, i = bytearray(), 0
    while i < len(token):
        if token[i] == "%":
            out.append(int(token[i + 1:i + 3], 16))
            i += 3
        else:
            out.extend(token[i].encode())
            i += 1
    return out.decode()


def _integer(n: int) -> str:
    return f"-0x{-n:X}" if n < 0 else f"0x{n:X}"


def _parts(q: Fraction) -> tuple[int, int]:
    """Normalize before formatting or hashing: Fraction can store non-native integers."""
    return operator.index(q.numerator), operator.index(q.denominator)


def _fraction(q: Fraction) -> str:
    return " ".join(map(_integer, _parts(q)))


def _transition_port(x) -> str:
    """Direct producer contracts, in the producer's logical feature order."""
    from .defn.memo import term_for
    from .defn.reads import valued
    from .primitives import of
    from .defn.scan import transition_source
    x = transition_source(x)
    if x.producer is None:
        return "0 0"
    p = of(x.producer)
    producer = term_for(p, x.producer)
    bounds = p.value_bounds(x.producer)
    body = "0"
    if producer is not None:
        try:
            wire, _ = valued(x.producer, producer, "transition")
        except DerivationError:
            return "0 0"   # Unknown port evidence need not invalidate an unrelated state update.
        rounding = producer.l2_rounding
        cap = "0" if rounding is None else "1 " + _fraction(rounding.squared_cap)
        body = f"1 {wire.partition(' ')[2]} {cap}"
    band = "0" if bounds is None else "1 " + " ".join(_fraction(Fraction(q)) for q in bounds)
    return f"{body} {band}"


@verified(lambda op, definition, erasure=None: None)
def transition_radius(op, definition, erasure: tuple[int, int | None] | None = None) -> Fraction | None:
    """Real step gain on the declared layout, producer intervals and guarded key caps.
    Without a rounding contract a real unit ball alone never certifies the extra
    (key port, optional strength port) premise for executed keys."""
    from .defn import memo, term
    from .defn.reads import valued
    from .defn.scan import physical_axes
    if isinstance(definition.out, term.Rec) and not physical_axes(definition.out, op.inputs):
        return None
    try:
        wire, _ = valued(op, definition, "transition")
        request = "0"
        if erasure is not None:
            key, strength = erasure
            request = f"1 {key} " + ("0" if strength is None else f"1 {strength}")
        with memo.scope():
            answer = ask(" ".join([wire, *map(_transition_port, op.inputs), request]))
        if answer == "_":
            return None
        num, den = answer.split()
        return Fraction(int(num, 0), int(den, 0))
    except (DerivationError, CoreError):
        # The valued wire excludes e.g. reversed scans and slots absent from the DAG.
        return None


def _mono(m: Mono) -> str:
    return " ".join([str(len(m._powers)), *(f"{_name(a)} {_fraction(p)}" for a, p in m._powers)])


def encode(groups) -> str:
    """A scale given by its groups (`exponents.representation`)."""
    return " ".join([str(len(groups)), *(" ".join([str(len(g)), *map(_mono, g)]) for g in groups)])


def _read_fraction(tokens) -> Fraction:
    return Fraction(int(next(tokens), 0), int(next(tokens), 0))


def read_mono(tokens) -> Mono:
    return Mono.from_dict({_unname(next(tokens)): _read_fraction(tokens) for _ in range(int(next(tokens)))})


def read_groups(tokens) -> tuple[tuple[Mono, ...], ...]:
    """The groups of one encoded scale, read off a token iterator."""
    return tuple(tuple(read_mono(tokens) for _ in range(int(next(tokens)))) for _ in range(int(next(tokens))))


def decode(text: str) -> Scale:
    """A scale reply in `exponents`' normal form."""
    return normal(read_groups(iter(text.split())))


def _truth(answer: str) -> bool:
    if answer not in ("true", "false"):
        raise CoreError(f"an order answered {answer!r}")
    return answer == "true"


def _ray(answer: str) -> tuple | None:
    return None if answer == "none" else read_mono(iter(answer.split()))._powers


_READ = {"le": _truth, "witness": _ray, "max": decode, "add": decode}


@lru_cache(maxsize=1 << 16)
def _reply(op: str, fx, fy) -> str:
    """Scale op reply before normalisation; a refusal raises and is not cached."""
    return ask(f"{op} {encode(fx)} {encode(fy)}")


_cached = _exact(_reply)        # representations hashed as raw values, also inside swept blocks


def _answer(op: str, fx, fy):
    """The answer read at each call (`_READ`): a scale's normal form checks the caps and sweeps in force now."""
    answer = _cached(op, fx, fy)         # refused before an unknown op is read
    return _READ[op](answer)


def clear_cache() -> None:
    _action.cache_clear()
    _reply.cache_clear()
    _descriptor_reply.cache_clear()
    _sign_reply.cache_clear()
    clock_reading.__wrapped__.cache_clear()
    encode_filter.cache_clear()
    _filter_report.cache_clear()
    _step_bound.cache_clear()


@lru_cache(maxsize=1 << 12)
def _sign_reply(numbers: tuple[int, ...]) -> int:
    return int(ask(f"sign-log {len(numbers) // 4} {' '.join(map(_integer, numbers))}"))


def sign_of_product(terms: Iterable[tuple[Fraction, Fraction]]) -> int:
    """Sign of prod r^q - 1 for positive r (`signLog_sound`); DerivationError without the core.
    ValueError if undecided, past 256 terms or with a cleared exponent of more than 4097 bits."""
    if not available():
        raise DerivationError(REQUIRED)
    try:
        return _sign_reply(tuple(n for r, q in terms for x in (r, q) for n in _parts(x)))
    except CoreError as error:
        raise ValueError(str(error)) from error


def _unknown(x: Scale, y: Scale) -> Unknown:
    return UNKNOWN


@verified(_unknown)
def le(x: Scale, y: Scale) -> bool | Unknown:
    """``x`` at most ``y`` on every ray (`Proofs/Core/Scale.lean`: `le_true`, `le_false`)."""
    return _answer("le", representation(x), representation(y))


@verified(_unknown)
def witness(x: Scale, y: Scale) -> dict[str, Fraction] | None | Unknown:
    """A ray on which ``x`` exceeds ``y`` (None: none, `violation_none` / `violation_some`)."""
    ray = _answer("witness", representation(x), representation(y))
    return None if ray is None else dict(ray)


def _exact_max(x: Scale, y: Scale) -> Scale:
    """`Scale.max`'s construction (both scales' groups), in normal form."""
    return normal(representation(x) + representation(y))


def _exact_sum(x: Scale, y: Scale) -> Scale:
    """`Scale.add`'s construction (a group per pair of groups, of the pairwise sums), in normal form."""
    return normal([[m + n for m in f for n in g] for f in representation(x) for g in representation(y)])


@verified(_exact_max)
def scale_max(x: Scale, y: Scale) -> Scale:
    return _answer("max", representation(x), representation(y))


@verified(_exact_sum)
def scale_add(x: Scale, y: Scale) -> Scale:
    return _answer("add", representation(x), representation(y))


def unit_shift(x: Mono, e: Mono) -> Mono:
    """A shrinking exposure can revive terms dropped from a normalized envelope. Shift only monomials."""
    if not is_mono(x) or not is_mono(e):
        raise TypeError("changing data units requires monomials")
    if e == Mono():
        return x
    if not available():
        raise DerivationError(REQUIRED)
    answer = ask(f"unit-shift {_mono(e)} 1 1 {_mono(x)}")
    ((shifted,),) = read_groups(iter(answer.split()))
    return shifted


@lru_cache(maxsize=None)
def _descriptor_reply(op: str, descriptor: str) -> str:
    """The core's answer to ``op`` (`structure`, `rank`) on a transform descriptor; a refusal raises and is not
    cached."""
    return ask(f"{op} {descriptor}")


def _aligned(descriptor: str) -> Structure:
    """The largest-gain reading (`rules.update_gains`: an aligned update's gain bounds every other structure's)."""
    return Structure.ALIGNED


@verified(_aligned)
def structure(descriptor: str) -> Structure:
    """The update structure of a transform of ``descriptor`` (`calculus.Transform.descriptor`; `Core/Structure.lean`,
    `Proofs/Core/Structure.lean`: `decide_sound`, `Spec.deterministic`)."""
    return Structure(_descriptor_reply("structure", descriptor))


EXACT = "exact"     # `update_rank`'s answer for the transform's exact rank (`ExactRank`), whose value it does not carry


def _no_rank(descriptor: str) -> None:
    """The fallback structure's (`_aligned`): an aligned update's gain reads no rank."""
    return None


def _exp_mono(text: str, what: str) -> Mono:
    """`Exp.toStr`'s monomial (`a:p,b:q`, `1`); another reply to ``what`` raises."""
    if text == "1":
        return Mono()
    try:
        return Mono.from_dict({a: Fraction(p) for a, p in (item.split(":") for item in text.split(","))})
    except ValueError as error:
        raise CoreError(f"{what} answered {text!r}") from error


@verified(_no_rank)
def update_rank(descriptor: str) -> Mono | str | None:
    """The update rank of a transform of ``descriptor`` (`Optimizer.rank_for`): a flat step's cap, `EXACT` for its
    exact rank, None for no cap or no flat step (`Core/Rank.lean`, `Proofs/Core/Rank.lean`: `rank_sound`,
    `RankSpec.deterministic`)."""
    answer = _descriptor_reply("rank", descriptor)
    return None if answer == "_" else EXACT if answer == EXACT else _exp_mono(answer, "rank")


@lru_cache(maxsize=256)
def _overlap_reply(lines: str) -> str:
    return ask("overlap\n" + lines)


def _no_overlaps(lines: str) -> dict:
    """The fallback's answer: nothing is decided. A caller deriving an overlap from it refuses (`UNAVAILABLE`)."""
    return {}


@verified(_no_overlaps)
def overlaps(lines: str) -> dict[str, tuple[Mono | None, Mono | None]]:
    """The overlap the core decides for each average and pairwise contraction of a bound graph's lines
    (`certificate.overlap_lines`): output name to the exponent of P^1/2 and the shared lookup's collision floor, None
    where not derived; an op it cannot decide has no entry (`Core/Overlap.lean`, `Proofs/Core/Overlap.lean`:
    `decide_sound`, `grams_sound`)."""
    def read(text: str) -> Mono | None:
        return None if text == "_" else _exp_mono(text, "overlap")
    return {_unname(name): (read(value), read(floor))
            for name, value, floor in (row.split(" ") for row in _overlap_reply(lines).splitlines())}


@lru_cache(maxsize=256)
def _passes_reply(lines: str) -> str:
    return ask("passes\n" + lines)


def _no_graph_facts(lines: str) -> dict:
    """The fallback shows neither pass-throughs nor moment facts."""
    return {}


@verified(_no_graph_facts)
def passes(lines: str) -> dict[str, int]:
    """The input each op of a bound graph's lines (`certificate.overlap_lines`) equals at init by adding an exactly zero
    parameter, by output name (`GOp.passes`, `Proofs/Core/Cert.lean`: `passes_spec`)."""
    return {_unname(name): int(i) for name, i in (row.split(" ") for row in _passes_reply(lines).splitlines())}


@lru_cache(maxsize=256)
def _moment_reply(lines: str) -> str:
    return ask("moments\n" + lines)


@verified(_no_graph_facts)
def moment_facts(lines: str) -> dict[str, str]:
    """Output -> moment premise discharged by the certificate checker on these bound graph lines."""
    return {_unname(name): _unname(premise) for name, premise in
            (row.split(" ") for row in _moment_reply(lines).splitlines())}


@dataclass(frozen=True)
class Shift:
    """An additive shift or exponential factor uses coefficient times the row translation."""
    kind: str
    coefficient: Fraction | None = None


@dataclass(frozen=True)
class RowFact:
    """Finite endpoints are (bound, strict). Only held invariance certifies a centred VJP."""
    lo: tuple[Fraction, bool] | None
    hi: tuple[Fraction, bool] | None
    value: Shift
    held: Shift
    simplex: tuple
    translated: object | None
    normalized: tuple | None
    own: tuple | None
    nonnegative: bool
    positive: bool


def finite_literal(node):
    """Only fixed real data witnesses a literal; Buf.recorded covers every entry the callback reads."""
    from .defn import term
    if isinstance(node, term.Buf):
        value = node.recorded
    elif isinstance(node, term.Const):
        value = node.value
    else:
        return True
    if value is None or callable(value):
        return False
    if isinstance(value, Real):
        return isinstance(value, (int, Fraction)) or math.isfinite(value)
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        return not value.is_complex() and bool(value.isfinite().all())
    import numpy as np
    try:
        a = np.asarray(value)
        return a.dtype.kind in "biuf" and bool(np.isfinite(a).all())
    except (TypeError, ValueError):
        return False


# Late registrations can shadow a scalar instruction introduced by canonicalization.
_EXECUTORS = dict(_ACTIVATIONS)


def executor_matches(node):
    """Check the registry and, if already loaded, the actual execution table without importing torch."""
    from .activations import resolve
    from .defn import term
    if isinstance(node, term.Ein):
        # The plain wire has no primal shape for a broadcast adjoint's sum-to-size.
        return type(node) is term.Ein
    if not isinstance(node, term.Co):
        return True
    name, member, _ = node.fn.partition("@")
    declared = _EXECUTORS.get(name)
    if _ACTIVATIONS.get(name) is not declared:
        return False
    execution = sys.modules.get(__package__ + ".torch_ops")
    if member:
        # A family factory, never an explicit override in either dispatch table.
        return (declared is not None and declared.parameter is not None
                and node.fn not in _ACTIVATIONS and (execution is None or node.fn not in execution.ACTIVATIONS))
    return (execution is None or declared is None
            or execution.ACTIVATIONS.get(name) is resolve(declared.torch))


@verified(lambda op, defn, port=None, axes=(): {})
def row_facts(op, defn, port=None, axes=()) -> dict:
    """Exact-real facts per Defn node, optionally translating one port along axes.
    Requires positive label extents matching the term, defined operations, and for
    the VJP, smooth live nodes. Not a floating-point safety or uniform-floor test."""
    from .defn import reads, term
    from .primitives.base import MASKED, visible_keys

    if any((r := visible_keys(x)) and r.hidden == MASKED for x in op.inputs):
        return {}
    ports, aliases = {}, {}
    for x in term.walk(defn.out):
        if isinstance(x, term.Input):
            first = ports.setdefault(x.index, x)
            if first.labels != x.labels or first.one_hot != x.one_hot:
                return {}
            if first is not x:
                aliases[x] = first
        if not executor_matches(x):
            return {}
        if any(l.sort not in reads.SORTS or l.packed or l.sort == term.FEATURE and l.dim is None for l in x.labels):
            return {}
    wire, labels = reads.valued(op, defn, "row.facts", aliases=aliases)
    ids = {lab: i for i, lab in enumerate(labels)}
    over = [ids.get(lab) for axis in axes for lab in axis.packed or (axis,)]
    if None in over:
        return {}
    args = ["_" if port is None else str(operator.index(port)), str(len(over)), *map(str, over)]
    reply = ask(" ".join([wire, *args]))
    if reply == "_":
        return {}
    tokens = iter(reply.split())

    def fraction():
        return Fraction(int(next(tokens)), int(next(tokens)))

    def endpoint():
        strict = next(tokens)
        return None if strict == "_" else (fraction(), strict == "1")

    def shift():
        kind = next(tokens)
        return Shift(kind, fraction() if kind in ("shifted", "scaled") else None)

    nodes = [x for x in term.walk(defn.out) if x not in aliases]

    def address():
        i = next(tokens)
        return None if i == "_" else nodes[int(i)]

    def axes_of_sum():
        return tuple(labels[int(next(tokens))] for _ in range(int(next(tokens))))

    facts = {}
    for node in term.walk(defn.out):
        if node in aliases:
            facts[node] = facts[aliases[node]]
            continue
        lo, hi, value, held = endpoint(), endpoint(), shift(), shift()
        simplex, translated, logits = axes_of_sum(), address(), address()
        normal = None if logits is None else (logits, address(), address(), axes_of_sum())
        mass = address()
        own = None if mass is None else (mass, address(), axes_of_sum())
        facts[node] = RowFact(lo, hi, value, held, simplex, translated, normal, own,
                              next(tokens) == "1", next(tokens) == "1")
    if next(tokens, None) is not None:
        raise CoreError("row.facts: trailing reply")
    return facts


@lru_cache(maxsize=256)
def _product_reply(lines: str) -> str:
    return ask("product\n" + lines)


def _no_products(lines: str) -> frozenset[str]:
    """The fallback's answer: no product law is decided, so every contraction states it."""
    return frozenset()


@verified(_no_products)
def product_laws(lines: str) -> frozenset[str]:
    """The outputs of the contractions whose forward product law the core decides from a bound graph's lines
    (`certificate.overlap_lines`; `Core/Product.lean`, `Proofs/Core/Product.lean`: `decide_sound`)."""
    return frozenset(_unname(name) for name in _product_reply(lines).splitlines())


@dataclass(frozen=True)
class TimeStep:
    """One trained copy's step (`Core/TimeStep.lean` `StepDesc`): the inputs of one step's order other than the gradient
    and history."""
    degree: Fraction
    damped: Fraction | None
    matched: bool
    mu: Scale
    sized: Scale
    eps: Scale | None


@dataclass(frozen=True)
class TimeParam:
    """A trained parameter: its step and static onsets (`Core/TimeStep.lean` `Param`)."""
    desc: TimeStep
    onset: int | None
    stepping: bool
    moved: int | None


Orders = Mapping[tuple[str, int], Scale]        # a scale per (parameter, copy); an absent key is none


Keys = frozenset[tuple[str, int]]


@dataclass(frozen=True)
class TimeState:
    """The core reads its own text back. Only the decoded copy is used for rule evaluation and convergence."""
    text: str = field(default="0 0 0 0 0 0 0", compare=False, repr=False)
    grown: Orders = field(init=False)
    history: Orders = field(init=False)
    update: Orders = field(init=False)
    attained: Orders = field(init=False)
    history_upper: Keys = field(init=False)    # any upper reading so far, even one since dominated
    bounded: Keys = field(init=False)          # this update is an upper reading only
    inflated: Keys = field(init=False)         # grown above every attained order

    def __post_init__(self):
        tokens = iter(self.text.split())
        for name in ("grown", "history", "update", "attained"):
            object.__setattr__(self, name, _read_orders(tokens))
        for name in ("history_upper", "bounded", "inflated"):
            object.__setattr__(self, name, _read_keys(tokens))
        if next(tokens, None) is not None:
            raise CoreError(f"time.round: trailing reply {self.text!r}")


class TimeOverstep(CoreError):
    """A round's update above `mu`: ``updates`` are the overstepping keys' orders."""

    def __init__(self, updates: Orders):
        super().__init__(f"time.round: overstep {dict(updates)}")
        self.updates = updates


def _scale(x: Scale) -> str:
    return encode(representation(x))


def _optional(value, write: Callable) -> str:
    return "_" if value is None else write(value)


@dataclass(frozen=True)
class FilterReport:
    """Orders in the parameter's units. A string in place of a result is its refusal."""
    total: tuple[str, Mono] | str
    ratio: Mono | str
    nonneg: bool | None
    carried: bool | str
    moves: tuple[bool | None, ...]


def _crossing(tokens) -> str:
    return f"orders {read_mono(tokens)} and {read_mono(tokens)} cross at batch K^{next(tokens)} (K = steps)"


@verified(lambda clock: ("unavailable", UNAVAILABLE.name))
@lru_cache(maxsize=256)
def clock_reading(clock: Mono) -> tuple[str, Mono | str]:
    """The gap's class and the order of max(gap, 1/steps), or why it has none."""
    tokens = iter(ask(f"time.clock {_mono(clock)}").split())
    kind = next(tokens)
    if kind == "growing":
        return kind, f"clock {clock}: a gap must not grow along the run's path (batch and steps >= 1)"
    if kind in ("crossing", "batch"):
        return kind, _crossing(tokens)
    return kind, read_mono(tokens)


def _poly(p: dict) -> str:
    return " ".join([str(len(p)), *(f"{i} {j} {_fraction(a)}" for (i, j), a in p.items())])


def _gaps(x) -> str:
    return f"{_poly(x.num)} {_poly(x.den)}"


def filter_reply(tokens, clocks) -> FilterReport | str:
    def result(read):
        match next(tokens):
            case "ok":
                return read()
            case "crossing":
                return _crossing(tokens)
            case "growing":
                i = int(next(tokens))
                return f"gap 1 - beta{i} grows on clock {clocks[i - 1]}"
            case "pole":
                return "a denominator vanishes or its sign is unknown"
            case "ratio":
                return f"tail ratio {next(tokens)} is not certified in (0, 1) near beta = 1"
            case "cancels":
                return f"terms at order {read_mono(tokens)} may cancel or vanish"
            case "empty":
                return "the sum vanishes identically"
            case tag:
                raise CoreError(f"time.filter: unexpected reply {tag!r}")

    def flag():
        value = next(tokens)
        return None if value == "_" else _truth(value)

    def ratio():
        v = read_mono(tokens)
        return v if _truth(next(tokens)) else f"the squared-weight ratio {v} grows on some ray"

    def report():
        total = result(lambda: (next(tokens), read_mono(tokens)))
        return FilterReport(total, result(ratio), flag(), result(lambda: _truth(next(tokens))),
                            tuple(flag() for _ in range(int(next(tokens)))))

    return result(report)


def _base_gaps(betas) -> str:
    return " ".join(_fraction(1 - Fraction(b)) for b in betas)


@lru_cache(maxsize=1024)
def encode_filter(filt) -> str:
    from .symbolic_betas import as_gaps
    tails = [(as_gaps(c), as_gaps(r)) for c, r in filt.tails]
    heads = [as_gaps(tap) + sum(c * r ** k for c, r in tails) if k else as_gaps(tap)
             for k, tap in enumerate(filt.taps)]
    return " ".join([str(len(heads)), *map(_gaps, heads), str(len(tails)),
                     *(f"{_gaps(c)} {_gaps(r)}" for c, r in tails)])


@verified(lambda clocks, betas, filt: UNAVAILABLE.name)
def filter_report(clocks: tuple[Mono, Mono], betas, filt) -> FilterReport | str:
    """Read the symbolic filter over a whole run. Its geometric tails first contribute at lag one."""
    return _filter_report(clocks, None if betas is None else tuple(betas), filt)


@lru_cache(maxsize=4096)
def _filter_report(clocks, betas, filt):
    if betas is not None and (len(betas) != 2 or not all(0 <= b < 1 for b in betas)):
        return f"base betas {betas} are not in [0, 1)"
    from .symbolic_betas import NotEvaluated
    try:
        encoded = encode_filter(filt)
    except NotEvaluated as reason:
        return f"not evaluated at symbolic betas ({reason})"
    text = " ".join(["time.filter", *map(_mono, clocks), _optional(betas, _base_gaps), encoded])
    tokens = iter(ask(text).split())
    answer = filter_reply(tokens, clocks)
    if next(tokens, None) is not None:
        raise CoreError("time.filter: trailing reply")
    return answer


@dataclass(frozen=True)
class StepBound:
    """Whether a step's numerator is bounded by its denominator: (sum_k a_k x_k)^2 <= constant sum_k b_k x_k^2 for every
    history. ``verdict``: ``bounded`` (with ``constant``), ``unsupported`` (a_lag != 0 = b_lag), ``growing`` (``ratios``:
    a numerator ratio r and the denominator's rho with r^2 >= rho), ``undecided``, ``pole`` or ``unavailable`` (no
    compiled core)."""
    verdict: str
    constant: Fraction | None = None
    lag: int | None = None
    ratios: tuple[Fraction, Fraction] | None = None


@verified(lambda betas, numerator, denominator: StepBound("unavailable"))
def step_bound(betas, numerator, denominator) -> StepBound:
    """The step bound of two symbolic filters (numerator over denominator) at base betas in [0, 1)."""
    return _step_bound(tuple(betas), numerator, denominator)


@lru_cache(maxsize=4096)
def _step_bound(betas, numerator, denominator):
    if len(betas) != 2 or not all(0 <= b < 1 for b in betas):
        raise ValueError(f"base betas {betas} are not in [0, 1)")
    from .symbolic_betas import NotEvaluated
    try:
        filters = encode_filter(numerator), encode_filter(denominator)
    except NotEvaluated:
        return StepBound("undecided")
    tokens = iter(ask(" ".join(["time.stepbound", _base_gaps(betas), *filters])).split())

    def fraction():
        return Fraction(int(next(tokens)), int(next(tokens)))

    match verdict := next(tokens):
        case "bounded":
            answer = StepBound(verdict, constant=fraction())
        case "unsupported":
            answer = StepBound(verdict, lag=int(next(tokens)))
        case "growing":
            answer = StepBound(verdict, ratios=(fraction(), fraction()))
        case "undecided" | "pole":
            answer = StepBound(verdict)
        case _:
            raise CoreError(f"time.stepbound: unexpected reply {verdict!r}")
    if next(tokens, None) is not None:
        raise CoreError("time.stepbound: trailing reply")
    return answer


def _number(x) -> str:
    return _fraction(Fraction(x))


def _demand(scale) -> str:
    ranges = [f"{_name(a)} {_number(lo)} {_number(hi)}" for a, lo, hi in scale.axis_ranges]
    return " ".join([_mono(scale.mean_gradient), _optional(scale.mean_noise_ratio, _number), str(len(ranges)), *ranges])


def read_names(tokens) -> str:
    return ", ".join(_unname(next(tokens)) for _ in range(int(next(tokens))))


def _time_reply(text):
    if not available():
        raise DerivationError(f"training scales are decided {NOT_BUILT}")
    return iter(ask(text).split())


def clip_binds(bounded: bool, rms: Mono | None) -> bool:
    return _truth(next(_time_reply(f"time.clip {int(bounded)} {_optional(rms, _mono)}")))


def dominant(scale, noise: Mono, axis: Mono):
    from .claims.core import log_computed
    from .claims.schedules import SDE_MOMENT_CANDIDATE
    log_computed((SDE_MOMENT_CANDIDATE.name,))
    return _time_reply(f"time.dominant {_demand(scale)} {_mono(noise)} {_mono(axis)}")


def _step_bounds(data) -> tuple[tuple[str, str], ...]:
    """The transform's step-bound pairs at symbolic betas, encoded; none where a filter has no symbolic reading."""
    from .symbolic_betas import Gaps, NotEvaluated
    try:
        return tuple((encode_filter(n), encode_filter(d)) for n, d in data.transform.step_bounds(Gaps.betas()))
    except (NotEvaluated, UnsupportedMeasurementError):
        return ()


def schedule(data, scale, batch, tokens, exposure, unit, clocks, betas, eps, parameter, zero_init, output, filters,
             dominant_eps, stationary, entries, gaussian, window, sums):
    """The schedule instruction stream's reply, including the premises in order (Core/TimeProgramApi.lean)."""
    from .claims.core import log_computed
    from .claims.schedules import PROGRAM_FORMS

    def pair(values):
        return " ".join(_number(v) for v in values)

    def flags(*values):
        return " ".join("_" if v is None else str(int(v)) for v in values)

    def grade(g):
        return pair((g.first, g.second))

    t = data.transform
    bounds = _step_bounds(data)
    damped = [g for quantity in data.damping or () for g in quantity.grades]
    skew = (scale.rho3, scale.eps_bias)
    text = " ".join([
        "time.schedule", _demand(scale), _mono(scale.token_noise), _mono(scale.displacement), _mono(batch),
        _mono(tokens), _mono(exposure.scale), _optional(unit, _mono), str(data.memory_class),
        _mono(clocks.first), _mono(clocks.second),
        _optional(betas, _base_gaps), *filters, str(len(bounds)), *(" ".join(pair) for pair in bounds),
        flags(t.separate_damping, data.second_moment_bias_corrected, eps == 0,
              data.bias_corrected, t.executable, data.second_moment_sized,
              eps is not None and eps > 0, data.uncorrected_damped_moment),
        grade(output.grade) if output.homogeneous else "_", str(len(damped)), *map(grade, damped),
        flags(dominant_eps), stationary or "_", _optional(scale.stationary_mean_response, _mono),
        _optional(scale.integrated_covariance, _mono),
        flags(data.centred_response, None if data.monotonicity is None else data.monotonicity.monotone,
              entries, gaussian, window, scale.regime_change, t.weight_relative,
              None if t.clip_premise is None else t.gradient_free_step),
        _optional(scale.duration_exponent, _fraction), _optional(parameter, _mono),
        flags(zero_init, bool(data.centring_claims), data.entrywise), _fraction(exposure.constant),
        "_" if None in skew else pair(skew), _optional(sums, pair),
    ])
    log_computed(c.name for c in PROGRAM_FORMS)
    return _time_reply(text)


def _step(d: TimeStep) -> str:
    return " ".join([_fraction(d.degree), _optional(d.damped, _fraction), str(int(d.matched)), _scale(d.mu),
                     _scale(d.sized), _optional(d.eps, _scale)])


def _params(params: Mapping[str, TimeParam]) -> str:
    return " ".join([str(len(params)), *(" ".join([_name(n), _step(p.desc), _optional(p.onset, str),
                                                    str(int(p.stepping)), _optional(p.moved, str)])
                                         for n, p in params.items())])


def _orders(orders: Orders) -> str:
    return " ".join([str(len(orders)), *(f"{_name(n)} {copy} {_scale(s)}" for (n, copy), s in orders.items())])


def _read_orders(tokens) -> dict[tuple[str, int], Scale]:
    return {(_unname(next(tokens)), int(next(tokens))): normal(read_groups(tokens)) for _ in range(int(next(tokens)))}


@verified(lambda params, K, readings: UNKNOWN)
def time_class(params: Mapping[str, TimeParam], K: int, readings: Sequence[Orders]) -> bool | Unknown:
    """Whether the recurrence is in the staircase class (`Core/TimeStep.lean` `staircaseClass`; `staircase_collapse`,
    `staircase_feedback`): ``readings`` are steps 1 .. K+1's, K bounding every finite onset."""
    return _truth(ask(f"time.class {K} {_params(params)} {' '.join(map(_orders, readings))}"))


def _read_keys(tokens) -> Keys:
    return frozenset((_unname(next(tokens)), int(next(tokens))) for _ in range(int(next(tokens))))


@verified(lambda params, k, readings, upper, state: UNKNOWN)
def time_round(params: Mapping[str, TimeParam], k: int, readings: Orders, upper: Collection[str],
               state: TimeState) -> TimeState | Unknown:
    """The state after step ``k`` read ``readings`` at ``state``, ``upper`` the parameters whose readings are upper
    ones (`Core/TimeStep.lean` `round`; its refusal, an update above `mu`, raises `TimeOverstep`)."""
    status, _, answer = request(
        f"time.round {k} {_params(params)} {_orders(readings)} {len(upper)} {' '.join(map(_name, upper))} "
        f"{state.text}").partition(" ")
    if status != "ok":
        tokens = iter(answer.split())
        if next(tokens, None) == "overstep":
            raise TimeOverstep(_read_orders(tokens))
        raise CoreError(f"time.round: {answer}")
    return TimeState(answer)


@verified(lambda gate, init, change: init)
def box_corner(gate: bool, init: Scale, change: Scale | None) -> Scale:
    """A boxed input's lower corner at a state (`Core/Box.lean` `corner`, `corner_sound`): its init order, raised to
    its ``change`` attained there where ``gate`` holds; without the core, its init order. The gate is not proved:
    `onset.rows_recur` (planted) decides it, `UPDATE_INPUT_ALIGNMENT` and `ROW_MEMORY` state it."""
    return decode(ask(f"box.corner {int(gate)} {_scale(init)} {_optional(change, _scale)}"))


def _no_moments(term: str) -> None:
    """The fallback decider: no moments (a caller reads another path and states `UNAVAILABLE`)."""
    return None


@verified(_no_moments)
@lru_cache(maxsize=None)
def half_line_moments(term: str) -> tuple[bool, tuple[Fraction, ...]] | None:
    """The Gaussian moments of a half-line term (`Core/MomentApi.lean`'s prefix syntax, e.g. `pow relu 2`): E t(Z) =
    sum_j m_j tau^j kappa_j for Z ~ N(0, tau^2), kappa_j = 1 (j even), 1 / sqrt(2 pi) (j odd); returns (whether the
    moments hold at tau = 0 too, m). `Core/Moment.lean`, `Proofs/Core/Moment.lean`: `sound`."""
    first, count, *numbers = map(int, ask(f"moment {term}").split())
    if len(numbers) != 2 * count:
        raise CoreError(f"moment answered {len(numbers)} integers for {count} moments")
    return bool(first), tuple(Fraction(n, d) for n, d in zip(numbers[::2], numbers[1::2]))


@dataclass(frozen=True)
class Patch:
    """Σ (c ± b) t^h for t ≥ 1 and t^gap ≥ threshold. Tail t=|x|, germ t=1/|x|."""
    gap: Fraction
    threshold: Fraction
    terms: tuple[tuple[Fraction, Fraction, Fraction], ...]


@dataclass(frozen=True)
class Chart:
    """The lower bound needs mass on the indicated signs; growth is the global moment half-order."""
    exponent: Fraction
    degree: Fraction
    growth: Fraction
    positive: bool
    negative: bool
    tail: tuple[Patch, Patch]
    germ: tuple[Patch | None, Patch | None]


def _patch(tokens) -> Patch | None:
    size = next(tokens)
    if size == "_":
        return None
    gap, threshold = _read_fraction(tokens), _read_fraction(tokens)
    terms = tuple((_read_fraction(tokens), _read_fraction(tokens), _read_fraction(tokens)) for _ in range(int(size)))
    return Patch(gap, threshold, terms)


@verified(lambda fn: None)
def step_leaf(fn) -> tuple[Fraction, Fraction, Fraction] | None:
    """(slope, low, high) of step leaf ``fn``: phi(x) - slope x in [low, high] (`Core/Step.lean`); None: not one."""
    answer = ask(f"step.leaf {_name(fn)}")
    if answer == "_":
        return None
    tokens = iter(answer.split())
    return tuple(_read_fraction(tokens) for _ in range(3))


def uniform_support(wire):
    """The current sweep's obligations, zero agreement or margin; absent without native evidence."""
    return ask("scalar.support " + wire) if available() else None


@verified(lambda wire: False)
@lru_cache(maxsize=1024)
def uniform_map(wire):
    """Locality at an ordered coordinate; comparing different lanes needs equal scalar semantics."""
    return ask("scalar.uniformMap " + wire) == "1"


def chart_leaf(fn):
    """Decoded unary vocabulary, for proposing a cut only; a profile checks the actual domain."""
    return ask(f"chart.leaf {fn}") if available() and fn.isidentifier() else "_"


def _chart_nodes(expr):
    from .activations import ACTIVATIONS
    from .defn.scalar import _KERNELS
    from .defn.term import Co, Const, Input, walk

    nodes = walk(expr)
    ids = {x: i for i, x in enumerate(nodes)}
    wire = [str(len(nodes))]
    source = None
    for x in nodes:
        if isinstance(x, Input) and not x.one_hot:
            key = x.index, x.labels
            if source is not None and source != key:
                return None
            source = key
            wire.append("x")
        elif type(x) is Const and x.table is None and type(x.value) in (float, int, Fraction):
            try:
                wire.extend(("q", _fraction(Fraction(x.value))))
            except (ValueError, OverflowError):
                return None
        elif type(x) is Co and x.attr is None and type(x.fn) is str and x.fn.isidentifier():
            if x.fn in ACTIVATIONS and x.fn not in _KERNELS:
                return None  # a runtime registration cannot borrow the chart of an arithmetic constructor
            wire.extend(("f", x.fn, str(len(x.args)), *(str(ids[a]) for a in x.args)))
        else:
            return None
    return " ".join(wire)


def chart_action(out):
    """Exact (slope, intercept) and dilation degree, independently optional; not chart asymptotics."""
    if not available() or (wire := _chart_nodes(out)) is None:
        return None, None
    return _action(wire)


@lru_cache(maxsize=1024)
def _action(wire):
    tokens = iter(ask("chart.action " + wire).split())

    def number():
        n = next(tokens)
        return None if n == "_" else Fraction(int(n, 0), int(next(tokens), 0))

    slope = number()
    line = None if slope is None else (slope, _read_fraction(tokens))
    return line, number()


@dataclass(frozen=True)
class Profile:
    mode: str
    value: Fraction
    slope: Fraction
    value_outer: Fraction | None
    slope_outer: Fraction | None


@verified(lambda out, positive, negative, rounded=None: None)
def chart_profile(out, positive, negative, rounded=None):
    """The certified profile and its reverse tape. Rounded arithmetic can only veto a reply."""
    from .defn.term import Const, co, walk

    value = _chart_nodes(out)
    veto = _chart_nodes(rounded) if rounded is not None else ""
    if value is None or veto is None:
        return None
    answer = ask(f"chart.profile {int(positive)} {int(negative)} {value} {veto}".rstrip())
    if answer == "_":
        return None
    tokens = iter(answer.split())

    def outer():
        n = next(tokens)
        return None if n == "_" else Fraction(int(n, 0), int(next(tokens), 0))

    result = Profile(next(tokens), _read_fraction(tokens), _read_fraction(tokens), outer(), outer())
    slots = list(walk(out))
    for _ in range(int(next(tokens))):
        fn = next(tokens)
        if fn == "q":
            node = Const((), _read_fraction(tokens))
        elif fn == "pow":
            node = co(fn, slots[int(next(tokens))], Const((), _read_fraction(tokens)))
        else:
            node = co(fn, *(slots[int(next(tokens))] for _ in range(int(next(tokens)))))
        slots.append(node)
    if next(tokens, None) is not None:
        raise CoreError("invalid scalar profile reply")
    return result, slots[-1]


@verified(lambda expr, s: None)
def chart(expr, s) -> Chart | None:
    """P494 analytic witness for one real input. No probabilistic transfer or float-rounding guarantee."""
    nodes = _chart_nodes(expr)
    if nodes is None:
        return None
    answer = ask(f"chart {_fraction(Fraction(s))} {nodes}")
    if answer == "_":
        return None
    tokens = iter(answer.split())
    result = Chart(_read_fraction(tokens), _read_fraction(tokens), _read_fraction(tokens),
                   _truth(next(tokens)), _truth(next(tokens)),
                   (_patch(tokens), _patch(tokens)), (_patch(tokens), _patch(tokens)))
    if next(tokens, None) is not None or None in result.tail:
        raise CoreError("invalid chart reply")
    return result


def _parse_request(text: str) -> tuple[str, Scale, Scale]:
    op, *rest = text.split()
    tokens = iter(rest)
    x, y = (normal(read_groups(tokens)) for _ in range(2))
    return op, x, y


# each op's answer, compared by meaning (a witness by whether there is one: rays can differ), from a reply and from
# `exponents`
_MEANING = {"le": lambda a: a == "true", "witness": lambda a: a == "none", "max": decode, "add": decode}
_EXPONENTS = {"le": lambda x, y: x.le(y), "witness": lambda x, y: x.le(y), "max": lambda x, y: x.max(y), "add": lambda x, y: x + y}


def replay(log: Path) -> int:
    """Re-run every request of a log in the core and in `exponents`; print each disagreement with the logged reply or
    between the two, return their count."""
    if not available():
        raise CoreError("the core is not built (tools/build_core.py): nothing to replay in")
    differences = 0
    for line in log.read_text(encoding="utf-8").splitlines():
        text, logged = line.split("\t")
        if text.startswith(("reads.", "row.facts ", "fold ", "fold.", "structure ", "rank ", "time.", "unit-shift ", "sign-log ",
                            "chart ", "chart.leaf ", "chart.action ", "chart.profile ")):
            if request(text) != logged:
                differences += 1
                print(f"{text}\n  logged: {logged}\n  core:   {request(text)}")
            continue
        op, x, y = _parse_request(text)
        now = request(text)
        status, _, answer = now.partition(" ")
        expected = _EXPONENTS[op](x, y)
        if now != logged or status != "ok" or _MEANING[op](answer) != expected:
            differences += 1
            print(f"{text}\n  logged: {logged}\n  core:   {now}\n  exponents: {expected}")
    return differences


if __name__ == "__main__":
    if sys.argv[1:2] != ["replay"] or len(sys.argv) != 3:
        sys.exit("usage: python -m tensor_engine.core replay <log>")
    sys.exit(1 if replay(Path(sys.argv[2])) else 0)
