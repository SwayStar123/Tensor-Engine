"""The verified core: the scale order and arithmetic computed by Lean code (`formal/TensorEngine/Core`), compiled
into a shared library (`tools/build_core.py`) and called through ctypes. The ops `Proofs/Core` proves sound, on parsed
requests, are `proved`'s (the certificate checker's LP layer is proved too, its rule replay not). For `moment` alone,
`MomentApi.run_ok_iff` also covers token parsing and the reply. Text dispatch and Python decoding remain unproved.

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
import hashlib
import operator
import os
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache, wraps
from pathlib import Path

from .assumptions import Stated, Structure
from .errors import DerivationError
from .exponents import Mono, Scale, _exact, is_mono, normal, representation

LIBRARY = Path(__file__).parent / "_core" / {"win32": "tecore.dll", "darwin": "libtecore.dylib"}.get(
    sys.platform, "libtecore.so")

NOT_BUILT = "in the verified core, which is not built"
UNAVAILABLE = Stated("verified core unavailable",
                     "the verified core (tensor_engine.core) is not built: product comparisons and nontrivial "
                     "exposure shifts are refused. Conservative fallbacks leave orders unknown and read "
                     "every update structure as aligned, the largest gain (`rules.update_gains`), which reads no "
                     "update rank, so a flat or sign-like update's coefficients can differ from the core's; ray restrictions "
                     "ignore cancellation and potentially excluded cones get no atlas; rules derived without the core "
                     "may keep per-axis products where the core would find a coupling")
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


def _library_hash() -> bytes | None:
    if not LIBRARY.exists():
        return None
    with LIBRARY.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


# Pin the quadrature cache to the binary loaded here, not a later rebuild at the same path.
LIBRARY_HASH = _library_hash()
_LIB = _load()
if LIBRARY_HASH != _library_hash():
    LIBRARY_HASH = None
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
    """The core's raw reply to a protocol request."""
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
    status, _, answer = request(text).partition(" ")
    if status != "ok":
        raise CoreError(f"{text.split(maxsplit=1)[0]}: {answer}")
    return answer


@lru_cache(maxsize=None)
def proved() -> dict[str, tuple[str, ...]]:
    """Each op the core proves sound, its soundness theorems (`Core/Api.lean`'s `proved`); none without the core."""
    if _LIB is None:
        return {}
    return {op: tuple(theorems) for op, *theorems in (line.split() for line in ask("proved").split("\n"))}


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


def _mono(m: Mono) -> str:
    return " ".join([str(len(m._powers)), *(f"{_name(a)} {_fraction(p)}" for a, p in m._powers)])


def encode(groups) -> str:
    """A scale given by its groups (`exponents.representation`)."""
    return " ".join([str(len(groups)), *(" ".join([str(len(g)), *map(_mono, g)]) for g in groups)])


def read_mono(tokens) -> Mono:
    return Mono.from_dict({_unname(next(tokens)): Fraction(int(next(tokens), 0), int(next(tokens), 0))
                           for _ in range(int(next(tokens)))})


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


@lru_cache(maxsize=4096)
def _exclusion_reply(text: str) -> str:
    return ask(f"exclusion {text}")


@verified(lambda text: UNKNOWN)
def exclusion(text: str) -> str | Unknown:
    return _exclusion_reply(text)


def clear_cache() -> None:
    _exclusion_reply.cache_clear()
    _reply.cache_clear()
    _descriptor_reply.cache_clear()
    _sign_reply.cache_clear()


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


def _rank_mono(text: str) -> Mono:
    """`Exp.toStr`'s monomial (`a:p,b:q`, `1`); another reply raises."""
    if text == "1":
        return Mono()
    try:
        return Mono.from_dict({a: Fraction(p) for a, p in (item.split(":") for item in text.split(","))})
    except ValueError as error:
        raise CoreError(f"rank answered {text!r}") from error


@verified(_no_rank)
def update_rank(descriptor: str) -> Mono | str | None:
    """The update rank of a transform of ``descriptor`` (`Optimizer.rank_for`): a flat step's cap, `EXACT` for its
    exact rank, None for no cap or no flat step (`Core/Rank.lean`, `Proofs/Core/Rank.lean`: `rank_sound`,
    `RankSpec.deterministic`)."""
    answer = _descriptor_reply("rank", descriptor)
    return None if answer == "_" else EXACT if answer == EXACT else _rank_mono(answer)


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
    """The recurrence's state after a step (`Core/TimeStep.lean` `State`; the zero state before the first)."""
    grown: Orders = field(default_factory=dict)
    history: Orders = field(default_factory=dict)
    update: Orders = field(default_factory=dict)
    attained: Orders = field(default_factory=dict)
    history_upper: Keys = frozenset()       # keys whose history rests on an upper reading
    bounded: Keys = frozenset()             # keys whose update this step is an upper reading only
    inflated: Keys = frozenset()            # keys with a grown order above every attained one (`inflatedKeys`)


class TimeOverstep(CoreError):
    """A round's update above `mu`: ``updates`` are the overstepping keys' orders."""

    def __init__(self, updates: Orders):
        super().__init__(f"time.round: overstep {dict(updates)}")
        self.updates = updates


def _scale(x: Scale) -> str:
    return encode(representation(x))


def _optional(value, write: Callable) -> str:
    return "_" if value is None else write(value)


def lineage_source(key: int, coord: int, scale: Scale, orth: bool, white: bool = False) -> str:
    return f"s {key} {coord} {_scale(scale)} {int(orth)} {int(white)}"


def lineage_opaque(key: int, coord: int) -> str:
    return f"u {key} {coord}"


@verified(lambda term, live: False)
def lineage_energy(term: str, live: Collection[int]) -> bool:
    """A nonzero multiple of one certified source after collecting all identical terms."""
    keys = " ".join(map(str, live))
    return _truth(ask(f"lineage.energy {len(live)} {keys} {term}"))


def lineage_mul(c: Fraction, power: Mono, term: str) -> str:
    return f"* {_fraction(c)} {_mono(power)} {term}"


def lineage_add(left: str, right: str) -> str:
    return f"+ {left} {right}"


def lineage_bend(branch: str, term: str) -> str:
    return f"b {branch} {term}"


@verified(lambda write, size, term, fixed=0: {})
def lineage(write: bool, size: Mono, term: str, fixed: int = 0) -> dict[str, str | None]:
    """Every refuted init premise and its witness ray; no refutation without the core."""
    from .exponents import ray_label
    tokens = iter(ask(f"lineage {int(write)} {_mono(size)} {fixed} {term}").split())
    failures = {}
    for name in tokens:
        ray = read_mono(tokens)._powers
        failures[name] = ray_label(dict(ray)) if ray else None
    return failures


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
    `staircase_feedback`, which states unproved that decoding and re-encoding a state between rounds leaves it
    unchanged): ``readings`` are steps 1 .. K+1's, K bounding every finite onset."""
    return _truth(ask(f"time.class {K} {_params(params)} {' '.join(map(_orders, readings))}"))


def _keys(keys: Keys) -> str:
    return " ".join([str(len(keys)), *(f"{_name(n)} {copy}" for n, copy in sorted(keys))])


def _read_keys(tokens) -> Keys:
    return frozenset((_unname(next(tokens)), int(next(tokens))) for _ in range(int(next(tokens))))


@verified(lambda params, k, readings, upper, state: UNKNOWN)
def time_round(params: Mapping[str, TimeParam], k: int, readings: Orders, upper: Collection[str],
               state: TimeState) -> TimeState | Unknown:
    """The state after step ``k`` read ``readings`` at ``state``, ``upper`` the parameters whose readings are upper
    ones (`Core/TimeStep.lean` `round`; its refusal, an update above `mu`, raises `TimeOverstep`)."""
    status, _, answer = request(
        f"time.round {k} {_params(params)} {_orders(readings)} {len(upper)} {' '.join(map(_name, upper))} "
        f"{_orders(state.grown)} {_orders(state.history)} {_keys(state.history_upper)} "
        f"{_orders(state.attained)}").partition(" ")
    tokens = iter(answer.split())
    if status != "ok":
        if next(tokens, None) == "overstep":
            raise TimeOverstep(_read_orders(tokens))
        raise CoreError(f"time.round: {answer}")
    state = TimeState(*(_read_orders(tokens) for _ in range(4)), *(_read_keys(tokens) for _ in range(3)))
    if next(tokens, None) is not None:
        raise CoreError(f"time.round: trailing reply {answer!r}")
    return state


def _no_moments(term: str) -> None:
    """The fallback decider: no moments (a caller reads another path and states `UNAVAILABLE`)."""
    return None


@verified(_no_moments)
@lru_cache(maxsize=None)
def half_line_moments(term: str) -> tuple[bool, tuple[Fraction, ...]] | None:
    """Gaussian moments of a half-line term (prefix syntax, canonical decimals and reduced fractions, e.g.
    `pow leaky 1 5 2`). For Z ~ N(0, tau^2), E t(Z) = sum_j m_j tau^j kappa_j, with kappa_j = 1 for even j and
    1 / sqrt(2 pi) for odd j. Returns (whether the moments also hold at tau = 0, m). See `Moment.sound`."""
    first, count, *numbers = map(int, ask(f"moment {term}").split())
    if len(numbers) != 2 * count:
        raise CoreError(f"moment answered {len(numbers)} integers for {count} moments")
    return bool(first), tuple(Fraction(n, d) for n, d in zip(numbers[::2], numbers[1::2]))


@verified(lambda *args: None)
@lru_cache(maxsize=1 << 14)
def lag_ends(a: float, c: float, r: float, coefficients: tuple[float, ...], steps: int, lo: float, hi: float
             ) -> tuple[tuple[Fraction, Fraction], ...] | None:
    """Low, high and stationary lift over [lo, hi], or no certificate (`Core.Lag.check_sound`)."""
    def rationals(xs):
        return " ".join(_fraction(Fraction(x)) for x in xs)

    answer = ask(f"lag {rationals((a, c, r))} {steps} {len(coefficients)} {rationals(coefficients)} "
                 f"{rationals((lo, hi))}")
    if answer == "_":
        return None
    precision, *ends = map(int, answer.split())
    return tuple((Fraction(l, 1 << precision), Fraction(h, 1 << precision))
                 for l, h in zip(ends[::2], ends[1::2], strict=True))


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
        if text.startswith(("reads.", "structure ", "rank ", "time.", "sign-log ", "unit-shift ",
                            "lineage ", "lineage.energy ", "exclusion ", "lag ")):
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
