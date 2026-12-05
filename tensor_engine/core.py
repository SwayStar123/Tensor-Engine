"""The verified core: the scale order and arithmetic computed by Lean code (`formal/TensorEngine/Core`), compiled
into a shared library (`tools/build_core.py`) and called through ctypes. `Proofs/Core` proves `le`, `witness`, `max`
and `add` on parsed scales; the text protocol, its parser and the decoding below (through `exponents.normal`) are not.

ctypes, not an extension module: the library has no Python ABI, so one build serves every Python version on its
platform. A request is text (`Core/Api.lean` gives the protocol). With ``TE_CORE_LOG`` set to a path, every call
appends its request and reply to that file as a tab-separated line; ``python -m tensor_engine.core replay <log>``
re-runs a log in the core and in `exponents`."""
from __future__ import annotations

import ctypes
import os
import sys
from fractions import Fraction
from pathlib import Path

from .exponents import Mono, Scale, normal, representation

LIBRARY = Path(__file__).parent / "_core" / {"win32": "tecore.dll", "darwin": "libtecore.dylib"}.get(
    sys.platform, "libtecore.so")


class CoreError(Exception):
    """The core refused a request (a malformed scale, or a search that found neither a ray nor a certificate)."""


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


def available() -> bool:
    return _LIB is not None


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


def _mono(m: Mono) -> str:
    return " ".join([str(len(m._powers)), *(f"{_name(a)} {p.numerator} {p.denominator}" for a, p in m._powers)])


def encode(groups) -> str:
    """A scale given by its groups (`exponents.representation`)."""
    return " ".join([str(len(groups)), *(" ".join([str(len(g)), *map(_mono, g)]) for g in groups)])


def read_mono(tokens) -> Mono:
    return Mono.from_dict({_unname(next(tokens)): Fraction(int(next(tokens)), int(next(tokens)))
                           for _ in range(int(next(tokens)))})


def read_groups(tokens) -> tuple[tuple[Mono, ...], ...]:
    """The groups of one encoded scale, read off a token iterator."""
    return tuple(tuple(read_mono(tokens) for _ in range(int(next(tokens)))) for _ in range(int(next(tokens))))


def decode(text: str) -> Scale:
    """A scale reply in `exponents`' normal form."""
    return normal(read_groups(iter(text.split())))


def _answer(op: str, x: Scale, y: Scale) -> str:
    reply = request(f"{op} {encode(representation(x))} {encode(representation(y))}")
    status, _, answer = reply.partition(" ")
    if status != "ok":
        raise CoreError(f"{op} {x}, {y}: {answer}")
    return answer


def le(x: Scale, y: Scale) -> bool:
    """``x`` at most ``y`` on every ray (`Proofs/Core/Scale.lean`: `le_true`, `le_false`)."""
    answer = _answer("le", x, y)
    if answer not in ("true", "false"):
        raise CoreError(f"le {x}, {y}: the reply {answer!r}")
    return answer == "true"


def witness(x: Scale, y: Scale) -> dict[str, Fraction] | None:
    """A ray on which ``x`` exceeds ``y`` (None: none)."""
    answer = _answer("witness", x, y)
    return None if answer == "none" else dict(read_mono(iter(answer.split()))._powers)


def scale_max(x: Scale, y: Scale) -> Scale:
    return decode(_answer("max", x, y))


def scale_add(x: Scale, y: Scale) -> Scale:
    return decode(_answer("add", x, y))


def _parse_request(text: str) -> tuple[str, Scale, Scale]:
    op, *rest = text.split()
    tokens = iter(rest)
    x, y = (normal(read_groups(tokens)) for _ in range(2))
    return op, x, y


# each op's answer, compared by meaning (a witness by whether there is one: rays can differ), from a reply and from
# `exponents`
_MEANING = {"le": lambda a: a == "true", "witness": lambda a: a == "none", "max": decode, "add": decode}
_EXPONENTS = {"le": lambda x, y: x.le(y), "witness": lambda x, y: x.le(y), "max": lambda x, y: x.max(y),
              "add": lambda x, y: x + y}


def replay(log: Path) -> int:
    """Re-run every request of a log in the core and in `exponents`; print each disagreement with the logged reply or
    between the two, return their count."""
    if not available():
        raise CoreError("the core is not built (tools/build_core.py): nothing to replay in")
    differences = 0
    for line in log.read_text(encoding="utf-8").splitlines():
        text, logged = line.split("\t")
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
