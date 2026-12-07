"""The verified core: decision procedures written once in executable Lean (`formal/TensorEngine/Core`), compiled into a
shared library and called through ctypes with a text request. Each core function declares a conservative fallback
(`verified`), run where the library is not built (decided once, at import): it decides nothing and says the core was
unavailable.

`certify` (`Core/Slope.lean`; soundness `Proofs/Core/Slope.lean`, not its parser or the decoding here): which sides of
a whole row's finite-window slope its terms certify (P442, `terms`). The library, its dispatcher and build tool are not
on master yet (the core branches), so the fallback runs."""
from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction
from functools import wraps
from pathlib import Path
from typing import NamedTuple

LIBRARY = Path(__file__).parent / "_core" / {"win32": "tecore.dll", "darwin": "libtecore.dylib"}.get(
    sys.platform, "libtecore.so")

UNAVAILABLE = ("the verified core (tensor_engine.core) is not built here, so the decision it makes was not made: "
               "its conservative fallback leaves the side undetermined")


class CoreError(Exception):
    """The core refused a request, or its library does not load."""


def _load():
    if not LIBRARY.exists():
        return None
    try:
        lib = ctypes.PyDLL(str(LIBRARY))    # PyDLL keeps the GIL: one request at a time per process
    except OSError as e:
        raise CoreError(f"the core at {LIBRARY} does not load (rebuild it): {e}") from e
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


def verified(fallback: Callable):
    """The decorated function runs in the core, ``fallback`` (conservative by construction) where it is not built."""
    def wrap(f):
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
        return _LIB.te_core_text(handle).decode()
    finally:
        _LIB.te_core_release(handle)


class Open(NamedTuple):
    """A side with no certified bound, and why (`Core/Slope.lean`'s `Side`): "missing" (term ``term`` has no derived
    exponent), "empty" (no term), "signs" (the terms not certified a nonnegative power expansion), or
    "unavailable" (`UNAVAILABLE`)."""
    why: str
    term: int | None = None


def _exponent(e: Fraction | None) -> str:
    return "none" if e is None else f"{e.numerator} {e.denominator}"


def _side(tokens) -> Fraction | Open:
    kind = next(tokens)
    if kind == "bound":
        return Fraction(int(next(tokens)), int(next(tokens)))
    if kind == "missing":
        return Open(kind, int(next(tokens)))
    if kind in ("empty", "signs"):
        return Open(kind)
    raise CoreError(f"certify answered a side {kind!r}")


def _unavailable(exponents, nonneg) -> tuple[Open, Open]:
    return Open("unavailable"), Open("unavailable")


@verified(_unavailable)
def certify(exponents: Sequence[Fraction | None], nonneg: bool) -> tuple[Fraction | Open, Fraction | Open]:
    """(lower, upper) bounds on a whole row's slope from its terms' exponents along the axis (None: not derived);
    ``nonneg``: the caller certifies the terms a complete nonnegative power expansion of the row's square (exact powers,
    width-fixed nonnegative cross terms, exact at the sampled widths: a derived exponent alone is asymptotic and
    certifies nothing; `Proofs/Core/Slope.lean`, `sound`)."""
    tokens = ["certify", str(len(exponents)), *map(_exponent, exponents), str(int(nonneg))]
    status, _, answer = request(" ".join(tokens)).partition(" ")
    if status != "ok":
        raise CoreError(f"certify: {answer}")
    sides = iter(answer.split())
    found = _side(sides), _side(sides)
    if next(sides, None) is not None or any(isinstance(s, Open) and s.term is not None and not 0 <= s.term < len(
            exponents) for s in found):
        raise CoreError(f"certify answered {answer!r} for {len(exponents)} terms")
    return found
