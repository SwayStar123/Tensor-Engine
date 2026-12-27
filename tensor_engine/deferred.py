"""A float computed on its first use: a moment a prediction carries that a reader may never need (a feature softmax's
cross-position correlation behind a tensor whose RMS alone is read). Once used it is that float exactly; a refusal
raised computing it surfaces at the first use."""
from __future__ import annotations

from collections.abc import Callable


class Deferred:
    __slots__ = ("_thunk", "_value")

    def __init__(self, thunk: Callable[[], float]):
        self._thunk, self._value = thunk, None

    def __float__(self) -> float:
        if self._thunk is not None:
            self._value, self._thunk = float(self._thunk()), None
        return self._value

    def __array__(self, dtype=None, copy=None):
        import numpy as np
        return np.asarray(float(self), dtype=dtype)


def _forced(name: str):
    def method(self, *args):
        return getattr(float(self), name)(*(float(a) if isinstance(a, Deferred) else a for a in args))
    method.__name__ = name
    return method


for _name in ("add", "radd", "sub", "rsub", "mul", "rmul", "truediv", "rtruediv", "floordiv", "rfloordiv", "mod",
              "rmod", "pow", "rpow", "neg", "pos", "abs", "lt", "le", "gt", "ge", "eq", "ne", "hash", "bool", "int",
              "round", "trunc", "floor", "ceil", "repr", "str", "format"):
    setattr(Deferred, f"__{_name}__", _forced(f"__{_name}__"))
