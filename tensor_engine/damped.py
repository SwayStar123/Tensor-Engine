"""The sizes of what each executed step adds its eps to, recorded by the operation that consumes eps.

Every eps a transform's step uses passes through `consumed` with the operand it is added to, in the dtype it is added
in, and under a declared quantity (`calculus.Transform.damped_quantities`, or `Transform.shifted_quantities` for an eps
that shifts without damping); a statistic computed once and reused (a refresh every k steps) declares the reuse
(`reused`). Outside a `recording` both cost nothing; inside, each use's `Sizes` are kept, and a recording may
substitute the eps a use returns, so a test can tell an eps use that bypasses `consumed` (`torch_optim.EngineOptimizer`
checks the uses against the declaration).

A size is the self-weighted mean sum x^2 / sum |x| over the entries eps is added to (an eps I: the eigenvalues):
degree 1 in x, the common value of the entries that carry the operand's mass, so entries at roundoff (a rotated basis'
null directions, a Gram's null space, a dead row) do not dilute it. It reads the bulk of one recorded matrix: a
minority of its entries scaling below it is not seen.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

_SINK: ContextVar[Recording | None] = ContextVar("damped", default=None)
REUSED = "reused"       # an event's marker for a declared reuse


@lru_cache(maxsize=64)
def positive_eps_in_dtype(eps, dtype) -> bool:
    """Whether epsilon rounds to a positive finite scalar in the operand's dtype."""
    import torch

    return eps is not None and 0 < torch.tensor(eps, dtype=torch.float64, device="cpu").to(dtype).item() < float("inf")


@dataclass(frozen=True)
class Sizes:
    """One use's sums over its entries (float64): per row where the operand is in the parameter's stored rows along its
    first axis (``rows``), else one sum; ``roundoff``: the unit roundoff of the dtype eps is added in."""
    squares: object
    magnitudes: object
    rows: bool
    roundoff: float

    def size(self, rows=None) -> float | None:
        """The self-weighted mean over every entry, or over the stored ``rows`` (a slice) of a row-keyed use; None where
        nothing is damped (a zero operand)."""
        if rows is not None and not self.rows:
            raise ValueError("a use without the parameter's row coordinates has no row sizes")
        squares, magnitudes = (self.squares, self.magnitudes) if rows is None else (self.squares[rows],
                                                                                    self.magnitudes[rows])
        total = float(magnitudes.sum())
        return float(squares.sum()) / total if total else None


@dataclass
class Recording:
    """The uses made inside a `recording`: (quantity, `Sizes` or `REUSED`) in call order."""
    substitute: Callable[[float], float] | None = None
    events: list = field(default_factory=list)


def consumed(eps, quantity, operand, *, rows: bool = False, spectrum: bool = False):
    """The eps an operation adds to ``operand`` (a tensor in the dtype eps is added in, or a thunk giving it): inside a
    `recording`, its `Sizes` kept under ``quantity`` (its eigenvalues for an eps I added to a symmetric operand:
    ``spectrum``; per stored row with ``rows``) and the recording's substitute returned; outside, eps."""
    sink = _SINK.get()
    if sink is None:
        return eps
    if quantity is None:
        raise ValueError("an eps use declares no quantity it is added to")
    import torch

    x = (operand() if callable(operand) else operand).detach()
    roundoff = torch.finfo(x.dtype).eps
    x = (torch.linalg.eigvalsh(x.double()) if spectrum else x.double()).abs()
    keyed = rows and x.dim() == 2 and x.shape[0] > 1
    x = x if keyed else x.reshape(1, -1)
    sink.events.append((quantity, Sizes(x.square().sum(1), x.sum(1), keyed, roundoff)))
    return eps if sink.substitute is None else sink.substitute(eps)


def reused(quantity) -> None:
    """Declare that this step reuses what an earlier use of eps on ``quantity`` formed (a refresh every k steps)."""
    sink = _SINK.get()
    if sink is not None:
        sink.events.append((quantity, REUSED))


@contextmanager
def recording(substitute: Callable[[float], float] | None = None):
    """Collect the uses (`consumed`, `reused`) made inside; ``substitute``: the eps each use returns, given its own."""
    found = Recording(substitute)
    token = _SINK.set(found)
    try:
        yield found
    finally:
        _SINK.reset(token)
