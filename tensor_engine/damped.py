"""The sizes of what each executed step adds its eps to (`calculus.Transform.damped_quantities`), recorded on demand.

A transform's step calls `record` where it adds eps, with the declared quantity (a node of its `damped_quantities`)
and a thunk giving the tensor eps is added to (eigenvalues for an eps I added to a Gram). Inside `recording` each call
keeps the quantity's `Sizes`; outside it evaluates nothing. `torch_optim.EngineOptimizer` records a step's and checks
them against its transform's declaration.

A size is the self-weighted mean sum x^2 / sum |x|: degree 1 in x, the common value of the entries that carry the
quantity's mass, so entries at roundoff (a rotated basis' null directions, a Gram's null space, a dead row) do not
dilute it. It reads the bulk: a minority of entries scaling below it (within a row slice, or one layer of a stack,
`validate.damped_size` pools them) is not seen, though the engine sizes eps on the smallest reading.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

_SINK: ContextVar[list | None] = ContextVar("damped", default=None)


@dataclass(frozen=True)
class Sizes:
    """One damped quantity's sums over its entries (float64): per stored row of the parameter where it keeps the
    parameter's row coordinates (``rows``), else one entry per recorded matrix (a stack's members)."""
    squares: torch.Tensor
    magnitudes: torch.Tensor
    rows: bool

    def size(self, rows: torch.Tensor | None = None) -> float:
        """The self-weighted mean over every entry, or over the stored ``rows`` (a boolean mask) of a row-keyed one."""
        if rows is None:
            return (self.squares.sum() / self.magnitudes.sum()).item()
        if not self.rows:
            raise ValueError("a quantity without the parameter's row coordinates has no row sizes")
        return (self.squares[rows].sum() / self.magnitudes[rows].sum()).item()

    @staticmethod
    def joined(parts: list[Sizes]) -> Sizes:
        """The sizes of a parameter's matrices recorded in order (a stack's members: rows follow on)."""
        import torch

        if len({p.rows for p in parts}) != 1:
            raise ValueError("one quantity recorded both with and without row coordinates")
        return Sizes(torch.cat([p.squares for p in parts]), torch.cat([p.magnitudes for p in parts]), parts[0].rows)


def record(quantity, value, *, rows: bool = False) -> None:
    """Keep ``value()``'s sizes under ``quantity`` if a `recording` is active. ``rows``: the value is indexed by the
    parameter's stored rows along its first axis (a (rows, cols) or (rows, 1) statistic in the parameter's basis)."""
    sink = _SINK.get()
    if sink is None:
        return
    x = value().detach().double().abs()
    keyed = rows and x.dim() == 2 and x.shape[0] > 1
    x = x if keyed else x.reshape(1, -1)
    sink.append((quantity, Sizes(x.square().sum(1), x.sum(1), keyed)))


@contextmanager
def recording():
    """Collect the `record` calls made inside, as (quantity, `Sizes`) pairs in call order."""
    found: list = []
    token = _SINK.set(found)
    try:
        yield found
    finally:
        _SINK.reset(token)
