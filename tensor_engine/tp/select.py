"""Top-k selection in the limit (routing, selected keys).

A top-k is a discontinuous function of its scores, so a limit has to say what it selects. At width n a score is
``sum_e n^e Z_e`` and the selection ranks the sums; as n -> infinity the ranking is the *lexicographic* order of the
coefficient arrays, highest exponent first: the leading order decides, and entries that tie exactly there (a router's
scores at init are all act(0) to leading order, the logits' r^-1/2 fluctuation being what separates them) are ordered by
the next order kept in the series. This is the limit of the executed selection for any series that carries every order
that matters, each exactly. What it cannot determine is refused (`Trace.refusals`), never approximated:
* a selector whose noise is not tracked (an order whose coefficient samples a law-of-large-numbers sum that parity
  cannot prove zero carries Monte Carlo noise that can change the ranking, with no certified error law):
  `refuse_untracked`. It guards a jump: the L2 clamp (eps > 0), whose branches agree on its threshold, states
  `CLAMP_BRANCH_PARTICLES` instead (`norm._clamped_l2`);
* a pair tied through every kept order (orders more than `series.WINDOW` below a coordinate's own leading one are not kept; the
  executor's ``topk`` breaks ties by an unspecified order): `topk_mask` counts the rows where the k-th and (k+1)-th
  entries tie, and the callers refuse (`TIED`); such ties are structural, so no measure-zero argument under the init
  law is made.
One reading remains:
* the selection is held fixed within a forward pass and has no gradient (the executor detaches it). A selector a step
  moves reads the stepped weight's untracked noise, so its re-ranking is refused (`refuse_untracked`).
"""
from __future__ import annotations

import torch

from .series import ROUNDING, Series
from .tape import Unknown

TIED = "the selection ties (to rounding) in every kept order where it decides: the executor breaks it arbitrarily"
UNTRACKED = "selection noise not tracked through"       # its selector's noise is `tape.Unknown`


def refuse_untracked(node, refuse, name: str) -> None:
    """Record (``refuse``) a selector whose noise is not tracked: no ranking of it is decided."""
    noise = node.noise()
    if isinstance(noise, Unknown):
        refuse(f"{name}: {UNTRACKED} {noise.where}")


def topk_mask(value: Series, k: int, dim: int, shape: tuple, allowed: torch.Tensor | None = None):
    """(mask, ties): ``mask`` (bool, ``shape``) marks, along ``dim``, the k largest entries of the series in
    lexicographic order of its coefficient arrays (highest exponent first), among the ``allowed`` entries (default all);
    ``ties``: the number of rows whose k-th and (k+1)-th ranked allowed entries tie (to `ROUNDING` of the larger) in
    every kept order, or whose sort was decided by rounding (an order where they tie but differ exactly, above the
    first they differ in)."""
    n = shape[dim]
    # the decided orders: one at or below the floor is incomplete
    orders = sorted((e for e in value.terms if value.floor is None or e > value.floor.order), reverse=True)
    keys = [value.terms[e].coef.expand(shape).movedim(dim, -1) for e in orders]
    if not keys:
        keys = [torch.zeros(shape, dtype=torch.float64).movedim(dim, -1)]
    ok = torch.ones(shape, dtype=torch.bool).movedim(dim, -1) if allowed is None else allowed.movedim(dim, -1)
    keys.insert(0, torch.where(ok, 0.0, float("-inf")).to(keys[0].dtype))
    index = torch.arange(n).expand(keys[0].shape)
    for key in reversed(keys):                   # stable sorts from the least significant key up
        order = torch.argsort(key.gather(-1, index), dim=-1, descending=True, stable=True)
        index = index.gather(-1, order)
    k = min(k, n)
    chosen = torch.zeros_like(ok).scatter(-1, index[..., :k], True) & ok
    ties = 0
    if 0 < k < n:
        _, _, decided = _compare(keys[1:], index[..., k - 1:k], index[..., k:k + 1])
        both = ok.gather(-1, index[..., k - 1:k]) & ok.gather(-1, index[..., k:k + 1])
        ties = int((~decided & both[..., None]).sum())
    return chosen.movedim(-1, dim), ties


def _compare(keys: list, a: torch.Tensor, b: torch.Tensor):
    """(gaps per order, first order the entries differ in (to `ROUNDING`; len(keys) if none), decided) of every pair of
    the entries at indices ``a`` (..., i) and ``b`` (..., j), shaped (..., i, j): decided where they differ in some kept
    order and no exact difference above it was rounding's."""
    pairs = [(key.gather(-1, a)[..., :, None], key.gather(-1, b)[..., None, :]) for key in keys]
    gaps = torch.stack([x - y for x, y in pairs], -1)
    differ = gaps.abs() > ROUNDING * torch.stack([torch.maximum(x.abs(), y.abs()) for x, y in pairs], -1)
    first = torch.where(differ.any(-1), differ.to(torch.int8).argmax(-1), len(keys))
    exact = gaps != 0
    rounded = exact.any(-1) & (exact.to(torch.int8).argmax(-1) < first)
    return gaps, first, differ.any(-1) & ~rounded
